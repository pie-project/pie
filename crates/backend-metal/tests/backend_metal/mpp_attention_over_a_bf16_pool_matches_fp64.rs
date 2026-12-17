#![cfg(target_vendor = "apple")]
use crate::common::{bytes, f32s, mask_bits, mask_words, u32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::{KvPool, PrefillPlan, RaggedTensor, Tensor, attn};
use poem_ir::Dtype;

#[test]
fn mpp_attention_over_a_bf16_pool_matches_fp64() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    // MPP ships with Metal 4, which is what the elastic pool asks of the device too.
    let handles = Handles::new();
    let pipes = Pipelines::new();
    // The threadgroup kernel, then the register-resident one for 64-, 128-, 256- and (its
    // own) 512-wide heads.
    for register in [false, true] {
        let tuning = backend_metal::chip::tuning(
            &format!("[kernel]\nsdpa.prefill = \"mpp\"\nsdpa.register = {register}"),
            false,
        );
        // (head dim, rows, query heads, kv heads, requests, pages per request, first
        // position, tokens a page). The 16-token cases are the page size a served
        // model's chunk plan builds: the kernel reads a tile's two pages by their
        // own addresses, and the arbiter takes MPP at both sizes.
        for (d, m, qh, kh, requests, np, base, page) in [
            (
                128usize, 35usize, 6usize, 2usize, 3usize, 3usize, 65usize, 32usize,
            ),
            (256, 35, 6, 2, 3, 3, 65, 32),
            (256, 64, 8, 4, 2, 4, 65, 32),
            (256, 600, 2, 1, 3, 10, 65, 32),
            (64, 35, 8, 1, 3, 3, 65, 32),
            (64, 600, 8, 1, 1, 21, 65, 32),
            (128, 600, 16, 8, 1, 42, 65, 16),
            (256, 600, 2, 1, 3, 20, 65, 16),
            (64, 600, 8, 1, 1, 42, 65, 16),
            (128, 600, 8, 2, 1, 21, 65, 32),
            (128, 77, 4, 1, 3, 4, 3, 16),
            (64, 77, 4, 2, 2, 6, 3, 32),
            (256, 77, 3, 1, 1, 6, 3, 16),
            (256, 130, 6, 2, 2, 6, 3, 32),
            (512, 35, 4, 1, 3, 3, 65, 32),
            (512, 300, 4, 2, 1, 23, 65, 16),
        ] {
            if d == 512 && !register {
                continue;
            }
            let form = attn::arbiter::prefill_form(d as u32, page as i32, &tuning);
            assert_eq!(
                form,
                attn::arbiter::PrefillForm::Mpp,
                "d={d}, {page}-token pages: the arbiter's form"
            );
            let slots = np * requests * page;
            let k = vals(slots * kh * d, 7);
            let v = vals(k.len(), 19);
            let q = vals(m * qh * d, 41);
            let owners: Vec<u32> = (0..m).map(|i| (i % requests) as u32).collect();
            let pos: Vec<u32> = (0..m).map(|i| (base + i / requests) as u32).collect();
            let pages: Vec<u32> = (0..(np * requests) as u32).rev().collect();
            let ptr: Vec<u32> = (0..=requests).map(|i| (i * np) as u32).collect();
            let upload = |v: &[u8]| {
                let mut b = Buffer::zeroed(&dev, v.len() as u64).unwrap();
                b.write(0, v).unwrap();
                b
            };
            let kp = upload(&bytes(&k));
            let vp = upload(&bytes(&v));
            let qb = upload(&bytes(&q));
            let y = upload(&vec![0xa5; q.len() * 2 + 64]);
            let pb = upload(&u32s(&pages));
            let ip = upload(&u32s(&ptr));
            let po = upload(&u32s(&pos));
            let ow = upload(&u32s(&owners));
            let qp = upload(&u32s(&[0, m as u32]));
            let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).unwrap();
            let tensor = |b: &Buffer, r: usize, c: usize, t: Dtype| {
                Tensor::new(bind(b), r as u32, c as u32, t)
            };
            let pool = KvPool {
                keys: tensor(&kp, slots, kh * d, Dtype::Bf16),
                values: tensor(&vp, slots, kh * d, Dtype::Bf16),
                page_indices: tensor(&pb, np * requests, 1, Dtype::U32),
                page_indptr: tensor(&ip, requests + 1, 1, Dtype::U32),
                page_size: page as i32,
                seq_stride: (kh * d) as u64,
                head_stride: d as u64,
                q8: false,
                page_stride: [0; 2],
            }
            .paged_densely();
            // mode 0 is plain causal, 1 a sparse mask, 2 a mask that also admits later keys.
            // The unmasked windows take the register kernel's unmasked steps inside every
            // row's window.
            for (window, mode) in [
                (None, 0u8),
                (Some(19u32), 1),
                (None, 1),
                (None, 2),
                (Some(19), 0),
                (Some(100), 0),
            ] {
                let mask: Vec<u8> = (0..m * np * page).map(|i| u8::from(i % 7 != 0)).collect();
                let mb = upload(&mask_bits(&mask, np * page));
                let eb = upload(&mask_words(&vec![u32::from(mode); m]));
                let plan = PrefillPlan {
                    positions: tensor(&po, m, 1, Dtype::I32),
                    last_page_len: tensor(&po, m, 1, Dtype::I32),
                    request_of_token: tensor(&ow, m, 1, Dtype::I32),
                    mask: tensor(&mb, mask.len() / 8, 1, Dtype::U8),
                    mask_enabled: tensor(&eb, m, 1, Dtype::U32),
                    mask_stride: (np * page) as u32,
                };
                let scale = 1. / (d as f32).sqrt();
                let mut reference = vec![0f64; q.len()];
                let mut reference_lse = vec![0f64; m * qh];
                for row in 0..m {
                    for head in 0..qh {
                        let last = if mode == 2 {
                            np * page - 1
                        } else {
                            pos[row] as usize
                        };
                        let mut scores = vec![];
                        for t in 0..=last {
                            if window.is_some_and(|w| t + (w as usize) <= pos[row] as usize)
                                || mode != 0 && mask[row * np * page + t] == 0
                            {
                                continue;
                            }
                            let slot = pages[owners[row] as usize * np + t / page] as usize * page
                                + t % page;
                            let offset = (slot * kh + head / (qh / kh)) * d;
                            let dot = (0..d)
                                .map(|j| q[(row * qh + head) * d + j] as f64 * k[offset + j] as f64)
                                .sum::<f64>()
                                * scale as f64;
                            scores.push((dot, offset));
                        }
                        let max = scores.iter().map(|x| x.0).fold(f64::NEG_INFINITY, f64::max);
                        let sum = scores.iter().map(|x| (x.0 - max).exp()).sum::<f64>();
                        reference_lse[row * qh + head] = (max + sum.ln()) / std::f64::consts::LN_2;
                        for (s, offset) in scores {
                            let p = (s - max).exp() / sum;
                            for j in 0..d {
                                reference[(row * qh + head) * d + j] += p * v[offset + j] as f64;
                            }
                        }
                    }
                }
                // A 64-wide head also publishes its log-sum-exp, which a sink folds in after.
                let lse_plane = upload(&vec![0u8; m * qh * 4]);
                let frame = dev.frame().unwrap();
                if d == 64 {
                    attn::arbiter::masked_lse(
                        &Sink::new(&dev, &frame, &pipes, &handles),
                        RaggedTensor {
                            data: tensor(&qb, m, qh * d, Dtype::Bf16),
                            indptr: tensor(&qp, 2, 1, Dtype::I32),
                        },
                        &plan,
                        plan.mask,
                        &pool,
                        window,
                        attn::Front::Causal,
                        d as u32,
                        scale,
                        tensor(&y, m, qh * d, Dtype::Bf16),
                        tensor(&lse_plane, m, qh, Dtype::F32),
                        requests as u32,
                        &tuning,
                    )
                    .unwrap();
                } else {
                    attn::arbiter::masked(
                        &Sink::new(&dev, &frame, &pipes, &handles),
                        RaggedTensor {
                            data: tensor(&qb, m, qh * d, Dtype::Bf16),
                            indptr: tensor(&qp, 2, 1, Dtype::I32),
                        },
                        &plan,
                        plan.mask,
                        &pool,
                        window,
                        attn::Front::Causal,
                        d as u32,
                        scale,
                        tensor(&y, m, qh * d, Dtype::Bf16),
                        requests as u32,
                        &tuning,
                    )
                    .unwrap();
                }
                frame.commit().unwrap();
                if d == 64 {
                    let raw = handles.read(bind(&lse_plane), lse_plane.bytes()).unwrap();
                    for (at, want) in reference_lse
                        .iter()
                        .enumerate()
                        .filter(|(_, want)| want.is_finite())
                    {
                        let got = f32::from_le_bytes(raw[at * 4..at * 4 + 4].try_into().unwrap());
                        assert!(
                            (f64::from(got) - want).abs() < 0.02,
                            "d={d} rows={m} window={window:?} mode={mode} at {at}: lse {got} vs {want}"
                        );
                    }
                }
                let raw = handles.read(bind(&y), y.bytes()).unwrap();
                assert!(
                    raw[q.len() * 2..].iter().all(|x| *x == 0xa5),
                    "the kernel wrote past its rows"
                );
                let got = f32s(&raw[..q.len() * 2]);
                let rms = (got
                    .iter()
                    .zip(&reference)
                    .map(|(a, b)| (*a as f64 - b).powi(2))
                    .sum::<f64>()
                    / reference.iter().map(|b| b * b).sum::<f64>().max(1e-30))
                .sqrt();
                assert!(
                    rms < 0.008,
                    "d={d} rows={m} window={window:?} mode={mode} register={register}: relative rms {rms}"
                );
            }
        }
    }
}
