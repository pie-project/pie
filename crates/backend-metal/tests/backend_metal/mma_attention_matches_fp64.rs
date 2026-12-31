#![cfg(target_vendor = "apple")]
use crate::common::{bytes, f32s, mask_bits, mask_words, u32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::{KvPool, PrefillPlan, RaggedTensor, Tensor, attn};
use poem_compiler::testing;
use poem_ir::Dtype;

#[test]
fn mma_attention_matches_fp64() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipes = Pipelines::new();
    // The simdgroup-matrix form, and where the chip has the tensor ops the
    // register-fed one.
    let form = |own: &str| backend_metal::chip::tuning(&format!("[kernel]\n{own}"), false);
    let mut forms = vec![form("sdpa.prefill = \"tiled\"")];
    if form("").with_family(dev.family()).tensor_ops() {
        forms.push(form("sdpa.prefill = \"mpp\"\nsdpa.register = true"));
    }
    // (head dim, rows, query heads, kv heads, requests, pages per request, first position)
    // Interleaved owners bring a request's rows back in later runs of a tile.
    for (d, m, qh, kh, requests, np, base) in [
        (64usize, 35usize, 8usize, 2usize, 3usize, 3usize, 65usize),
        (64, 300, 4, 1, 2, 12, 0),
        (256, 35, 6, 2, 3, 3, 65),
        (256, 64, 8, 4, 2, 4, 65),
        (256, 600, 2, 1, 3, 10, 65),
        (512, 35, 4, 2, 3, 3, 65),
        (512, 300, 4, 1, 1, 12, 0),
        // Heads no kernel is stamped at: run at the next stamp, padded.
        (36, 35, 8, 2, 3, 3, 65),
        (80, 300, 4, 1, 2, 12, 0),
    ] {
        let page = 32usize;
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
        // Cells no row reads, holding what no row may take a trace of: the last
        // three of a request's pages, and the one before a 19-key window's first.
        let unread = |t: usize| t + 3 >= np * page || t + 19 == base;
        let (mut kn, mut vn) = (k.clone(), v.clone());
        for (at, &slot) in pages.iter().enumerate() {
            for t in (0..page).filter(|t| unread(at % np * page + t)) {
                let cell = (slot as usize * page + t) * kh * d;
                kn[cell..cell + kh * d].fill(f32::NAN);
                vn[cell..cell + kh * d].fill(f32::NAN);
            }
        }
        let (kn, vn) = (upload(&bytes(&kn)), upload(&bytes(&vn)));
        let qb = upload(&bytes(&q));
        let y = upload(&vec![0xa5; q.len() * 2 + 64]);
        let pb = upload(&u32s(&pages));
        let ip = upload(&u32s(&ptr));
        let po = upload(&u32s(&pos));
        let ow = upload(&u32s(&owners));
        let qp = upload(&u32s(&[0, m as u32]));
        let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).unwrap();
        let tensor =
            |b: &Buffer, r: usize, c: usize, t: Dtype| Tensor::new(bind(b), r as u32, c as u32, t);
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
        // mode 0 is plain causal, 1 a sparse mask, 2 a mask that also admits later keys,
        // 3 a sparse mask past a committed boundary: every key below `base` is read
        // whatever the plane says, and the plane's column `c` is key `base + c`;
        // 4 a mask that drops the cells no row reads, over planes that hold NaN there.
        use attn::Front::{Causal, Keys};
        for ((window, mode, front), tuning) in [
            (None, 0u8, Causal),
            (Some(19u32), 1, Causal),
            (None, 1, Causal),
            (None, 2, Causal),
            (None, 3, Causal),
            (Some(19u32), 3, Causal),
            (Some(19u32), 4, Causal),
            (None, 0, Keys(None)),
            (Some(19), 1, Keys(None)),
            (Some(19), 4, Keys(None)),
            (Some(19), 4, Keys(Some(5))),
        ]
        .into_iter()
        .flat_map(|case| forms.iter().map(move |tuning| (case, tuning)))
        {
            let mut pool = pool;
            if mode == 4 {
                pool.keys = tensor(&kn, slots, kh * d, Dtype::Bf16);
                pool.values = tensor(&vn, slots, kh * d, Dtype::Bf16);
            }
            let origin = if mode == 3 { base } else { 0 };
            let mask: Vec<u8> = (0..m * np * page)
                .map(|i| match mode {
                    4 => u8::from(!unread(i % (np * page))),
                    _ => u8::from(i % 7 != 0),
                })
                .collect();
            let mb = upload(&mask_bits(&mask, np * page));
            let flag = if mode >= 3 { 1 } else { u32::from(mode) };
            let eb = upload(&mask_words(&vec![flag | ((origin as u32) << 2); m]));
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
                    let held = np * page - 1;
                    let last = match front {
                        Keys(None) => held,
                        Keys(Some(ahead)) => held.min((pos[row] + ahead) as usize),
                        Causal if mode == 2 => held,
                        Causal => pos[row] as usize,
                    };
                    let mut scores = vec![];
                    for t in 0..=last {
                        let hidden = match mode {
                            0 => false,
                            3 => t >= origin && mask[row * np * page + (t - origin)] == 0,
                            _ => mask[row * np * page + t] == 0,
                        };
                        if window.is_some_and(|w| t + (w as usize) <= pos[row] as usize) || hidden {
                            continue;
                        }
                        let slot =
                            pages[owners[row] as usize * np + t / page] as usize * page + t % page;
                        let offset = (slot * kh + head / (qh / kh)) * d;
                        let dot = (0..d)
                            .map(|j| q[(row * qh + head) * d + j] as f64 * k[offset + j] as f64)
                            .sum::<f64>()
                            * scale as f64;
                        scores.push((dot, offset));
                    }
                    let max = scores.iter().map(|x| x.0).fold(f64::NEG_INFINITY, f64::max);
                    let sum = scores.iter().map(|x| (x.0 - max).exp()).sum::<f64>();
                    reference_lse[row * qh + head] = (max + sum.ln()) * std::f64::consts::LOG2_E;
                    for (s, offset) in scores {
                        let p = (s - max).exp() / sum;
                        for j in 0..d {
                            reference[(row * qh + head) * d + j] += p * v[offset + j] as f64;
                        }
                    }
                }
            }
            let frame = dev.frame().unwrap();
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
                front,
                d as u32,
                scale,
                tensor(&y, m, qh * d, Dtype::Bf16),
                requests as u32,
                tuning,
            )
            .unwrap();
            frame.commit().unwrap();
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
            if mode == 0 && front == Causal {
                let l = upload(&vec![0u8; m * qh * 4]);
                let y2 = upload(&vec![0u8; q.len() * 2]);
                let frame = dev.frame().unwrap();
                attn::arbiter::prefill_lse(
                    &Sink::new(&dev, &frame, &pipes, &handles),
                    RaggedTensor {
                        data: tensor(&qb, m, qh * d, Dtype::Bf16),
                        indptr: tensor(&qp, 2, 1, Dtype::I32),
                    },
                    &plan,
                    &pool,
                    window,
                    d as u32,
                    kh as u32,
                    scale,
                    tensor(&y2, m, qh * d, Dtype::Bf16),
                    tensor(&l, m, qh, Dtype::F32),
                    requests as u32,
                    tuning,
                )
                .unwrap();
                frame.commit().unwrap();
                let same = handles.read(bind(&y2), y2.bytes()).unwrap();
                // (wide heads' lse stays on the simdgroup-matrix form)
                assert!(
                    same == raw[..q.len() * 2] || (d > 64 && tuning.sdpa_mpp()),
                    "d={d}: the lse kernel lands the plain kernel's rows"
                );
                let lse: Vec<f32> = handles
                    .read(bind(&l), l.bytes())
                    .unwrap()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                let want: Vec<f32> = reference_lse.iter().map(|&v| v as f32).collect();
                let worst = testing::worst(&lse, &want);
                assert!(
                    worst < 0.02,
                    "d={d} rows={m} window={window:?}: lse off by {worst}"
                );
            }
            assert!(
                rms < 0.008,
                "d={d} rows={m} window={window:?} mode={mode} {front:?}: relative rms {rms}"
            );
        }
    }
}
