#![cfg(target_vendor = "apple")]
//! Inkling's attention (`attn.paged` with a relative bias and a log scale)
//! answers its fp64 reference over a paged bf16 pool: each score plus its
//! row's bias at the key's distance below the extent, the sum times `1 +
//! alpha · ln(n / floor)` past `floor` keys, over a sliding window and
//! without one; and its base-2 log-sum-exp, which the row's sinks fold in.

use crate::common::{bytes, f32s, mask_words, u32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::{KvPool, PrefillPlan, RaggedTensor, Tensor, attn};
use poem_ir::{Dtype, Relative};

#[test]
fn the_relative_attention_answers_its_host_reference() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipes = Pipelines::new();
    // The per-row vector decode, and the tiled prompt kernel every row a
    // request takes once a single row reaches the tile threshold.
    for (path, tuning) in [
        (
            "vector",
            backend_metal::chip::tuning("[kernel]\nsdpa.mma = false", false),
        ),
        (
            "tiled",
            backend_metal::chip::tuning("[kernel]\nsdpa.tile_rows_per_request = 1", false),
        ),
    ] {
        // (head dim, rows, query heads, kv heads, requests, pages a request, first
        // position, tokens a page, extent).
        for (d, m, qh, kh, requests, np, base, page, extent) in [
            (
                128usize, 9usize, 6usize, 2usize, 3usize, 3usize, 65usize, 32usize, 40usize,
            ),
            (128, 5, 24, 8, 1, 2, 0, 16, 1024),
            (128, 1, 24, 8, 1, 2, 4, 16, 1024),
            (128, 300, 8, 2, 1, 10, 0, 32, 1024),
            (128, 160, 4, 2, 2, 20, 500, 32, 1024),
            (256, 70, 4, 2, 2, 4, 30, 32, 64),
        ] {
            let slots = np * requests * page;
            let k = vals(slots * kh * d, 7);
            // Slots no position up to the last row's reaches hold NaN, as a pool's
            // unwritten slots may: a read past the row's own keys poisons it.
            let mut v = vals(k.len(), 19);
            {
                let last = base + (m - 1) / requests;
                let pages_of: Vec<u32> = (0..(np * requests) as u32).rev().collect();
                for r in 0..requests {
                    for t in last + 1..np * page {
                        let slot = pages_of[r * np + t / page] as usize * page + t % page;
                        for x in &mut v[slot * kh * d..(slot + 1) * kh * d] {
                            *x = f32::NAN;
                        }
                    }
                }
            }
            let q = vals(m * qh * d, 41);
            let bias: Vec<f32> = vals(m * qh * extent, 53).iter().map(|x| x * 3.0).collect();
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
            let bb = upload(
                &bias
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let pb = upload(&u32s(&pages));
            let ip = upload(&u32s(&ptr));
            let po = upload(&u32s(&pos));
            let ow = upload(&u32s(&owners));
            let qp = upload(&u32s(&[0, m as u32]));
            let mb = upload(&vec![0xffu8; m * np * page / 8]);
            let eb = upload(&mask_words(&vec![0u32; m]));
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
            let plan = PrefillPlan {
                positions: tensor(&po, m, 1, Dtype::I32),
                last_page_len: tensor(&po, m, 1, Dtype::I32),
                request_of_token: tensor(&ow, m, 1, Dtype::I32),
                mask: tensor(&mb, m * np * page / 8, 1, Dtype::U8),
                mask_enabled: tensor(&eb, m, 1, Dtype::U32),
                mask_stride: (np * page) as u32,
            };
            for (window, rel) in [
                (
                    Some(19u32),
                    Relative {
                        extent: extent as u32,
                        log_floor: 0,
                        log_alpha: 0.0,
                    },
                ),
                (
                    Some(1024u32),
                    Relative {
                        extent: extent as u32,
                        log_floor: 0,
                        log_alpha: 0.0,
                    },
                ),
                (
                    None,
                    Relative {
                        extent: extent as u32,
                        log_floor: 8,
                        log_alpha: 0.1,
                    },
                ),
            ] {
                let scale = 1. / (d as f32).sqrt();
                let mut reference = vec![0f64; q.len()];
                let mut reference_lse = vec![0f64; m * qh];
                for row in 0..m {
                    let p = pos[row] as usize;
                    let n = (p + 1) as f64;
                    let tau = if rel.log_floor > 0 && n / f64::from(rel.log_floor) > 1.0 {
                        1.0 + f64::from(rel.log_alpha) * (n / f64::from(rel.log_floor)).ln()
                    } else {
                        1.0
                    };
                    for head in 0..qh {
                        let mut scores = vec![];
                        for t in 0..=p {
                            if window.is_some_and(|w| t + (w as usize) <= p) {
                                continue;
                            }
                            let slot = pages[owners[row] as usize * np + t / page] as usize * page
                                + t % page;
                            let offset = (slot * kh + head / (qh / kh)) * d;
                            let mut s = (0..d)
                                .map(|j| q[(row * qh + head) * d + j] as f64 * k[offset + j] as f64)
                                .sum::<f64>()
                                * scale as f64;
                            if p - t < extent {
                                s += f64::from(bias[(row * qh + head) * extent + p - t]);
                            }
                            scores.push((s * tau, offset));
                        }
                        let max = scores.iter().map(|x| x.0).fold(f64::NEG_INFINITY, f64::max);
                        let sum = scores.iter().map(|x| (x.0 - max).exp()).sum::<f64>();
                        reference_lse[row * qh + head] = (max + sum.ln()) / std::f64::consts::LN_2;
                        for (s, offset) in scores {
                            let w = (s - max).exp() / sum;
                            for j in 0..d {
                                reference[(row * qh + head) * d + j] += w * v[offset + j] as f64;
                            }
                        }
                    }
                }
                let y = upload(&vec![0xa5; q.len() * 2 + 64]);
                let lse_plane = upload(&vec![0u8; m * qh * 4]);
                let frame = dev.frame().unwrap();
                attn::arbiter::relative_prefill_lse(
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
                    tensor(&bb, m, qh * extent, Dtype::F32),
                    rel,
                    tensor(&y, m, qh * d, Dtype::Bf16),
                    Some(tensor(&lse_plane, m, qh, Dtype::F32)),
                    requests as u32,
                    &tuning,
                )
                .unwrap();
                frame.commit().unwrap();
                let raw = handles.read(bind(&lse_plane), lse_plane.bytes()).unwrap();
                for (at, want) in reference_lse.iter().enumerate() {
                    let got = f32::from_le_bytes(raw[at * 4..at * 4 + 4].try_into().unwrap());
                    assert!(
                        (f64::from(got) - want).abs() < 0.02,
                        "d={d} rows={m} window={window:?} {rel:?} at {at}: lse {got} vs {want}"
                    );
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
                    "{path} d={d} rows={m} window={window:?} {rel:?}: relative rms {rms}"
                );
                eprintln!(
                    "{path} d={d} rows={m} window={window:?} {rel:?}: relative rms {rms:.3e}"
                );
                // Inkling 1's form lands no log-sum-exp: the same rows.
                let bare = upload(&vec![0xa5; q.len() * 2 + 64]);
                let frame = dev.frame().unwrap();
                attn::arbiter::relative_prefill_lse(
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
                    tensor(&bb, m, qh * extent, Dtype::F32),
                    rel,
                    tensor(&bare, m, qh * d, Dtype::Bf16),
                    None,
                    requests as u32,
                    &tuning,
                )
                .unwrap();
                frame.commit().unwrap();
                let unlanded = handles.read(bind(&bare), bare.bytes()).unwrap();
                assert_eq!(
                    unlanded, raw,
                    "d={d} rows={m} window={window:?} {rel:?}: the lse-free form lands other rows"
                );
            }
        }
    }
}
