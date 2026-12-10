#![cfg(target_vendor = "apple")]
//! DeepSeek V4.1's selected compressed attention (`attn.pool_lse` over an
//! index selection) answers its fp64 reference over a paged bf16 pool: the
//! softmax over the selected entries a row sees, the keys their own values,
//! and its base-2 log-sum-exp. The selection ends at its first negative id
//! (nothing past it is read), an id at or past what the row sees is
//! skipped, and a row that sees none lands zeros and a log-sum-exp of
//! minus infinity.

use crate::common::{bytes, f32s, u32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::{KvPool, Tensor, attn};
use poem_ir::Dtype;

#[test]
fn the_selected_pool_attention_matches_fp64() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipes = Pipelines::new();
    let (d, heads, page, np, requests, top_k) =
        (512usize, 4usize, 16usize, 8usize, 2usize, 96usize);
    for ratio in [1usize, 2] {
        // Rows: (request, position, selected ids before the terminator).
        let rows: Vec<(usize, usize, usize)> = vec![
            (0, 100 * ratio + ratio - 1, 90),
            (1, 30, 40),
            (0, 0, 5),
            (1, 60, top_k),
        ];
        let m = rows.len();
        let slots = np * requests * page;
        let k = vals(slots * d, 11);
        let q = vals(m * heads * d, 23);
        let pages: Vec<u32> = (0..(np * requests) as u32).rev().collect();
        let ptr: Vec<u32> = (0..=requests).map(|i| (i * np) as u32).collect();
        let mut selection = vec![-1i32; m * top_k];
        for (row, &(_, p, ids)) in rows.iter().enumerate() {
            let visible = (p + 1) / ratio;
            for n in 0..top_k {
                let id = ((n * 37 + row * 11) % (visible + 9)) as i32;
                // Past the terminator: ids that must never be read.
                selection[row * top_k + n] = if n < ids {
                    id
                } else if n == ids {
                    -1
                } else {
                    1
                };
            }
        }
        let upload = |v: &[u8]| {
            let mut b = Buffer::zeroed(&dev, v.len().max(16) as u64).unwrap();
            b.write(0, v).unwrap();
            b
        };
        let i32s = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let kp = upload(&bytes(&k));
        let qb = upload(&bytes(&q));
        let sb = upload(&i32s(&selection));
        let pb = upload(&u32s(&pages));
        let ip = upload(&u32s(&ptr));
        let po = upload(&i32s(&rows.iter().map(|r| r.1 as i32).collect::<Vec<_>>()));
        let ow = upload(&i32s(&rows.iter().map(|r| r.0 as i32).collect::<Vec<_>>()));
        let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).unwrap();
        let tensor =
            |b: &Buffer, r: usize, c: usize, t: Dtype| Tensor::new(bind(b), r as u32, c as u32, t);
        let pool = KvPool {
            keys: tensor(&kp, slots, d, Dtype::Bf16),
            values: tensor(&kp, slots, d, Dtype::Bf16),
            page_indices: tensor(&pb, np * requests, 1, Dtype::U32),
            page_indptr: tensor(&ip, requests + 1, 1, Dtype::U32),
            page_size: page as i32,
            seq_stride: d as u64,
            head_stride: d as u64,
            q8: false,
            page_stride: [0; 2],
        }
        .paged_densely();
        let scale = 1. / (d as f32).sqrt();
        let mut reference = vec![0f64; m * heads * d];
        let mut reference_lse = vec![f64::NEG_INFINITY; m * heads];
        for (row, &(req, p, _)) in rows.iter().enumerate() {
            let visible = (p + 1) / ratio;
            let keys: Vec<usize> = selection[row * top_k..(row + 1) * top_k]
                .iter()
                .take_while(|c| **c >= 0)
                .filter(|c| (**c as usize) < visible)
                .map(|&c| {
                    let t = (c as usize + 1) * ratio - 1;
                    (pages[req * np + t / page] as usize * page + t % page) * d
                })
                .collect();
            if keys.is_empty() {
                continue;
            }
            for head in 0..heads {
                let qr = &q[(row * heads + head) * d..][..d];
                let scores: Vec<f64> = keys
                    .iter()
                    .map(|&at| {
                        (0..d)
                            .map(|j| f64::from(qr[j]) * f64::from(k[at + j]))
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum = scores.iter().map(|s| (s - max).exp()).sum::<f64>();
                reference_lse[row * heads + head] = (max + sum.ln()) / std::f64::consts::LN_2;
                for (s, &at) in scores.iter().zip(&keys) {
                    let w = (s - max).exp() / sum;
                    for j in 0..d {
                        reference[(row * heads + head) * d + j] += w * f64::from(k[at + j]);
                    }
                }
            }
        }
        let y = upload(&vec![0xa5; m * heads * d * 2 + 64]);
        let lse = upload(&vec![0u8; m * heads * 4]);
        let frame = dev.frame().unwrap();
        attn::pool::attention_lse_selected(
            &Sink::new(&dev, &frame, &pipes, &handles),
            tensor(&qb, m, heads * d, Dtype::Bf16),
            tensor(&po, m, 1, Dtype::I32),
            tensor(&ow, m, 1, Dtype::I32),
            tensor(&sb, m, top_k, Dtype::I32),
            &pool,
            ratio as u32,
            top_k as u32,
            heads as u32,
            d as u32,
            scale,
            tensor(&y, m, heads * d, Dtype::Bf16),
            tensor(&lse, m, heads, Dtype::F32),
        )
        .unwrap();
        frame.commit().unwrap();
        let raw = handles.read(bind(&lse), lse.bytes()).unwrap();
        for (at, want) in reference_lse.iter().enumerate() {
            let got = f64::from(f32::from_le_bytes(
                raw[at * 4..at * 4 + 4].try_into().unwrap(),
            ));
            assert!(
                (want.is_infinite() && got == *want) || (got - want).abs() < 1e-3,
                "ratio {ratio} at {at}: lse {got} vs {want}"
            );
        }
        let raw = handles.read(bind(&y), y.bytes()).unwrap();
        assert!(
            raw[m * heads * d * 2..].iter().all(|x| *x == 0xa5),
            "the kernel wrote past its rows"
        );
        let got = f32s(&raw[..m * heads * d * 2]);
        for (row, chunk) in got.chunks(heads * d).enumerate() {
            let want = &reference[row * heads * d..][..heads * d];
            let norm = want.iter().map(|b| b * b).sum::<f64>();
            let err = chunk
                .iter()
                .zip(want)
                .map(|(a, b)| (f64::from(*a) - b).powi(2))
                .sum::<f64>();
            assert!(
                if norm == 0.0 {
                    err == 0.0
                } else {
                    (err / norm).sqrt() < 0.008
                },
                "ratio {ratio} row {row}: relative rms {}",
                (err / norm.max(1e-30)).sqrt()
            );
        }
    }
}
