//! The score capture over more query heads than its workgroup memory stages
//! at once, over kv heads it stages in parts, and over heads 512 wide, against a host reference: a lane's last
//! rows' softmax over its keys, summed over the heads and averaged.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::attn::score;
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, noise};

const PAGE: usize = 16;
/// The lane's pages of the pool's.
const PAGES: [u32; 2] = [2, 0];
const CONTEXT: usize = 48;
const ROWS: usize = 5;
const OBSERVE: usize = 2;
/// The fire's first row's position.
const HELD: usize = 20;

#[test]
fn a_capture_of_many_or_wide_heads_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    let slots = 3 * PAGE;
    // (the last three stage their kv heads a dispatch at a time in 16 KiB)
    for (heads, kv_heads, hd) in [
        (40usize, 8usize, 128usize),
        (8, 2, 512),
        (40, 40, 128),
        (52, 52, 128),
        (102, 34, 128),
    ] {
        let one = gpu.one_segment();
        let ((keys, kr), (values, _)) = gpu.up_planes(
            &noise(1, slots * kv_heads * hd),
            &noise(2, slots * kv_heads * hd),
        );
        let pool = crate::gpu::kv_planes(
            one,
            t(keys, slots, kv_heads * hd, Dtype::Bf16),
            t(values, slots, kv_heads * hd, Dtype::Bf16),
            t(gpu.up_u32(&PAGES), PAGES.len(), 1, Dtype::U32),
            t(gpu.up_u32(&[0, PAGES.len() as u32]), 2, 1, Dtype::U32),
            PAGE as i32,
            (kv_heads * hd) as u64,
            hd as u64,
        );
        let (q, qr) = gpu.up(&noise(3, ROWS * heads * hd));
        let scale = 1.0 / (hd as f32).sqrt();
        let mut want = vec![0f64; CONTEXT];
        for r in ROWS - OBSERVE..ROWS {
            for h in 0..heads {
                let scores: Vec<f64> = (0..=HELD + r)
                    .map(|kp| {
                        let row = PAGES[kp / PAGE] as usize * PAGE + kp % PAGE;
                        let k = &kr[(row * kv_heads + h / (heads / kv_heads)) * hd..][..hd];
                        (qr[(r * heads + h) * hd..][..hd].iter().zip(k))
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
                for (kp, s) in scores.iter().enumerate() {
                    want[kp] += (s - top).exp() / sum / (OBSERVE * heads) as f64;
                }
            }
        }
        let positions: Vec<i32> = (HELD..HELD + ROWS).map(|p| p as i32).collect();
        let at = score::Capture {
            q: t(q, ROWS, heads * hd, Dtype::Bf16),
            positions: t(gpu.up_i32(&positions), ROWS, 1, Dtype::I32),
            table: t(gpu.up_i32(&[0, 0, ROWS as i32, 0, -1]), 1, 5, Dtype::I32),
            capturing: 1,
            stats: t(
                gpu.up_f32(&vec![0.0; 2 * heads * OBSERVE]),
                1,
                2 * heads * OBSERVE,
                Dtype::F32,
            ),
            scores: t(gpu.up_f32(&[7.0; CONTEXT]), 1, CONTEXT, Dtype::F32),
        };
        for bytes in [32 << 10, 16 << 10] {
            gpu.run(|c| {
                score::capture(
                    c,
                    &at,
                    &pool,
                    hd as u32,
                    kv_heads as u32,
                    heads as u32,
                    scale,
                    OBSERVE as u32,
                    false,
                    bytes,
                )
            });
            // (a mass a key, brought near one: a head left out is past the
            // tolerance)
            let near_one = 10.0 * CONTEXT as f32;
            let got = gpu.down_f32(at.scores.buf, CONTEXT);
            close(
                &(got.iter().map(|m| m * near_one)).collect::<Vec<_>>(),
                &(want.iter().map(|m| m * f64::from(near_one))).collect::<Vec<_>>(),
                &format!("{heads} heads of {hd} in {bytes} bytes"),
            );
        }
    }
}
