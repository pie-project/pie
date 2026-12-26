//! The norm family against host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::lower::stablehlo::elemwise::norm;

fn data(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40503));
            round_bf16(((h >> 8) % 2000) as f32 / 1000.0 - 1.0)
        })
        .collect()
}

fn rms_ref(x: &[f32], w: &[f32], axis: usize, eps: f32, plus_one: bool) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (run, chunk) in x.chunks(axis).enumerate() {
        let ms: f32 = chunk.iter().map(|v| v * v).sum::<f32>() / axis as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for (i, v) in chunk.iter().enumerate() {
            let g = if plus_one { 1.0 + w[i] } else { w[i] };
            out[run * axis + i] = g * (v * inv);
        }
    }
    out
}

#[test]
fn rmsnorm_and_its_per_head_plus_one_form_answer_the_host() {
    let (rows, width, head) = (5u32, 256u32, 64u32);
    let xs = data((rows * width) as usize, 1);
    let ws = data(width as usize, 2);
    let hs = data(head as usize, 3);
    let mut b = Bench::new();
    let x = b.bf16(rows, width, &xs);
    let w = b.bf16(1, width, &ws);
    let h = b.bf16(1, head, &hs);
    let y = b.zeros(dtype::Dtype::Bf16, rows, width);
    let z = b.zeros(dtype::Dtype::Bf16, rows, width);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let weight_v = l.read(w)?;
                let o_y = y;
                let v = norm::rmsnorm(l.f(), x_v, weight_v, 1e-6)?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let weight_v = l.read(h)?;
                let o_y = z;
                let v = norm::rmsnorm_per_head_plus_one(l.f(), x_v, weight_v, head, 1e-6)?;
                l.land(o_y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    assert_close(
        &b.read_f32(y),
        &rms_ref(&xs, &ws, width as usize, 1e-6, false),
        1e-2,
        1e-2,
    );
    assert_close(
        &b.read_f32(z),
        &rms_ref(&xs, &hs, head as usize, 1e-6, true),
        1e-2,
        1e-2,
    );
}

/// A row normed with no gain, whole and in runs, and one normed in runs under
/// a row-wide gain, plain and `1 + w`: the host's answer.
#[test]
fn a_row_with_no_gain_and_a_grouped_row_answer_the_host() {
    let (rows, width, group) = (5u32, 768u32, 128u32);
    let xs = data((rows * width) as usize, 11);
    let ws = data(width as usize, 12);
    let mut b = Bench::new();
    let x = b.bf16(rows, width, &xs);
    let w = b.bf16(1, width, &ws);
    let [whole, runs, plain, one] = [(); 4].map(|()| b.zeros(dtype::Dtype::Bf16, rows, width));
    if !b
        .run(|ctx| {
            for (y, axis) in [(whole, width), (runs, group)] {
                backend_xla::lower::lower(ctx, |l| {
                    let x = l.read(x)?;
                    let v = norm::rmsnorm_no_scale(l.f(), x, axis, 1e-6)?;
                    l.land(y, v)
                })?;
            }
            for (y, plus_one) in [(plain, false), (one, true)] {
                backend_xla::lower::lower(ctx, |l| {
                    let (x, w) = (l.read(x)?, l.read(w)?);
                    let v = norm::rmsnorm_grouped(l.f(), x, w, group, 1e-6, plus_one)?;
                    l.land(y, v)
                })?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    let host = |axis: u32, gain: &dyn Fn(usize) -> f32| -> Vec<f32> {
        (xs.chunks(width as usize))
            .flat_map(|row| {
                (row.chunks(axis as usize).enumerate()).flat_map(move |(at, run)| {
                    let mean = run.iter().map(|v| v * v).sum::<f32>() / axis as f32;
                    let inv = 1.0 / (mean + 1e-6).sqrt();
                    let first = at * axis as usize;
                    (run.iter().enumerate())
                        .map(move |(i, v)| v * inv * gain(first + i))
                        .collect::<Vec<f32>>()
                })
            })
            .collect()
    };
    assert_close(&b.read_f32(whole), &host(width, &|_| 1.0), 1e-2, 1e-2);
    assert_close(&b.read_f32(runs), &host(group, &|_| 1.0), 1e-2, 1e-2);
    assert_close(&b.read_f32(plain), &host(group, &|c| ws[c]), 1e-2, 1e-2);
    assert_close(&b.read_f32(one), &host(group, &|c| 1.0 + ws[c]), 1e-2, 1e-2);
}
