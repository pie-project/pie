//! The Qwen3.5 path's gated and plus-one norms against host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::lower::stablehlo::elemwise::norm;
use dtype::Dtype;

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

fn rms(chunk: &[f32], eps: f32) -> f32 {
    1.0 / (chunk.iter().map(|v| v * v).sum::<f32>() / chunk.len() as f32 + eps).sqrt()
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

#[test]
fn the_qwen_path_norms_answer_the_host() {
    // rmsnorm_plus_one over the row; rmsnorm_gated over 128-wide value
    // heads of an f32 accumulator, both gate forms; rmsnorm_gated_by.
    let (rows, width, vd) = (3usize, 384usize, 128usize);
    let xs = data(rows * width, 1);
    let ws = data(width, 2);
    let acc: Vec<f32> = data(rows * width, 3)
        .iter()
        .map(|v| v * 3.0 + 0.1)
        .collect();
    let zs = data(rows * width, 4);
    let gw: Vec<f32> = data(vd, 5).iter().map(|v| v + 1.0).collect();
    let mut b = Bench::new();
    let (r, w) = (rows as u32, width as u32);
    let x = b.bf16(r, w, &xs);
    let wt = b.bf16(1, w, &ws);
    let y1 = b.zeros(Dtype::Bf16, r, w);
    let a = b.f32(r, w, &acc);
    let z = b.bf16(r, w, &zs);
    let g = b.f32(1, vd as u32, &gw);
    let y2 = b.zeros(Dtype::Bf16, r, w);
    let y3 = b.zeros(Dtype::Bf16, r, w);
    let y4 = b.zeros(Dtype::Bf16, r, w);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let weight_v = l.read(wt)?;
                let o_y = y1;
                let v = norm::rmsnorm_plus_one(l.f(), x_v, weight_v, 1e-6)?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(a)?;
                let gate_v = l.read(z)?;
                let weight_v = l.read(g)?;
                let o_y = y2;
                let v = norm::rmsnorm_gated(
                    l.f(),
                    x_v,
                    gate_v,
                    weight_v,
                    vd as u32,
                    1e-6,
                    false,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(a)?;
                let gate_v = l.read(z)?;
                let weight_v = l.read(g)?;
                let o_y = y3;
                let v = norm::rmsnorm_gated(
                    l.f(),
                    x_v,
                    gate_v,
                    weight_v,
                    vd as u32,
                    1e-6,
                    true,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(a)?;
                let gate_v = l.read(z)?;
                let weight_v = l.read(g)?;
                let o_y = y4;
                let v = norm::rmsnorm_gated_by(
                    l.f(),
                    x_v,
                    gate_v,
                    weight_v,
                    (width / vd) as u32,
                    1e-6,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let mut w1 = vec![0f32; xs.len()];
    for (row, c) in xs.chunks(width).enumerate() {
        let inv = rms(c, 1e-6);
        for (i, v) in c.iter().enumerate() {
            w1[row * width + i] = round_bf16((1.0 + ws[i]) * (v * inv));
        }
    }
    assert_close(&b.read_f32(y1), &w1, 1e-2, 1e-2);
    let gated = |sig: bool| -> Vec<f32> {
        let mut out = vec![0f32; acc.len()];
        for (run, c) in acc.chunks(vd).enumerate() {
            let inv = rms(c, 1e-6);
            for (i, v) in c.iter().enumerate() {
                let zv = zs[run * vd + i];
                let gate = if sig { sigmoid(zv) } else { zv * sigmoid(zv) };
                out[run * vd + i] = round_bf16(v * inv * gw[i] * gate);
            }
        }
        out
    };
    assert_close(&b.read_f32(y2), &gated(false), 1e-2, 1e-2);
    assert_close(&b.read_f32(y3), &gated(true), 1e-2, 1e-2);
    assert_close(&b.read_f32(y4), &gated(true), 1e-2, 1e-2);
}
