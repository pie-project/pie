//! The norm entries beyond kernels_norm.rs: the Qwen3.5 path's gated and
//! plus-one norms, the scale-free layernorm, the fused residual chains and
//! the depth blend, against host references.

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

/// A tall fire's gated norm (an f32 accumulator, 128-wide value heads)
/// goes through the gated norm kernel: 2304 rows of 16 heads (blocks of
/// 128) and 2432 rows of 48 heads (half blocks), both gate forms.
#[test]
fn a_tall_fires_gated_norm_answers_the_host() {
    let vd = 128usize;
    for (rows, width) in [(2304usize, 2048usize), (2432, 6144)] {
        let acc: Vec<f32> = data(rows * width, 7)
            .iter()
            .map(|v| v * 3.0 + 0.1)
            .collect();
        let zs = data(rows * width, 8);
        let gw: Vec<f32> = data(vd, 9).iter().map(|v| v + 1.0).collect();
        let mut b = Bench::new();
        let (r, w) = (rows as u32, width as u32);
        let a = b.f32(r, w, &acc);
        let z = b.bf16(r, w, &zs);
        let g = b.f32(1, vd as u32, &gw);
        let ys = [b.zeros(Dtype::Bf16, r, w), b.zeros(Dtype::Bf16, r, w)];
        if !b
            .run(|ctx| {
                for (y, sig) in [(ys[0], false), (ys[1], true)] {
                    backend_xla::lower::lower(ctx, |l| {
                        let x_v = l.read(a)?;
                        let gate_v = l.read(z)?;
                        let weight_v = l.read(g)?;
                        let v = norm::rmsnorm_gated(
                            l.f(),
                            x_v,
                            gate_v,
                            weight_v,
                            vd as u32,
                            1e-6,
                            sig,
                            y.landing(),
                        )?;
                        l.land(y, v)
                    })?;
                }
                Ok(())
            })
            .unwrap()
        {
            return;
        }
        for (y, sig) in [(ys[0], false), (ys[1], true)] {
            let mut want = vec![0f32; acc.len()];
            for (run, c) in acc.chunks(vd).enumerate() {
                let inv = rms(c, 1e-6);
                for (i, v) in c.iter().enumerate() {
                    let zv = zs[run * vd + i];
                    let gate = if sig { sigmoid(zv) } else { zv * sigmoid(zv) };
                    want[run * vd + i] = round_bf16(v * inv * gw[i] * gate);
                }
            }
            assert_close(&b.read_f32(y), &want, 1e-2, 1e-2);
        }
    }
}

#[test]
fn layernorm_without_scale_answers_the_host() {
    let (rows, width) = (4usize, 200usize);
    let (r, w) = (rows as u32, width as u32);
    let xs = data(rows * width, 6);
    let mut b = Bench::new();
    let x = b.bf16(r, w, &xs);
    let ln = b.zeros(Dtype::Bf16, r, w);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let o_y = ln;
                let v = norm::layernorm_no_scale(l.f(), x_v, 1e-5, o_y.landing())?;
                l.land(o_y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let mut want_ln = vec![0f32; xs.len()];
    for row in 0..rows {
        let at = row * width;
        let xr = &xs[at..at + width];
        let mean = xr.iter().sum::<f32>() / width as f32;
        let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..width {
            want_ln[at + i] = round_bf16((xr[i] - mean) * inv);
        }
    }
    assert_close(&b.read_f32(ln), &want_ln, 1e-2, 1e-2);
}

#[test]
fn res_blend_softmaxes_over_blocks_and_prefix() {
    let (rows, hidden, n) = (3usize, 96usize, 3usize);
    let (r, h) = (rows as u32, hidden as u32);
    let prefix = data(rows * hidden, 10);
    let blocks: Vec<Vec<f32>> = (0..n).map(|j| data(rows * hidden, 11 + j as u32)).collect();
    let nw = data(hidden, 20);
    let pw: Vec<f32> = data(hidden, 21)
        .iter()
        .map(|v| v * 4.0)
        .map(round_bf16)
        .collect();
    let mut b = Bench::new();
    let p = b.bf16(r, h, &prefix);
    let bs: Vec<_> = blocks.iter().map(|x| b.bf16(r, h, x)).collect();
    let nt = b.bf16(1, h, &nw);
    let pt = b.bf16(1, h, &pw);
    let y = b.zeros(Dtype::Bf16, r, h);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let blocks_v = bs
                    .iter()
                    .map(|t| l.read(*t))
                    .collect::<Result<Vec<_>, _>>()?;
                let prefix_v = l.read(p)?;
                let weight_v = l.read(nt)?;
                let proj_v = l.read(pt)?;
                let o_y = y;
                let v = norm::res_blend(
                    l.f(),
                    prefix_v,
                    &blocks_v,
                    weight_v,
                    1e-6,
                    proj_v,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let mut want = vec![0f32; rows * hidden];
    for row in 0..rows {
        let at = row * hidden;
        let mut cands: Vec<&[f32]> = blocks.iter().map(|x| &x[at..at + hidden]).collect();
        cands.push(&prefix[at..at + hidden]);
        let logits: Vec<f32> = cands
            .iter()
            .map(|c| {
                let inv = rms(c, 1e-6);
                (0..hidden).map(|i| c[i] * inv * nw[i] * pw[i]).sum()
            })
            .collect();
        let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
        let s: f32 = e.iter().sum();
        for i in 0..hidden {
            want[at + i] = round_bf16(cands.iter().zip(&e).map(|(c, e)| e / s * c[i]).sum());
        }
    }
    assert_close(&b.read_f32(y), &want, 1e-2, 1e-2);
}

#[test]
fn the_remaining_norm_entries_answer_the_host() {
    let (rows, width, head, group) = (3usize, 192usize, 64usize, 48usize);
    let (r, w) = (rows as u32, width as u32);
    let xs = data(rows * width, 30);
    let ws = data(width, 31);
    let hs = data(head, 32);
    let bs = data(width, 33);
    let mut b = Bench::new();
    let x = b.bf16(r, w, &xs);
    let wt = b.bf16(1, w, &ws);
    let ht = b.bf16(1, head as u32, &hs);
    let bt = b.bf16(1, w, &bs);
    let per_head = b.zeros(Dtype::Bf16, r, w);
    let grouped = b.zeros(Dtype::Bf16, r, w);
    let no_scale = b.zeros(Dtype::Bf16, r, w);
    let ln = b.zeros(Dtype::Bf16, r, w);
    let biased = b.bf16(r, w, &xs);
    let std = b.bf16(r, w, &xs);
    let ms = b.bf16(r, w, &xs);
    let ss = b.bf16(r, w, &xs);
    let sc = b.bf16(r, w, &xs);
    let s = b.bf16(1, 1, &[1.5]);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let weight_v = l.read(ht)?;
                let o_y = per_head;
                let v = norm::rmsnorm_per_head(l.f(), x_v, weight_v, head as u32, 1e-6)?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let weight_v = l.read(wt)?;
                let o_y = grouped;
                let v = norm::rmsnorm_grouped_plus_one(l.f(), x_v, weight_v, group as u32, 1e-6)?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let o_y = no_scale;
                let v = norm::rmsnorm_no_scale(l.f(), x_v, head as u32, 1e-6)?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let weight_v = l.read(wt)?;
                let bias_v = l.read(bt)?;
                let o_y = ln;
                let v = norm::layernorm(l.f(), x_v, weight_v, bias_v, 1e-5)?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let bias_v = l.read(bt)?;
                let out_v = l.read(biased)?;
                let o_out = biased;
                let v = norm::add_bias(l.f(), bias_v, out_v)?;
                l.land(o_out, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let bias_v = l.read(bt)?;
                let scale_v = l.read(wt)?;
                let out_v = l.read(std)?;
                let o_out = std;
                let v = norm::standardize(l.f(), bias_v, scale_v, out_v)?;
                l.land(o_out, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(ms)?;
                let o_x = ms;
                let v = norm::mul_scalar(l.f(), 0.3, x_v)?;
                l.land(o_x, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(ss)?;
                let o_x = ss;
                let v = norm::silu_scaled(l.f(), 1.7, x_v)?;
                l.land(o_x, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let s_v = l.read(s)?;
                let x_v = l.read(sc)?;
                let o_x = sc;
                let v = norm::scale(l.f(), s_v, x_v)?;
                l.land(o_x, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let runs = |axis: usize, g: &dyn Fn(usize) -> f32| -> Vec<f32> {
        let mut out = vec![0f32; xs.len()];
        for (run, c) in xs.chunks(axis).enumerate() {
            let inv = rms(c, 1e-6);
            for (i, v) in c.iter().enumerate() {
                let at = run * axis + i;
                out[at] = round_bf16(g(at) * (v * inv));
            }
        }
        out
    };
    assert_close(
        &b.read_f32(per_head),
        &runs(head, &|at| hs[at % head]),
        1e-2,
        1e-2,
    );
    assert_close(
        &b.read_f32(grouped),
        &runs(group, &|at| 1.0 + ws[at % width]),
        1e-2,
        1e-2,
    );
    assert_close(&b.read_f32(no_scale), &runs(head, &|_| 1.0), 1e-2, 1e-2);
    let mut want_ln = vec![0f32; xs.len()];
    for (row, c) in xs.chunks(width).enumerate() {
        let mean = c.iter().sum::<f32>() / width as f32;
        let var = c.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for (i, v) in c.iter().enumerate() {
            want_ln[row * width + i] = round_bf16((v - mean) * inv * ws[i] + bs[i]);
        }
    }
    assert_close(&b.read_f32(ln), &want_ln, 1e-2, 1e-2);
    let each = |f: &dyn Fn(usize, f32) -> f32| -> Vec<f32> {
        xs.iter()
            .enumerate()
            .map(|(at, &v)| round_bf16(f(at % width, v)))
            .collect()
    };
    assert_close(&b.read_f32(biased), &each(&|c, v| v + bs[c]), 0.0, 0.0);
    assert_close(
        &b.read_f32(std),
        &each(&|c, v| (v - bs[c]) * ws[c]),
        0.0,
        0.0,
    );
    assert_close(
        &b.read_f32(ms),
        &each(&|_, v| v * round_bf16(0.3)),
        0.0,
        0.0,
    );
    assert_close(
        &b.read_f32(ss),
        &each(&|_, v| (v * 1.7) * sigmoid(v * 1.7)),
        1e-2,
        1e-2,
    );
    assert_close(&b.read_f32(sc), &each(&|_, v| v * 1.5), 0.0, 0.0);
}
