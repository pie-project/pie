//! The hyper-connection family against host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::lower::stablehlo::elemwise::hc;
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

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

const M: usize = 3;
const H: usize = 40;
const ROWS: usize = 5;

fn sinkhorn(logits: &[f32], m: usize, iters: u32, eps: f32) -> Vec<f32> {
    let mut c = vec![0f32; m * m];
    for i in 0..m {
        let row = &logits[i * m..(i + 1) * m];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = row.iter().map(|v| (v - mx).exp()).collect();
        let s: f32 = e.iter().sum();
        for j in 0..m {
            c[i * m + j] = e[j] / s + eps;
        }
    }
    let col = |c: &mut Vec<f32>| {
        for j in 0..m {
            let s: f32 = (0..m).map(|i| c[i * m + j]).sum::<f32>() + eps;
            for i in 0..m {
                c[i * m + j] /= s;
            }
        }
    };
    let row = |c: &mut Vec<f32>| {
        for i in 0..m {
            let s: f32 = (0..m).map(|j| c[i * m + j]).sum::<f32>() + eps;
            for j in 0..m {
                c[i * m + j] /= s;
            }
        }
    };
    col(&mut c);
    for _ in 1..iters {
        row(&mut c);
        col(&mut c);
    }
    c
}

#[test]
fn the_mhc_chain_norms_projects_gates_folds_and_collapses() {
    let mix_hc = 2 * M + M * M;
    let streams = data(ROWS * M * H, 10);
    let fn_w: Vec<f32> = data(mix_hc * M * H, 11).iter().map(|v| v * 0.3).collect();
    let fn_c: Vec<f32> = data(M * M * H, 12).iter().map(|v| v * 0.3).collect();
    let scale = [0.8f32, 1.1, 0.9];
    let base: Vec<f32> = data(mix_hc, 13).iter().map(|v| v * 0.5).collect();
    let x = data(ROWS * H, 14);
    let (gate_eps, alpha, iters) = (1e-6f32, 2.0f32, 5u32);
    let mut b = Bench::new();
    let (r, h, mh) = (ROWS as u32, H as u32, (M * H) as u32);
    let st = b.bf16(r, mh, &streams);
    let normed = b.zeros(Dtype::F32, r, mh);
    let fw = b.f32(mix_hc as u32, mh, &fn_w);
    let mixes = b.zeros(Dtype::F32, r, mix_hc as u32);
    let sc = b.f32(1, 3, &scale);
    let bs = b.f32(1, mix_hc as u32, &base);
    let li = b.zeros(Dtype::Bf16, r, h);
    let post = b.zeros(Dtype::F32, r, M as u32);
    let comb = b.zeros(Dtype::F32, r, (M * M) as u32);
    let xt = b.bf16(r, h, &x);
    let folded = b.zeros(Dtype::Bf16, r, mh);
    let fc = b.f32(M as u32, mh, &fn_c);
    let cm = b.zeros(Dtype::F32, r, M as u32);
    let col = b.zeros(Dtype::Bf16, r, h);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let streams_v = l.read(st)?;
                let o_y = normed;
                let v = hc::rmsnorm_f32(l.f(), streams_v, 1e-6, o_y.landing())?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let normed_v = l.read(normed)?;
                let hc_fn_v = l.read(fw)?;
                let o_mixes = mixes;
                let v = hc::project(l.f(), normed_v, hc_fn_v, M as u32, o_mixes.landing())?;
                l.land(o_mixes, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let normed_v = l.read(mixes)?;
                let scale_v = l.read(sc)?;
                let base_v = l.read(bs)?;
                let streams_v = l.read(st)?;
                let o_x = li;
                let o_post_mix = post;
                let o_comb_mix = comb;
                let (v0, v1, v2) = hc::gates(
                    l.f(),
                    normed_v,
                    streams_v,
                    scale_v,
                    base_v,
                    M as u32,
                    gate_eps,
                    alpha,
                    iters,
                    o_x.landing(),
                    o_post_mix.landing(),
                    o_comb_mix.landing(),
                )?;
                l.land(o_post_mix, v0)?;
                l.land(o_comb_mix, v1)?;
                l.land(o_x, v2)?;
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(xt)?;
                let post_mix_v = l.read(post)?;
                let comb_mix_v = l.read(comb)?;
                let streams_v = l.read(st)?;
                let o_y = folded;
                let v = hc::fold(l.f(), x_v, streams_v, post_mix_v, comb_mix_v, o_y.landing())?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let normed_v = l.read(normed)?;
                let hc_fn_v = l.read(fc)?;
                let o_mixes = cm;
                let v = hc::project(l.f(), normed_v, hc_fn_v, M as u32, o_mixes.landing())?;
                l.land(o_mixes, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let mixes_v = l.read(cm)?;
                let streams_v = l.read(st)?;
                let scale_v = l.read(sc)?;
                let base_v = l.read(bs)?;
                let o_y = col;
                let v = hc::collapse(
                    l.f(),
                    mixes_v,
                    streams_v,
                    scale_v,
                    base_v,
                    M as u32,
                    gate_eps,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let got_normed = b.read_f32(normed);
    let got_mixes = b.read_f32(mixes);
    let got_post = b.read_f32(post);
    let got_comb = b.read_f32(comb);
    let mut w_normed = vec![0f32; ROWS * M * H];
    let mut w_mixes = vec![0f32; ROWS * mix_hc];
    let mut w_li = vec![0f32; ROWS * H];
    let mut w_post = vec![0f32; ROWS * M];
    let mut w_comb = vec![0f32; ROWS * M * M];
    let mut w_fold = vec![0f32; ROWS * M * H];
    let mut w_cm = vec![0f32; ROWS * M];
    let mut w_col = vec![0f32; ROWS * H];
    let fc_w = &fn_c;
    for n in 0..ROWS {
        let row = &streams[n * M * H..(n + 1) * M * H];
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / (M * H) as f32 + 1e-6).sqrt();
        let nr: Vec<f32> = row.iter().map(|v| v * inv).collect();
        w_normed[n * M * H..(n + 1) * M * H].copy_from_slice(&nr);
        for o in 0..mix_hc {
            w_mixes[n * mix_hc + o] = (0..M * H).map(|d| nr[d] * fn_w[o * M * H + d]).sum();
        }
        for o in 0..M {
            w_cm[n * M + o] = (0..M * H).map(|d| nr[d] * fc_w[o * M * H + d]).sum();
        }
        // Gates read the device's mixes, so this test checks each stage on
        // its own inputs.
        let mix = &got_mixes[n * mix_hc..(n + 1) * mix_hc];
        let pre: Vec<f32> = (0..M)
            .map(|i| sigmoid(mix[i] * scale[0] + base[i]) + gate_eps)
            .collect();
        for i in 0..M {
            w_post[n * M + i] = sigmoid(mix[M + i] * scale[1] + base[M + i]) * alpha;
        }
        let logits: Vec<f32> = (0..M * M)
            .map(|t| mix[2 * M + t] * scale[2] + base[2 * M + t])
            .collect();
        let c = sinkhorn(&logits, M, iters, gate_eps);
        w_comb[n * M * M..(n + 1) * M * M].copy_from_slice(&c);
        let dpost = &got_post[n * M..(n + 1) * M];
        let dcomb = &got_comb[n * M * M..(n + 1) * M * M];
        for k in 0..H {
            w_li[n * H + k] = round_bf16((0..M).map(|i| pre[i] * row[i * H + k]).sum());
            for j in 0..M {
                let mut acc = dpost[j] * x[n * H + k];
                for i in 0..M {
                    acc += dcomb[i * M + j] * row[i * H + k];
                }
                w_fold[n * M * H + j * H + k] = round_bf16(acc);
            }
        }
        let cmd = &b.read_f32(cm)[n * M..(n + 1) * M];
        let g: Vec<f32> = (0..M)
            .map(|i| sigmoid(cmd[i] * scale[0] + base[i]) + gate_eps)
            .collect();
        for k in 0..H {
            w_col[n * H + k] = round_bf16((0..M).map(|i| g[i] * row[i * H + k]).sum());
        }
    }
    assert_close(&got_normed, &w_normed, 1e-5, 1e-4);
    assert_close(&got_mixes, &w_mixes, 1e-4, 1e-3);
    assert_close(&b.read_f32(cm), &w_cm, 1e-4, 1e-3);
    assert_close(&got_post, &w_post, 1e-5, 1e-4);
    assert_close(&got_comb, &w_comb, 1e-5, 1e-4);
    assert_close(&b.read_f32(li), &w_li, 1e-2, 1e-2);
    assert_close(&b.read_f32(folded), &w_fold, 1e-2, 1e-2);
    assert_close(&b.read_f32(col), &w_col, 1e-2, 1e-2);
}

/// The independent gates (Hunyuan 4's): the row is the pre and post logits
/// alone, the post gate carries the eps the pre gate does, and the combine
/// is the identity.
#[test]
fn independent_gates_weigh_the_streams_and_combine_by_the_identity() {
    let mix_hc = 2 * M;
    let streams = data(ROWS * M * H, 20);
    let mixes: Vec<f32> = data(ROWS * mix_hc, 21).iter().map(|v| v * 3.0).collect();
    let scale = [0.7f32, 1.3];
    let base: Vec<f32> = data(mix_hc, 22).iter().map(|v| v * 0.5).collect();
    let (gate_eps, alpha) = (0.003f32, 1.75f32);
    let mut b = Bench::new();
    let (r, h, mh) = (ROWS as u32, H as u32, (M * H) as u32);
    let st = b.bf16(r, mh, &streams);
    let mx = b.f32(r, mix_hc as u32, &mixes);
    let sc = b.f32(1, 2, &scale);
    let bs = b.f32(1, mix_hc as u32, &base);
    let li = b.zeros(Dtype::Bf16, r, h);
    let post = b.zeros(Dtype::F32, r, M as u32);
    let comb = b.zeros(Dtype::F32, r, (M * M) as u32);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let (mixes_v, streams_v) = (l.read(mx)?, l.read(st)?);
                let (scale_v, base_v) = (l.read(sc)?, l.read(bs)?);
                let (v0, v1, v2) = hc::gates_with(
                    l.f(),
                    mixes_v,
                    streams_v,
                    scale_v,
                    base_v,
                    M as u32,
                    gate_eps,
                    alpha,
                    0,
                    false,
                    li.landing(),
                    post.landing(),
                    comb.landing(),
                )?;
                l.land(post, v0)?;
                l.land(comb, v1)?;
                l.land(li, v2)
            })
        })
        .unwrap()
    {
        return;
    }
    let (mut w_li, mut w_post, mut w_comb) = (Vec::new(), Vec::new(), Vec::new());
    for n in 0..ROWS {
        let mix = &mixes[n * mix_hc..(n + 1) * mix_hc];
        let row = &streams[n * M * H..(n + 1) * M * H];
        let pre: Vec<f32> = (0..M)
            .map(|i| sigmoid(mix[i] * scale[0] + base[i]) + gate_eps)
            .collect();
        w_post.extend(
            (0..M).map(|i| sigmoid(mix[M + i] * scale[1] + base[M + i]) * alpha + gate_eps),
        );
        w_comb.extend((0..M * M).map(|t| if t / M == t % M { 1.0 } else { 0.0 }));
        w_li.extend((0..H).map(|k| round_bf16((0..M).map(|i| pre[i] * row[i * H + k]).sum())));
    }
    assert_close(&b.read_f32(post), &w_post, 1e-5, 1e-4);
    assert_eq!(b.read_f32(comb), w_comb, "the combine is the identity");
    assert_close(&b.read_f32(li), &w_li, 1e-2, 1e-2);
}
