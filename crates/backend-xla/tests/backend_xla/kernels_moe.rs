//! The MoE family (routers, selects, the routed MLP) against host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::handle::Bank;
use backend_xla::lower::stablehlo::linear::moe;
use dtype::Dtype;

fn hash(i: usize, seed: u32) -> u32 {
    (i as u32)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(seed.wrapping_mul(40503))
        .rotate_left(13)
        .wrapping_mul(0x9E37_79B1)
}

/// bf16-exact values in `[-1, 1)`.
fn data(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| round_bf16(((hash(i, seed) >> 8) % 2000) as f32 / 1000.0 - 1.0))
        .collect()
}

/// Router logits: each row a permutation of distinct steps of 0.25 around 0.
fn logits(rows: usize, width: usize, seed: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        let mut idx: Vec<usize> = (0..width).collect();
        idx.sort_by_key(|&i| hash(r * 1000 + i, seed));
        for &i in &idx {
            out.push(round_bf16((i as f32 - width as f32 / 2.0) * 0.25));
        }
    }
    out
}

/// Indices of the `k` largest ranks, ties to the lowest index.
fn topk(rank: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..rank.len()).collect();
    idx.sort_by(|&a, &b| rank[b].partial_cmp(&rank[a]).unwrap().then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn sqrt_softplus(x: f32) -> f32 {
    let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
    sp.max(0.0).sqrt()
}

fn renorm(w: &mut [f32], renormalize: bool, scaling: f32) {
    let sum: f32 = w.iter().sum();
    let scale = if renormalize && sum > 0.0 {
        scaling / sum
    } else {
        scaling
    };
    for v in w {
        *v *= scale;
    }
}

#[test]
fn the_routers_answer_the_host() {
    let (t, e, k) = (5usize, 12usize, 3usize);
    let lg = logits(t, e, 1);
    let gain = data(e, 2);
    let corr: Vec<f32> = data(e, 3).iter().map(|v| v * 0.1).collect();
    let (sink, se) = (2usize, 10usize);
    let lg_sink = logits(t, se + sink, 4);
    let corr_sink: Vec<f32> = data(se, 5).iter().map(|v| v * 0.1).collect();

    let mut b = Bench::new();
    let x = b.bf16(t as u32, e as u32, &lg);
    let xs = b.bf16(t as u32, (se + sink) as u32, &lg_sink);
    let g = b.bf16(1, e as u32, &gain);
    let c = b.f32(1, e as u32, &corr);
    let cs = b.f32(1, se as u32, &corr_sink);
    let gs = b.f32(1, 1, &[0.75]);
    let mut outs = Vec::new();
    for _ in 0..6 {
        outs.push((
            b.zeros(Dtype::I32, t as u32, k as u32),
            b.zeros(Dtype::F32, t as u32, k as u32),
        ));
    }
    let wide = (
        b.zeros(Dtype::I32, t as u32, 14),
        b.zeros(Dtype::F32, t as u32, 14),
    );
    let sunk = (
        b.zeros(Dtype::I32, t as u32, (k + sink) as u32),
        b.zeros(Dtype::F32, t as u32, (k + sink) as u32),
    );
    let groups = b.zeros(Dtype::I32, t as u32, 4);
    let o = outs.clone();
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let logits_v = l.read(x)?;
                let o_routes = o[0].0;
                let o_weights = o[0].1;
                let (v0, v1) = moe::topk_softmax(
                    l.f(),
                    logits_v,
                    e as u32,
                    k as u32,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let logits_v = l.read(x)?;
                let scale_v = l.read(g)?;
                let o_routes = o[1].0;
                let o_weights = o[1].1;
                let (v0, v1) = moe::topk_softmax_scaled(
                    l.f(),
                    logits_v,
                    scale_v,
                    e as u32,
                    k as u32,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let logits_v = l.read(x)?;
                let o_routes = o[2].0;
                let o_weights = o[2].1;
                let (v0, v1) = moe::topk_sigmoid(
                    l.f(),
                    logits_v,
                    e as u32,
                    k as u32,
                    true,
                    2.5,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let logits_v = l.read(x)?;
                let bias_v = l.read(c)?;
                let o_routes = o[3].0;
                let o_weights = o[3].1;
                let (v0, v1) = moe::topk_sigmoid_biased(
                    l.f(),
                    logits_v,
                    bias_v,
                    e as u32,
                    k as u32,
                    false,
                    1.5,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let logits_v = l.read(x)?;
                let bias_v = l.read(c)?;
                let o_routes = o[4].0;
                let o_weights = o[4].1;
                let (v0, v1) = moe::topk_sqrt_softplus(
                    l.f(),
                    logits_v,
                    bias_v,
                    e as u32,
                    k as u32,
                    true,
                    1.0,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let logits_v = l.read(x)?;
                let bias_v = l.read(c)?;
                let o_routes = o[5].0;
                let o_weights = o[5].1;
                let (v0, v1) = moe::predict_route(
                    l.f(),
                    logits_v,
                    bias_v,
                    e as u32,
                    k as u32,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            })?;
            // A fan-out past the expert count: the tail lands expert 0 at weight 0.
            backend_xla::lower::lower(ctx, |l| {
                let logits_v = l.read(x)?;
                let o_routes = wide.0;
                let o_weights = wide.1;
                let (v0, v1) = moe::topk_sigmoid(
                    l.f(),
                    logits_v,
                    e as u32,
                    14,
                    true,
                    1.0,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let logits_v = l.read(xs)?;
                let correction_bias_v = l.read_opt(Some(cs))?;
                let global_scale_v = l.read_opt(Some(gs))?;
                let o_routes = sunk.0;
                let o_weights = sunk.1;
                let (v0, v1) = moe::topk_sigmoid_sink(
                    l.f(),
                    logits_v,
                    correction_bias_v,
                    global_scale_v,
                    se as u32,
                    k as u32,
                    sink as u32,
                    2.0,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let o_routes = groups;
                let v = moe::group_routes(l.f(), 4, o_routes.landing())?;
                l.land(o_routes, v)
            })
        })
        .unwrap()
    {
        return;
    }

    let mut want_r: Vec<Vec<i32>> = vec![Vec::new(); 6];
    let mut want_w: Vec<Vec<f32>> = vec![Vec::new(); 6];
    let (mut wide_r, mut wide_w) = (Vec::new(), Vec::new());
    for r in 0..t {
        let row = &lg[r * e..(r + 1) * e];
        // softmax, plain and scaled
        let pick = topk(row, k);
        let mx = pick.iter().map(|&i| row[i]).fold(f32::MIN, f32::max);
        let sum: f32 = pick.iter().map(|&i| (row[i] - mx).exp()).sum();
        for &i in &pick {
            let w = (row[i] - mx).exp() / sum;
            want_r[0].push(i as i32);
            want_w[0].push(w);
            want_r[1].push(i as i32);
            want_w[1].push(w * gain[i]);
        }
        // sigmoid family
        let sig: Vec<f32> = row.iter().map(|&v| sigmoid(v)).collect();
        let ssp: Vec<f32> = row.iter().map(|&v| sqrt_softplus(v)).collect();
        let cases: [(usize, &[f32], bool, bool, f32); 4] = [
            (2, &sig, false, true, 2.5),
            (3, &sig, true, false, 1.5),
            (4, &ssp, true, true, 1.0),
            (5, &ssp, true, false, 1.0),
        ];
        for (slot, score, biased, renormalize, scaling) in cases {
            let rank: Vec<f32> = (0..e)
                .map(|i| score[i] + if biased { corr[i] } else { 0.0 })
                .collect();
            let pick = topk(&rank, k);
            let mut w: Vec<f32> = pick.iter().map(|&i| score[i]).collect();
            renorm(&mut w, renormalize, scaling);
            want_r[slot].extend(pick.iter().map(|&i| i as i32));
            want_w[slot].extend(w);
        }
        let pick = topk(&sig, e);
        let mut w: Vec<f32> = pick.iter().map(|&i| sig[i]).collect();
        w.extend([0.0, 0.0]);
        renorm(&mut w, true, 1.0);
        wide_r.extend(pick.iter().map(|&i| i as i32));
        wide_r.extend([0, 0]);
        wide_w.extend(w);
    }
    for s in 0..6 {
        assert_eq!(b.read_i32(outs[s].0), want_r[s], "router {s} routes");
        assert_close(&b.read_f32(outs[s].1), &want_w[s], 1e-6, 1e-4);
    }
    assert_eq!(b.read_i32(wide.0), wide_r);
    assert_close(&b.read_f32(wide.1), &wide_w, 1e-6, 1e-4);

    let (mut sr, mut sw) = (Vec::new(), Vec::new());
    for r in 0..t {
        let row = &lg_sink[r * (se + sink)..(r + 1) * (se + sink)];
        let sig: Vec<f32> = row.iter().map(|&v| sigmoid(v)).collect();
        let rank: Vec<f32> = (0..se).map(|i| sig[i] + corr_sink[i]).collect();
        let pick = topk(&rank, k);
        let mut w: Vec<f32> = pick.iter().map(|&i| sig[i]).collect();
        let mut ids: Vec<i32> = pick.iter().map(|&i| i as i32).collect();
        for s in 0..sink {
            ids.push((se + s) as i32);
            w.push(sig[se + s]);
        }
        let sum: f32 = w.iter().sum();
        let scale = 2.0 * 0.75 / (sum + 1e-20);
        sr.extend(ids);
        sw.extend(w.iter().map(|v| v * scale));
    }
    assert_eq!(b.read_i32(sunk.0), sr);
    assert_close(&b.read_f32(sunk.1), &sw, 1e-6, 1e-4);

    let want_g: Vec<i32> = (0..t).flat_map(|_| 0..4).collect();
    assert_eq!(b.read_i32(groups), want_g);
}

/// GLM-5.3-Flash routes on f32 logits, never rounded to bf16.
#[test]
fn a_sigmoid_router_reads_f32_logits_unrounded() {
    let (t, e, k) = (4usize, 12usize, 3usize);
    // Logits a bf16 rounding would tie: distinct only past bf16's precision.
    let lg: Vec<f32> = logits(t, e, 6).iter().map(|v| 1.0 + v * 1e-3).collect();
    let corr: Vec<f32> = data(e, 8).iter().map(|v| v * 1e-6).collect();
    let mut b = Bench::new();
    let x = b.f32(t as u32, e as u32, &lg);
    let c = b.f32(1, e as u32, &corr);
    let routes = b.zeros(Dtype::I32, t as u32, k as u32);
    let weights = b.zeros(Dtype::F32, t as u32, k as u32);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let logits_v = l.read(x)?;
                let bias_v = l.read(c)?;
                let (v0, v1) = moe::topk_sigmoid_biased(
                    l.f(),
                    logits_v,
                    bias_v,
                    e as u32,
                    k as u32,
                    true,
                    2.5,
                    routes.landing(),
                    weights.landing(),
                )?;
                l.land(routes, v0)?;
                l.land(weights, v1)
            })
        })
        .unwrap()
    {
        return;
    }
    let (mut want_r, mut want_w) = (Vec::new(), Vec::new());
    for r in 0..t {
        let sig: Vec<f32> = lg[r * e..(r + 1) * e].iter().map(|&v| sigmoid(v)).collect();
        let rank: Vec<f32> = (0..e).map(|i| sig[i] + corr[i]).collect();
        let pick = topk(&rank, k);
        let mut w: Vec<f32> = pick.iter().map(|&i| sig[i]).collect();
        renorm(&mut w, true, 2.5);
        want_r.extend(pick.iter().map(|&i| i as i32));
        want_w.extend(w);
    }
    assert_eq!(b.read_i32(routes), want_r);
    assert_close(&b.read_f32(weights), &want_w, 1e-6, 1e-4);
}

// ---------------------------------------------------------------- matmuls

/// A host expert bank: dequantized f32 weights `[E, N, K]` plus the planes a
/// kernel reads.
struct HostBank {
    w: Vec<f32>,
    codes: Vec<u8>,
    scales: Vec<f32>,
    biases: Option<Vec<f32>>,
    scale_bytes: Vec<u8>,
    group: u32,
    bits: u32,
    /// Land the codes as little-endian u32 words instead of bytes.
    words: bool,
}

fn dense_bank(e: usize, n: usize, k: usize, seed: u32) -> HostBank {
    let w: Vec<f32> = data(e * n * k, seed)
        .iter()
        .map(|v| round_bf16(v * 0.25))
        .collect();
    HostBank {
        w,
        codes: Vec::new(),
        scales: Vec::new(),
        biases: None,
        scale_bytes: Vec::new(),
        group: 0,
        bits: 16,
        words: false,
    }
}

impl HostBank {
    fn land(&self, b: &mut Bench, e: usize) -> Bank {
        let e32 = e as u32;
        let codes = if self.words {
            let w: Vec<u32> = self
                .codes
                .chunks(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            b.u32(e32, (w.len() / e) as u32, &w)
        } else {
            b.u8(e32, (self.codes.len() / e) as u32, &self.codes)
        };
        let (scales, biases) = match &self.biases {
            Some(bi) => (
                b.bf16(e32, (self.scales.len() / e) as u32, &self.scales),
                Some(b.bf16(e32, (bi.len() / e) as u32, bi)),
            ),
            None => (
                b.u8(e32, (self.scale_bytes.len() / e) as u32, &self.scale_bytes),
                None,
            ),
        };
        Bank {
            codes,
            scales,
            biases,
            group: self.group,
            bits: self.bits,
        }
    }

    fn dense(&self, b: &mut Bench, e: usize) -> backend_xla::handle::Tensor {
        b.bf16(e as u32, (self.w.len() / e) as u32, &self.w)
    }
}

/// `y[p] = W[routes[p]] · x_row(p) (+ bias)`, rows with a route outside the
/// bank keep `prev`.
#[allow(clippy::too_many_arguments)]
fn select_ref(
    w: &[f32],
    e: usize,
    n: usize,
    k: usize,
    x: &[f32],
    per_token: bool,
    routes: &[i32],
    top_k: usize,
    bias: Option<&[f32]>,
    prev: f32,
) -> Vec<f32> {
    let mut y = vec![prev; routes.len() * n];
    for (p, &r) in routes.iter().enumerate() {
        if r < 0 || r as usize >= e {
            continue;
        }
        let r = r as usize;
        let xr = if per_token { p / top_k } else { p };
        for c in 0..n {
            let mut acc: f32 = (0..k).map(|j| w[(r * n + c) * k + j] * x[xr * k + j]).sum();
            if let Some(bi) = bias {
                acc += bi[r * n + c];
            }
            y[p * n + c] = round_bf16(acc);
        }
    }
    y
}

const PREV: f32 = 7.0;

/// Runs one select entry over a small (gather) and a large (ragged) fire.
fn check_select(bank: &HostBank, e: usize, n: usize, k: usize, which: &str) {
    let bias = data(e * n, 21);
    // (tokens, top_k): 2x2 = 4 pairs < e gathers; 5x3 = 15 pairs sorts;
    // then 15 pairs crowding one expert (more rows than a tile of the loop).
    for (t, tk, crowded) in [(2usize, 2usize, false), (5, 3, false), (5, 3, true)] {
        let x = data(t * k, 22);
        let mut routes: Vec<i32> = (0..t * tk)
            .map(|i| (hash(i, 23 + t as u32) % e as u32) as i32)
            .collect();
        if crowded {
            for (i, r) in routes.iter_mut().enumerate() {
                if i % 7 != 3 {
                    *r = 1;
                }
            }
        }
        routes[1] = -1;
        let mut b = Bench::new();
        let xt = b.bf16(t as u32, k as u32, &x);
        let rt = b.i32(t as u32, tk as u32, &routes);
        let bt = b.bf16(e as u32, n as u32, &bias);
        let prev = vec![PREV; t * tk * n];
        let y = b.bf16((t * tk) as u32, n as u32, &prev);
        let biased = which == "bias";
        let run = match which {
            "dense" => {
                let d = bank.dense(&mut b, e);
                b.run(|ctx| {
                    backend_xla::lower::lower(ctx, |l| {
                        let x_v = l.read(xt)?;
                        let routes_v = l.read(rt)?;
                        let y_v = l.read(y)?;
                        let bank_v = l.read(d)?;
                        let o_y = y;
                        let tuning = l.tuning();
                        let v = moe::matmul_select(l.f(), x_v, bank_v, routes_v, y_v, tuning)?;
                        l.land(o_y, v)
                    })
                })
            }
            _ => {
                let bk = bank.land(&mut b, e);
                if biased {
                    b.run(|ctx| {
                        backend_xla::lower::lower(ctx, |l| {
                            let x_v = l.read(xt)?;
                            let routes_v = l.read(rt)?;
                            let bias_v = l.read(bt)?;
                            let y_v = l.read(y)?;
                            let bank_v = l.bank(bk)?;
                            let o_y = y;
                            let tuning = l.tuning();
                            let v = moe::matmul_select_bias(
                                l.f(),
                                x_v,
                                bank_v,
                                bias_v,
                                routes_v,
                                y_v,
                                tuning,
                            )?;
                            l.land(o_y, v)
                        })
                    })
                } else {
                    b.run(|ctx| {
                        backend_xla::lower::lower(ctx, |l| {
                            let x_v = l.read(xt)?;
                            let routes_v = l.read(rt)?;
                            let y_v = l.read(y)?;
                            let bank_v = l.bank(bk)?;
                            let o_y = y;
                            let tuning = l.tuning();
                            let v = moe::matmul_select_quant(
                                l.f(),
                                x_v,
                                bank_v,
                                routes_v,
                                y_v,
                                tuning,
                            )?;
                            l.land(o_y, v)
                        })
                    })
                }
            }
        };
        if !run.unwrap_or_else(|err| panic!("{which}: {err}\n{}", b.last_module)) {
            return;
        }
        let want = select_ref(
            &bank.w,
            e,
            n,
            k,
            &x,
            true,
            &routes,
            tk,
            biased.then_some(&bias[..]),
            PREV,
        );
        let got = b.read_f32(y);
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert_close(&got, &want, 0.01 * scale.max(1.0), 1e-2);
    }
}

#[test]
fn a_dense_select_answers_the_host_gathered_and_sorted() {
    let (e, n, k) = (6, 24, 96);
    check_select(&dense_bank(e, n, k, 30), e, n, k, "dense");
}

/// The routed MLP on one sort (`moe::experts`) lands, for every token, the
/// sum the gate-up select, its GLU, the down select and the weighted sum
/// land one by one, under either GLU, at a prefill's pairs and at a batch's:
/// to bf16 rounding (it weighs each row before the down leg, not after).
#[test]
fn the_routed_mlp_on_one_sort_answers_its_parts() {
    let (e, h) = (8usize, 256usize);
    for (t, tk, glu, i) in [
        (40usize, 4usize, moe::ExpertGlu::Swiglu, 128usize),
        (9, 2, moe::ExpertGlu::GegluTanh, 128),
        (1100, 4, moe::ExpertGlu::Swiglu, 128),
        // Halves of whole bf16 row tiles but not lane tiles (Gemma-4-26B-A4B's
        // 704 in small), at a prompt's 128-row tiles.
        (1100, 4, moe::ExpertGlu::GegluTanh, 176),
    ] {
        let x = data(t * h, 61);
        let wu: Vec<f32> = data(e * 2 * i * h, 62)
            .iter()
            .map(|v| round_bf16(v * 0.125))
            .collect();
        let wd: Vec<f32> = data(e * h * i, 63)
            .iter()
            .map(|v| round_bf16(v * 0.125))
            .collect();
        let routes: Vec<i32> = (0..t * tk)
            .map(|p| ((hash(p / tk, 64) as usize + p % tk) % e) as i32)
            .collect();
        let weights: Vec<f32> = data(t * tk, 65).iter().map(|v| v.abs()).collect();
        let run = |fused: bool, steps: i64, segment: i64, in_kernel: bool, one: i64| {
            let mut b = Bench::new().with_tuning(backend_xla::lower::stablehlo::tuning::Tuning {
                moe_gmm_run: steps,
                moe_segment_tokens: segment,
                moe_gmm_glu: in_kernel,
                moe_gmm_fuse_from: one,
                ..backend_xla::lower::stablehlo::tuning::Tuning::DEFAULT
            });
            let xt = b.bf16(t as u32, h as u32, &x);
            let ut = b.bf16(e as u32, (2 * i * h) as u32, &wu);
            let dt = b.bf16(e as u32, (h * i) as u32, &wd);
            let rt = b.i32(t as u32, tk as u32, &routes);
            let gt = b.f32(t as u32, tk as u32, &weights);
            let packed = b.zeros(Dtype::Bf16, (t * tk) as u32, (2 * i) as u32);
            let hidden = b.zeros(Dtype::Bf16, (t * tk) as u32, i as u32);
            let routed = b.zeros(Dtype::Bf16, (t * tk) as u32, h as u32);
            let y = b.zeros(Dtype::Bf16, t as u32, h as u32);
            let ran = b.run(|ctx| {
                if fused {
                    return backend_xla::lower::lower(ctx, |l| {
                        let (x_v, u_v, r_v) = (l.read(xt)?, l.read(ut)?, l.read(rt)?);
                        let (d_v, g_v) = (l.read(dt)?, l.read(gt)?);
                        let tuning = l.tuning();
                        let v = moe::experts(
                            l.f(),
                            x_v,
                            u_v,
                            r_v,
                            packed.landing(),
                            glu,
                            i as u32,
                            d_v,
                            routed.landing(),
                            g_v,
                            y.landing(),
                            tuning,
                        )?
                        .expect("the kernel takes both banks");
                        l.land(y, v)
                    });
                }
                backend_xla::lower::lower(ctx, |l| {
                    let (x_v, u_v, r_v, p_v) =
                        (l.read(xt)?, l.read(ut)?, l.read(rt)?, l.read(packed)?);
                    let tuning = l.tuning();
                    let v = moe::matmul_select(l.f(), x_v, u_v, r_v, p_v, tuning)?;
                    l.land(packed, v)
                })?;
                backend_xla::lower::lower(ctx, |l| {
                    let p_v = l.read(packed)?;
                    let v = match glu {
                        moe::ExpertGlu::Swiglu => {
                            backend_xla::lower::stablehlo::linear::mlp::swiglu(
                                l.f(),
                                p_v,
                                i as u32,
                                hidden.landing(),
                            )?
                        }
                        moe::ExpertGlu::GegluTanh => {
                            backend_xla::lower::stablehlo::linear::mlp::geglu_tanh_packed(
                                l.f(),
                                p_v,
                                i as u32,
                                hidden.landing(),
                            )?
                        }
                    };
                    l.land(hidden, v)
                })?;
                backend_xla::lower::lower(ctx, |l| {
                    let (h_v, d_v, r_v, o_v) =
                        (l.read(hidden)?, l.read(dt)?, l.read(rt)?, l.read(routed)?);
                    let tuning = l.tuning();
                    let v = moe::matmul_select(l.f(), h_v, d_v, r_v, o_v, tuning)?;
                    l.land(routed, v)
                })?;
                backend_xla::lower::lower(ctx, |l| {
                    let (o_v, g_v) = (l.read(routed)?, l.read(gt)?);
                    let v = moe::weighted_sum(l.f(), o_v, g_v, y.landing())?;
                    l.land(y, v)
                })
            });
            if !ran.unwrap_or_else(|err| panic!("{err}\n{}", b.last_module)) {
                return None;
            }
            Some(b.read_f32(y))
        };
        let (Some(fused), Some(parts), Some(stepped), Some(segmented), Some(inside), Some(one)) = (
            run(true, 1, 0, false, 0),
            run(false, 1, 0, false, 0),
            run(true, 4, 0, false, 0),
            run(true, 4, 128, false, 0),
            run(true, 4, 0, true, 0),
            run(true, 4, 0, true, 1),
        ) else {
            return;
        };
        let scale = parts.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert_close(&fused, &parts, 0.01 * scale.max(1.0), 1e-2);
        // Four of an expert's tiles a step land what a step a tile does.
        assert_eq!(stepped, fused);
        // Each token's rows summed a block of tokens at a time: the one-hot
        // dot's sums, to the order their f32 terms add in.
        assert_close(&segmented, &stepped, 1e-4 * scale.max(1.0), 1e-5);
        // The GLU and each row's weight in the gate-up kernel: its parts', to
        // a bf16 rounding of the rows between the legs.
        assert_close(&inside, &parts, 0.01 * scale.max(1.0), 1e-2);
        // Both legs in one kernel: the two kernels' rows, bit for bit.
        assert_eq!(one, inside);
    }
}

/// A sigmoid pick limited to its best groups (DeepSeek-V3's): the experts
/// split in equal groups, each scored by its two best biased scores, and
/// the top-k drawn only from the kept best groups; weights are the picks'
/// own scores, renormalized and scaled. Biased and plain.
#[test]
fn a_grouped_pick_draws_only_from_its_best_groups() {
    let (t, e, k, count, kept) = (6usize, 16usize, 4usize, 4usize, 2usize);
    let lg = logits(t, e, 7);
    let corr: Vec<f32> = data(e, 8).iter().map(|v| v * 0.1).collect();
    let mut b = Bench::new();
    let x = b.bf16(t as u32, e as u32, &lg);
    let c = b.f32(1, e as u32, &corr);
    let outs: Vec<_> = (0..2)
        .map(|_| {
            (
                b.zeros(Dtype::I32, t as u32, k as u32),
                b.zeros(Dtype::F32, t as u32, k as u32),
            )
        })
        .collect();
    let groups = moe::Groups {
        count: count as u32,
        kept: kept as u32,
    };
    if !b
        .run(|ctx| {
            for (biased, &(o_routes, o_weights)) in [true, false].into_iter().zip(&outs) {
                backend_xla::lower::lower(ctx, |l| {
                    let logits_v = l.read(x)?;
                    let bias_v = l.read_opt(biased.then_some(c))?;
                    let (v0, v1) = moe::topk_sigmoid_grouped(
                        l.f(),
                        logits_v,
                        bias_v,
                        e as u32,
                        k as u32,
                        true,
                        2.5,
                        groups,
                        o_routes.landing(),
                        o_weights.landing(),
                    )?;
                    l.land(o_routes, v0)?;
                    l.land(o_weights, v1)?;
                    Ok(())
                })?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    let size = e / count;
    let mut narrowed = 0;
    for (biased, &(o_routes, o_weights)) in [true, false].into_iter().zip(&outs) {
        let (mut want_r, mut want_w) = (Vec::new(), Vec::new());
        for r in 0..t {
            let sig: Vec<f32> = lg[r * e..(r + 1) * e].iter().map(|&v| sigmoid(v)).collect();
            let rank: Vec<f32> = (0..e)
                .map(|i| sig[i] + if biased { corr[i] } else { 0.0 })
                .collect();
            let score: Vec<f32> = rank
                .chunks(size)
                .map(|g| topk(g, 2).iter().map(|&i| g[i]).sum())
                .collect();
            let best = topk(&score, kept);
            let masked: Vec<f32> = (0..e)
                .map(|i| {
                    if best.contains(&(i / size)) {
                        rank[i]
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect();
            let pick = topk(&masked, k);
            if pick != topk(&rank, k) {
                narrowed += 1;
            }
            let mut w: Vec<f32> = pick.iter().map(|&i| sig[i]).collect();
            renorm(&mut w, true, 2.5);
            want_r.extend(pick.iter().map(|&i| i as i32));
            want_w.extend(w);
        }
        assert_eq!(b.read_i32(o_routes), want_r, "biased {biased}: the routes");
        assert_close(&b.read_f32(o_weights), &want_w, 1e-5, 1e-5);
    }
    assert!(narrowed > 0, "no row's pick is narrowed by its groups");
}
