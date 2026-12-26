//! The dense linear family (gemm + fused CUDA forms), the MLP activations and
//! the LoRA correction against host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::lower::stablehlo::linear::{gemm, lora};
use dtype::Dtype;

fn data(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40503))
                .rotate_left(7)
                .wrapping_mul(2_246_822_519);
            round_bf16(((h >> 8) % 2000) as f32 / 1000.0 - 1.0)
        })
        .collect()
}

/// `x · wᵀ`, `x: [m, k]`, `w: [n, k]`, accumulated in f64.
fn gemm_ref(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += f64::from(x[r * k + i]) * f64::from(w[c * k + i]);
            }
            y[r * n + c] = acc as f32;
        }
    }
    y
}

#[test]
fn dense_projections_answer_the_host() {
    let (m, n, k) = (5usize, 10usize, 384usize);
    let xs = data(m * k, 1);
    let ws = data(n * k, 2);
    let (heads, d_rel, extent) = (3usize, 12usize, 20usize);
    let rx = data(m * heads * d_rel, 5);
    let rw = data(d_rel * extent, 6);

    let mut b = Bench::new();
    let x = b.bf16(m as u32, k as u32, &xs);
    let w = b.bf16(n as u32, k as u32, &ws);
    let y = b.zeros(Dtype::Bf16, m as u32, n as u32);
    let head = b.zeros(Dtype::Bf16, m as u32, n as u32);
    let rxt = b.bf16(m as u32, (heads * d_rel) as u32, &rx);
    let rwt = b.bf16(d_rel as u32, extent as u32, &rw);
    let rel = b.zeros(Dtype::F32, m as u32, (heads * extent) as u32);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let act_v = l.read(x)?;
                let w_v = l.read(w)?;
                let o_y = y;
                if let Some(v) = gemm::matmul(l.f(), act_v, w_v, o_y.landing())? {
                    l.land(o_y, v)?;
                }
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let act_v = l.read(x)?;
                let w_v = l.read(w)?;
                let o_y = head;
                if let Some(v) = gemm::lm_head(l.f(), act_v, w_v, o_y.landing())? {
                    l.land(o_y, v)?;
                }
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(rxt)?;
                let w_v = l.read(rwt)?;
                let o_y = rel;
                let v = gemm::rel_bias(
                    l.f(),
                    x_v,
                    w_v,
                    heads as u32,
                    d_rel as u32,
                    extent as u32,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let want = gemm_ref(&xs, &ws, m, n, k);
    assert_close(&b.read_f32(y), &want, 1e-2, 1e-2);
    assert_close(&b.read_f32(head), &want, 1e-2, 1e-2);

    let mut want_r = vec![0.0f32; m * heads * extent];
    for r in 0..m {
        for h in 0..heads {
            for d in 0..extent {
                let mut acc = 0.0f64;
                for j in 0..d_rel {
                    acc +=
                        f64::from(rx[(r * heads + h) * d_rel + j]) * f64::from(rw[j * extent + d]);
                }
                want_r[(r * heads + h) * extent + d] = acc as f32;
            }
        }
    }
    assert_close(&b.read_f32(rel), &want_r, 1e-5, 1e-5);
}

#[test]
fn a_lora_correction_adds_each_rows_own_adapter() {
    let (rows, n_in, n_out, rank, adapters) = (6usize, 96usize, 40usize, 8usize, 3usize);
    let xs = data(rows * n_in, 20);
    let a = data(adapters * rank * n_in, 21);
    let bb = data(adapters * n_out * rank, 22);
    let ys = data(rows * n_out, 23);
    let routes = [0i32, 2, -1, 1, 2, 3];
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, n_in as u32, &xs);
    let at = b.bf16(adapters as u32, (rank * n_in) as u32, &a);
    let bt = b.bf16(adapters as u32, (n_out * rank) as u32, &bb);
    let rt = b.i32(rows as u32, 1, &routes);
    let y = b.bf16(rows as u32, n_out as u32, &ys);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let bank_a_v = l.read(at)?;
                let routes_v = l.read(rt)?;
                let bank_b_v = l.read(bt)?;
                let y_v = l.read(y)?;
                let o_y = y;
                if let Some(v) = lora::correct(l.f(), x_v, bank_a_v, bank_b_v, routes_v, y_v, 1.0)?
                {
                    l.land(o_y, v)?;
                }
                Ok(())
            })
        })
        .unwrap()
    {
        return;
    }
    let mut want = ys.clone();
    for r in 0..rows {
        let ad = routes[r];
        if ad < 0 || ad as usize >= adapters {
            continue;
        }
        let ad = ad as usize;
        let mut waist = vec![0.0f64; rank];
        for (i, t) in waist.iter_mut().enumerate() {
            for c in 0..n_in {
                *t += f64::from(a[(ad * rank + i) * n_in + c]) * f64::from(xs[r * n_in + c]);
            }
        }
        for n in 0..n_out {
            let mut acc = 0.0f64;
            for (i, t) in waist.iter().enumerate() {
                acc += f64::from(bb[(ad * n_out + n) * rank + i]) * t;
            }
            want[r * n_out + n] = round_bf16(ys[r * n_out + n] + acc as f32);
        }
    }
    let got = b.read_f32(y);
    // Rows without an adapter keep their bits.
    for r in [2usize, 5] {
        assert_eq!(
            &got[r * n_out..(r + 1) * n_out],
            &ys[r * n_out..(r + 1) * n_out]
        );
    }
    assert_close(&got, &want, 2e-2, 1e-2);
}

/// `linear.mix_heads` against the host's sum: each of `n` output heads a
/// weighted sum of the `heads` input heads, by either weight order.
#[test]
fn a_head_mix_answers_the_host_s_sum() {
    use backend_xla::lower::stablehlo::linear::mix::mix_heads;
    let (rows, heads, n, d) = (3usize, 4usize, 2usize, 8usize);
    let act: Vec<f32> = (0..rows * heads * d)
        .map(|i| backend_xla::bench::round_bf16(((i * 37 % 23) as f32 - 11.0) / 8.0))
        .collect();
    let w: Vec<f32> = (0..heads * n).map(|i| (i as f32 - 3.0) / 4.0).collect();
    let mut b = backend_xla::bench::Bench::new();
    let a = b.bf16(rows as u32, (heads * d) as u32, &act);
    let wt = b.f32(1, (heads * n) as u32, &w);
    let outs = [false, true].map(|_| b.zeros(dtype::Dtype::F32, rows as u32, (n * d) as u32));
    if !b
        .run(|ctx| {
            for (transposed, o) in [false, true].into_iter().zip(outs) {
                backend_xla::lower::lower(ctx, |l| {
                    let (a_v, w_v) = (l.read(a)?, l.read(wt)?);
                    let v = mix_heads(
                        l.f(),
                        a_v,
                        w_v,
                        heads as u32,
                        n as u32,
                        d as u32,
                        transposed,
                        o.landing(),
                    )?;
                    l.land(o, v)
                })?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    for (transposed, o) in [false, true].into_iter().zip(outs) {
        let mut want = vec![0.0f32; rows * n * d];
        for t in 0..rows {
            for out in 0..n {
                for h in 0..heads {
                    let wv = if transposed {
                        w[out * heads + h]
                    } else {
                        w[h * n + out]
                    };
                    for c in 0..d {
                        want[t * n * d + out * d + c] += wv * act[t * heads * d + h * d + c];
                    }
                }
            }
        }
        backend_xla::bench::assert_close(&b.read_f32(o), &want, 1e-5, 1e-5);
    }
}

/// `linear.batched_matmul` against the host's sum: each head's `k` by its
/// own `n` rows of weight, by either weight order.
#[test]
fn a_product_within_each_head_answers_the_host_s_sum() {
    use backend_xla::lower::stablehlo::linear::mix::batched_matmul;
    let (rows, heads, k, n) = (3usize, 4usize, 8usize, 5usize);
    let act = data(rows * heads * k, 31);
    let w = data(heads * n * k, 32);
    let mut b = Bench::new();
    let a = b.bf16(rows as u32, (heads * k) as u32, &act);
    let wt = b.bf16(heads as u32, (n * k) as u32, &w);
    let outs = [false, true].map(|_| b.zeros(Dtype::F32, rows as u32, (heads * n) as u32));
    if !b
        .run(|ctx| {
            for (transposed, o) in [false, true].into_iter().zip(outs) {
                backend_xla::lower::lower(ctx, |l| {
                    let (a_v, w_v) = (l.read(a)?, l.read(wt)?);
                    let (h, k, n) = (heads as u32, k as u32, n as u32);
                    let v = batched_matmul(l.f(), a_v, w_v, h, k, n, transposed, o.landing())?;
                    l.land(o, v)
                })?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    for (transposed, o) in [false, true].into_iter().zip(outs) {
        let want: Vec<f32> = (0..rows * heads * n)
            .map(|at| {
                let (head, out) = (at / n, at % n);
                (0..k)
                    .map(|i| {
                        let by = if transposed { out * k + i } else { i * n + out };
                        act[head * k + i] * w[head % heads * n * k + by]
                    })
                    .sum()
            })
            .collect();
        assert_close(&b.read_f32(o), &want, 1e-5, 1e-5);
    }
}

/// A product within each head over a weight held as codes, no plain floats,
/// is refused by name.
#[test]
fn a_product_within_each_head_over_codes_is_refused() {
    use backend_xla::lower::stablehlo::linear::mix::batched_matmul;
    let mut b = Bench::new();
    let act = b.bf16(1, 4, &[1.0; 4]);
    let codes = b.u8(2, 2, &[1, 2, 3, 4]);
    let y = b.zeros(Dtype::Bf16, 1, 4);
    let refused = b.run(|ctx| {
        backend_xla::lower::lower(ctx, |l| {
            let (a, w) = (l.read(act)?, l.read(codes)?);
            let v = batched_matmul(l.f(), a, w, 2, 2, 1, false, y.landing())?;
            l.land(y, v)
        })
    });
    match refused {
        // (no device)
        Ok(false) => {}
        Ok(true) => panic!("codes were multiplied as weights"),
        Err(why) => assert!(why.contains("linear.batched_matmul"), "{why}"),
    }
}
