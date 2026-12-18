//! The rotary family against host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::lower::stablehlo::elemwise::rope;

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

/// One rotated pair of a `unit`-wide run: `(lo, hi, axis, freq)`.
type Pair = (usize, usize, usize, f32);

/// Rotates every `unit`-wide run of each row by `pairs`, angles `pos[row][axis]·freq`,
/// cos/sin scaled by `m`; rounds to bf16.
fn turn_ref(
    x: &[f32],
    width: usize,
    unit: usize,
    pairs: &[Pair],
    pos: &[f32],
    axes: usize,
    m: f32,
) -> Vec<f32> {
    let mut out = x.to_vec();
    for (row, chunk) in out.chunks_mut(width).enumerate() {
        for run in chunk.chunks_mut(unit) {
            let src = run.to_vec();
            for &(lo, hi, axis, f) in pairs {
                let ang = pos[row * axes + axis] * f;
                let (s, c) = ang.sin_cos();
                let (a, b) = (src[lo], src[hi]);
                run[lo] = a * (c * m) - b * (s * m);
                run[hi] = b * (c * m) + a * (s * m);
            }
        }
    }
    out.into_iter().map(round_bf16).collect()
}

fn inv_freq(theta: f32, i: usize, span: u32) -> f32 {
    theta.powf(-2.0 * i as f32 / span as f32)
}

fn neox_pairs(
    hd: usize,
    rot: usize,
    theta: f32,
    span: u32,
    interleaved: bool,
    offset: usize,
) -> Vec<Pair> {
    (0..rot / 2)
        .map(|i| {
            let (lo, hi) = if interleaved {
                (2 * i, 2 * i + 1)
            } else {
                (i, i + rot / 2)
            };
            let _ = hd;
            (offset + lo, offset + hi, 0, inv_freq(theta, i, span))
        })
        .collect()
}

fn positions(rows: usize) -> Vec<i32> {
    (0..rows).map(|r| 700 + 331 * r as i32).collect()
}

#[test]
fn full_rope_turns_halves_and_interleaved_pairs() {
    let (rows, hd, theta) = (3usize, 96usize, 10000f32);
    let qs = data(rows * 2 * hd, 3);
    let ks = data(rows * hd, 4);
    let pos = positions(rows);
    let mut b = Bench::new();
    let q = b.bf16(rows as u32, (2 * hd) as u32, &qs);
    let k = b.bf16(rows as u32, hd as u32, &ks);
    let qi = b.bf16(rows as u32, (2 * hd) as u32, &qs);
    let ki = b.bf16(rows as u32, hd as u32, &ks);
    let p = b.i32(rows as u32, 1, &pos);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let q_v = l.read(q)?;
                let k_v = l.read(k)?;
                let positions_v = l.read(p)?;
                let o_q = q;
                let o_k = k;
                let vs = rope::full(l.f(), q_v, k_v, positions_v, hd as u32, theta, false)?;
                if let Some(v) = vs[0] {
                    l.land(o_q, v)?;
                }
                if let Some(v) = vs[1] {
                    l.land(o_k, v)?;
                }
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let q_v = l.read(qi)?;
                let k_v = l.read(ki)?;
                let positions_v = l.read(p)?;
                let o_q = qi;
                let o_k = ki;
                let vs = rope::full(l.f(), q_v, k_v, positions_v, hd as u32, theta, true)?;
                if let Some(v) = vs[0] {
                    l.land(o_q, v)?;
                }
                if let Some(v) = vs[1] {
                    l.land(o_k, v)?;
                }
                Ok(())
            })
        })
        .unwrap()
    {
        return;
    }
    let pf: Vec<f32> = pos.iter().map(|&v| v as f32).collect();
    let n = neox_pairs(hd, hd, theta, hd as u32, false, 0);
    let il = neox_pairs(hd, hd, theta, hd as u32, true, 0);
    assert_close(
        &b.read_f32(q),
        &turn_ref(&qs, 2 * hd, hd, &n, &pf, 1, 1.0),
        1e-2,
        1e-2,
    );
    assert_close(
        &b.read_f32(k),
        &turn_ref(&ks, hd, hd, &n, &pf, 1, 1.0),
        1e-2,
        1e-2,
    );
    assert_close(
        &b.read_f32(qi),
        &turn_ref(&qs, 2 * hd, hd, &il, &pf, 1, 1.0),
        1e-2,
        1e-2,
    );
    assert_close(
        &b.read_f32(ki),
        &turn_ref(&ks, hd, hd, &il, &pf, 1, 1.0),
        1e-2,
        1e-2,
    );
}
