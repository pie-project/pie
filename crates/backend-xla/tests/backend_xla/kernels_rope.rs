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

/// A stated table (a checkpoint's rope scaling) turns pair `i` at
/// `pos · inv_freq[i]`, cos and sin scaled by `mscale`, the pairs past the
/// table passing through: halves `span` apart, interleaved, and an
/// interleaved M-RoPE reading `(t, h, w)` by pair, q alone or q with k.
#[test]
fn a_stated_table_turns_its_own_pairs_at_its_own_frequencies() {
    let (rows, hd) = (3usize, 64usize);
    // 12 of the 32 pairs (a partial turn's), at frequencies no theta ladder makes.
    let table: Vec<f32> = (0..12).map(|i| 0.9f32 / (1.0 + 1.7 * i as f32)).collect();
    let mscale = 1.3f32;
    let qs = data(rows * 2 * hd, 11);
    let ks = data(rows * hd, 12);
    let pos = positions(rows);
    let pos3: Vec<i32> = (0..rows)
        .flat_map(|r| [pos[r], 5 + 17 * r as i32, 90 - 23 * r as i32])
        .collect();
    let forms = [
        // (span, interleaved, sections, with k)
        (20u32, false, None, true),
        (20, false, None, false),
        (32, true, None, true),
        (32, false, Some([4u32, 3, 3]), true),
    ];
    let mut b = Bench::new();
    let planes: Vec<_> = forms
        .iter()
        .map(|_| {
            (
                b.bf16(rows as u32, (2 * hd) as u32, &qs),
                b.bf16(rows as u32, hd as u32, &ks),
            )
        })
        .collect();
    let p1 = b.i32(rows as u32, 1, &pos);
    let p3 = b.i32(rows as u32, 3, &pos3);
    if !b
        .run(|ctx| {
            for (&(span, interleaved, sections, with_k), &(q, k)) in forms.iter().zip(&planes) {
                backend_xla::lower::lower(ctx, |l| {
                    let mut xs = vec![l.read(q)?];
                    if with_k {
                        xs.push(l.read(k)?);
                    }
                    let p = l.read(if sections.is_some() { p3 } else { p1 })?;
                    let pairs = rope::Pairs {
                        head_dim: hd as u32,
                        span,
                        interleaved,
                        sections,
                    };
                    let vs = rope::stated(l.f(), &xs, p, pairs, &table, mscale)?;
                    for (o, v) in [q, k].into_iter().zip(vs) {
                        if let Some(v) = v {
                            l.land(o, v)?;
                        }
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    for (&(span, interleaved, sections, with_k), &(q, k)) in forms.iter().zip(&planes) {
        let axes = if sections.is_some() { 3 } else { 1 };
        let [_, s1, s2] = sections.unwrap_or([0; 3]).map(|s| s as usize);
        let pairs: Vec<Pair> = table
            .iter()
            .enumerate()
            .map(|(i, &f)| {
                let axis = match i % 3 {
                    1 if axes == 3 && i < 3 * s1 => 1,
                    2 if axes == 3 && i < 3 * s2 => 2,
                    _ => 0,
                };
                let (lo, hi) = if interleaved {
                    (2 * i, 2 * i + 1)
                } else {
                    (i, i + span as usize)
                };
                (lo, hi, axis, f)
            })
            .collect();
        let pf: Vec<f32> = if axes == 3 { &pos3 } else { &pos }
            .iter()
            .map(|&v| v as f32)
            .collect();
        let form = format!("span {span} interleaved {interleaved} sections {sections:?}");
        let got = b.read_f32(q);
        assert_ne!(got, qs, "{form}: q unturned");
        assert_close(
            &got,
            &turn_ref(&qs, 2 * hd, hd, &pairs, &pf, axes, mscale),
            1e-2,
            1e-2,
        );
        let want_k = if with_k {
            turn_ref(&ks, hd, hd, &pairs, &pf, axes, mscale)
        } else {
            ks.clone()
        };
        assert_close(&b.read_f32(k), &want_k, 1e-2, 1e-2);
    }
}

/// Three axes of unequal widths over a head's prefix, its tail left alone:
/// adjacent pairs turned at one angle (interleaved), and each column at the
/// angle of its place in half its axis (tiled), a pair's two apart.
#[test]
fn axial_pairs_turn_at_one_angle_or_each_at_its_own() {
    use backend_xla::lower::stablehlo::elemwise::act::{RopeForm, rope_axes};
    let (rows, heads, hd, rotary) = (5usize, 3usize, 64usize, 60u32);
    let (dims, thetas) = ([20u32, 24, 16, 0], [10000f32, 5000.0, 100.0, 0.0]);
    let width = heads * hd;
    let xs = data(rows * width, 9);
    let pos: Vec<f32> = (0..rows * 3).map(|i| (i * 7 % 23) as f32).collect();
    let mut b = Bench::new();
    let p = b.f32(rows as u32, 3, &pos);
    let planes = [RopeForm::Interleaved, RopeForm::InterleavedTiled]
        .map(|form| (form, b.bf16(rows as u32, width as u32, &xs)));
    if !b
        .run(|ctx| {
            for (form, x) in planes {
                backend_xla::lower::lower(ctx, |l| {
                    let (x_v, p_v) = (l.read(x)?, l.read(p)?);
                    let (rot, hd, o) = (rotary, hd as u32, x.landing());
                    let v = rope_axes(l.f(), x_v, p_v, dims, thetas, form, rot, hd, o)?;
                    l.land(x, v)
                })?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    for (form, x) in planes {
        let mut want = xs.clone();
        for (row, chunk) in want.chunks_mut(width).enumerate() {
            for head in chunk.chunks_mut(hd) {
                let mut first = 0;
                for axis in 0..3 {
                    let block = dims[axis] as usize;
                    let angle = |k: usize| {
                        let step = match form {
                            RopeForm::Interleaved => k / 2,
                            _ => k % (block / 2),
                        };
                        pos[row * 3 + axis] * inv_freq(thetas[axis], step, dims[axis])
                    };
                    for k in (0..block).step_by(2) {
                        let (lo, hi) = (first + k, first + k + 1);
                        let (a, z) = (head[lo], head[hi]);
                        head[lo] = a * angle(k).cos() - z * angle(k).sin();
                        head[hi] = z * angle(k + 1).cos() + a * angle(k + 1).sin();
                    }
                    first += block;
                }
            }
        }
        assert_close(&b.read_f32(x), &want, 1e-2, 1e-2);
    }
}

/// A grid's blocks: three sections over the first 78 of a head's 80 columns,
/// each a ladder of its own, a pair half the turned columns apart.
#[test]
fn a_blocked_turn_gives_each_section_its_own_ladder() {
    use backend_xla::lower::stablehlo::elemwise::rope_mrope;
    let (rows, heads, hd, rotary) = (5usize, 2usize, 80usize, 78u32);
    let sections = [13u32; 3];
    let width = heads * hd;
    let pos = positions(rows * 3);
    let xs = [11, 12].map(|seed| data(rows * width, seed));
    let mut b = Bench::new();
    let p = b.i32(rows as u32, 3, &pos);
    let planes = [&xs[0], &xs[1]].map(|x| b.bf16(rows as u32, width as u32, x));
    let [q, k] = planes;
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let (q_v, k_v, p_v) = (l.read(q)?, l.read(k)?, l.read(p)?);
                let v =
                    rope_mrope::blocked(l.f(), q_v, k_v, p_v, sections, rotary, hd as u32, 1e4)?;
                for (plane, v) in planes.into_iter().zip(v) {
                    l.land(plane, v.expect("a turned plane"))?;
                }
                Ok(())
            })
        })
        .unwrap()
    {
        return;
    }
    let pairs: Vec<Pair> = (0..39)
        .map(|i| (i, i + 39, i / 13, inv_freq(1e4, i % 13, 26)))
        .collect();
    let at: Vec<f32> = pos.iter().map(|&p| p as f32).collect();
    for (plane, x) in planes.into_iter().zip(&xs) {
        let want = turn_ref(x, width, hd, &pairs, &at, 3, 1.0);
        assert_close(&b.read_f32(plane), &want, 1e-2, 1e-2);
    }
}
