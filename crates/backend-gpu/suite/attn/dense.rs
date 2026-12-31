//! Dense attention over segments leaves a row of no segment as it was
//! (another lane's, whose memory the output may be) and lands zero for a
//! row whose segment has no keys: the ragged form tiled (bf16 at 64), the
//! scalar one (bf16 at 32, f32 at 64), under a relative bias of T5's buckets
//! and under one its rows gate, and the bidirectional one, tiled and (at 40)
//! scalar.

use backend_gpu::kernels_slang::attn::dense;
use backend_gpu::kernels_slang::elemwise::posenc;
use backend_gpu::kernels_slang::ssm::RowSpan;
use backend_gpu::kernels_slang::{Tensor, Tier};
use poem_ir::Dtype;

use crate::gpu::{Gpu, apart, close, held_to_one_rounding, noise};

const QH: usize = 2;
const ROWS: usize = 7;
const KEYS: usize = 4;
/// Rows 0, 5 and 6 are of no segment; rows 3 and 4 are of one with no keys
/// in the ragged form.
const Q_INDPTR: [i32; 3] = [1, 3, 5];
const KV_INDPTR: [i32; 3] = [0, 3, 3];

/// T5's buckets, 16 a direction out to 128: 8 exact, then a log's, whose
/// powers of two land on whole buckets.
const MAX_LEN: usize = 200;
const BUCKETS: usize = 32;

/// The tiers a head `d` wide runs at on this device.
fn tiers(gpu: &Gpu, d: usize) -> &'static [Tier] {
    if matches!(d, 64 | 128) && gpu.coopmat_bf16() {
        &[Tier::Baseline, Tier::Bf16Matrix]
    } else if matches!(d, 64 | 128) && !crate::backend::SPIRV && gpu.subgroup() >= 32 {
        &[Tier::Baseline, Tier::Subgroup]
    } else {
        &[Tier::Baseline]
    }
}

/// The bucket of a key `d` rows past its query.
fn bucket(d: i32) -> usize {
    let n = d.unsigned_abs();
    let log = ((n as f32 / 8.0).ln() / 16f32.ln() * 8.0) as usize;
    let at = if n < 8 { n as usize } else { (8 + log).min(15) };
    at + usize::from(d > 0) * 16
}

/// Row `r`'s answer over keys `keys` (one kv head), each score `bias`ed by
/// its head and key.
fn attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d: usize,
    r: usize,
    keys: std::ops::Range<usize>,
    bias: impl Fn(usize, usize) -> f64,
) -> Vec<f64> {
    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0.0; QH * d];
    for h in 0..QH {
        let qr = &q[(r * QH + h) * d..][..d];
        let s: Vec<f64> = keys
            .clone()
            .map(|j| {
                qr.iter()
                    .zip(&k[j * d..][..d])
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum::<f64>()
                    * scale
                    + bias(h, j)
            })
            .collect();
        let top = s.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = s.iter().map(|x| (x - top).exp()).collect();
        let sum: f64 = e.iter().sum();
        for (w, j) in e.iter().zip(keys.clone()) {
            for c in 0..d {
                out[h * d + c] += w / sum * f64::from(v[j * d + c]);
            }
        }
    }
    out
}

#[test]
fn a_row_of_no_segment_is_left_as_it_was() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    for (form, dtype, d, tier) in [
        ("ragged", Dtype::Bf16, 64usize),
        ("ragged", Dtype::Bf16, 32),
        ("ragged", Dtype::F32, 64),
        ("biased", Dtype::Bf16, 64),
        ("gated", Dtype::Bf16, 64),
        ("gated", Dtype::F32, 32),
        ("ragged", Dtype::Bf16, 72),
        ("dense", Dtype::Bf16, 64),
        ("dense", Dtype::Bf16, 72),
        ("dense", Dtype::Bf16, 80),
        ("dense", Dtype::Bf16, 96),
        ("dense", Dtype::Bf16, 40),
        ("ragged", Dtype::Bf16, 128),
        ("dense", Dtype::Bf16, 128),
    ]
    .into_iter()
    .flat_map(|(form, dtype, d)| tiers(&gpu, d).iter().map(move |t| (form, dtype, d, *t)))
    .collect::<Vec<_>>()
    {
        let what = format!("{form} {dtype:?} at {d}, {}", tier.name());
        let ragged = form != "dense";
        let gated = form == "gated";
        let key_rows = if ragged { KEYS } else { ROWS };
        let mut up = |seed: u64, n: usize| -> (u32, Vec<f32>) {
            let values = noise(seed, n);
            match dtype {
                Dtype::F32 => (gpu.up_f32(&values), values),
                _ => gpu.up(&values),
            }
        };
        let (qb, q) = up(1, ROWS * QH * d);
        let (kb, k) = up(2, key_rows * d);
        let (vb, v) = up(3, key_rows * d);
        let (ob, before) = up(4, ROWS * QH * d);
        let t = |buf: u32, rows: usize, width: usize, dtype: Dtype| {
            Tensor::new(buf, rows as u32, width as u32, dtype)
        };
        let (embedding, gate) = (noise(5, BUCKETS * QH), noise(6, ROWS * QH));
        let (eb, gb) = (gpu.up_f32(&embedding), gpu.up_f32(&gate));
        let span = 2 * MAX_LEN - 1;
        let tb = gpu.up_f32(&vec![0.0; QH * span]);
        let qi = gpu.up_i32(&Q_INDPTR);
        let ki = gpu.up_i32(&KV_INDPTR);
        let scale = 1.0 / (d as f32).sqrt();
        gpu.run(|c| {
            let (q, k, v, o) = (
                t(qb, ROWS, QH * d, dtype),
                t(kb, key_rows, d, dtype),
                t(vb, key_rows, d, dtype),
                t(ob, ROWS, QH * d, dtype),
            );
            if ragged {
                let (qi, ki) = (t(qi, 3, 1, Dtype::I32), t(ki, 3, 1, Dtype::I32));
                let mask = if form == "ragged" {
                    dense::RaggedMask::Segments
                } else {
                    let table = t(tb, QH, span, Dtype::F32);
                    posenc::relative_bucket_bias(
                        c,
                        t(eb, BUCKETS, QH, Dtype::F32),
                        MAX_LEN as u32,
                        BUCKETS as u32,
                        128.0,
                        true,
                        table,
                    )?;
                    dense::RaggedMask::Biased(dense::Bias {
                        table,
                        max_len: MAX_LEN as u32,
                        gate: gated.then(|| t(gb, ROWS, QH, Dtype::F32)),
                    })
                };
                dense::ragged(c, tier, q, k, v, qi, ki, d as u32, 1, scale, mask, o)
            } else {
                dense::bidirectional(
                    c,
                    tier,
                    q,
                    k,
                    v,
                    t(qi, 3, 1, Dtype::I32),
                    RowSpan { row0: 0, rows: 3 },
                    0,
                    d as u32,
                    scale,
                    o,
                    RowSpan::whole(q),
                )
            }
        });
        let n = ROWS * QH * d;
        let got = match dtype {
            Dtype::F32 => gpu.down_f32(ob, n),
            _ => gpu.down(ob, n),
        };
        if gated {
            for (at, x) in gpu.down_f32(tb, QH * span).into_iter().enumerate() {
                let d = (at % span) as i32 - (MAX_LEN as i32 - 1);
                assert_eq!(x, embedding[bucket(d) * QH + at / span], "distance {d}");
            }
        }
        let width = QH * d;
        for r in 0..ROWS {
            let row = &got[r * width..][..width];
            match r {
                0 | 5 | 6 => assert_eq!(
                    row,
                    &before[r * width..][..width],
                    "{what}: row {r} of no segment"
                ),
                3 | 4 if ragged => {
                    assert!(row.iter().all(|x| *x == 0.0), "{what}: row {r} of no keys")
                }
                _ => {
                    let keys = if ragged {
                        0..3
                    } else if r < 3 {
                        1..3
                    } else {
                        3..5
                    };
                    close(
                        row,
                        &attend(&q, &k, &v, d, r, keys, |h, j| {
                            if !matches!(form, "biased" | "gated") {
                                return 0.0;
                            }
                            // (the rows' segment is keyed from 0 and queried from 1)
                            let row = bucket(j as i32 - (r as i32 - 1));
                            let by = if gated { gate[r * QH + h] } else { 1.0 };
                            f64::from(embedding[row * QH + h]) * f64::from(by)
                        }),
                        &format!("{what}: row {r}"),
                    );
                }
            }
        }
    }
}

/// More rows than one axis launches groups: each still attends its own
/// segment, the last ones' beside the first ones' of the same planes.
#[test]
fn rows_past_one_axis_of_workgroups_attend_their_segments() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const HD: usize = 32;
    const SEGMENT: usize = 7;
    let rows = 10_001 * SEGMENT;
    // Every segment holds one plane, so every segment's answer is one.
    let plane = noise(9, SEGMENT * HD);
    let (x, _) = gpu.up(&plane.repeat(rows / SEGMENT));
    let bounds: Vec<i32> = (0..=rows).step_by(SEGMENT).map(|row| row as i32).collect();
    let ends = gpu.up_i32(&bounds);
    let o = gpu.zeros(rows * HD);
    let t = |b: u32| Tensor::new(b, rows as u32, HD as u32, Dtype::Bf16);
    gpu.run(|c| {
        let ends = Tensor::new(ends, bounds.len() as u32, 1, Dtype::I32);
        dense::bidirectional(
            c,
            Tier::Baseline,
            t(x),
            t(x),
            t(x),
            ends,
            RowSpan::whole(ends),
            0,
            HD as u32,
            1.0,
            t(o),
            RowSpan::whole(t(x)),
        )
    });
    let got = gpu.down(o, rows * HD);
    let first = &got[..SEGMENT * HD];
    assert!(
        first.iter().any(|v| *v != 0.0),
        "the first segment is written"
    );
    for (at, segment) in got.chunks(SEGMENT * HD).enumerate() {
        assert_eq!(segment, first, "segment {at}");
    }
}

/// Rows bound whole and answered from a row past their first, a head at each
/// form and tier: each attends its own image and no row of another window is
/// written, by the fire's boundaries and by a window's own.
#[test]
fn a_window_s_rows_attend_their_own_images() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const ENDS: [i32; 4] = [0, 5, 40, 47];
    let rows = 47;
    for hd in [32, 64, 128] {
        let wide = QH * hd;
        let [(qb, q), (kb, k), (vb, v)] =
            [(1, wide), (2, hd), (3, hd)].map(|(seed, wide)| gpu.up(&noise(seed, rows * wide)));
        // (an op's: another window's boundaries, then this one's)
        let fires = (gpu.up_i32(&ENDS), 4, 1, 5);
        let own = (gpu.up_i32(&[0, 5, 0, 35]), 4, 2, 0);
        for &tier in tiers(&gpu, hd) {
            for (ends, held, first, seg_base) in [fires, own] {
                let (o, before) = gpu.up(&noise(4, rows * wide));
                let t = |b: u32, wide: usize| Tensor::new(b, rows as u32, wide as u32, Dtype::Bf16);
                let window = RowSpan { row0: 5, rows: 35 };
                gpu.run(|c| {
                    let ends = Tensor::new(ends, held, 1, Dtype::I32);
                    let bounds = RowSpan {
                        row0: first,
                        rows: 2,
                    };
                    let (q, o) = (t(qb, wide), t(o, wide));
                    let (k, v) = (t(kb, hd), t(vb, hd));
                    let (hd, scale) = (hd as u32, 1.0 / (hd as f32).sqrt());
                    dense::bidirectional(
                        c, tier, q, k, v, ends, bounds, seg_base, hd, scale, o, window,
                    )
                });
                for (r, row) in gpu.down(o, rows * wide).chunks(wide).enumerate() {
                    let what = format!("{hd}, {}, bounds from {first}: row {r}", tier.name());
                    if (5..40).contains(&r) {
                        let exact = attend(&q, &k, &v, hd, r, 5..40, |_, _| 0.0);
                        close(row, &exact, &what);
                    } else {
                        assert_eq!(row, &before[r * wide..][..wide], "{what}");
                    }
                }
            }
        }
    }
}

/// Heads 64 and 128 wide at each tier: two lanes of odd rows over odd keys and
/// rows of neither, under a stated mask and none. The first rows' top score
/// climbs by hundreds at the last lane keys, the next rows score every key
/// alike, and the rest score noise.
#[test]
fn a_head_answers_the_reference_at_every_tier() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    for hd in [64, 128] {
        heads_answer(&mut gpu, hd);
    }
}

fn heads_answer(gpu: &mut Gpu, hd: usize) {
    const Q: [i32; 3] = [0, 47, 81];
    const KV: [i32; 3] = [0, 150, 243];
    let (rows, keys) = (83, 243);
    let mut q = noise(1, rows * QH * hd);
    let mut k = noise(2, keys * hd);
    for (r, row) in q.chunks_mut(QH * hd).enumerate() {
        match r % 47 {
            0..10 => row.fill(2.0),
            10..20 => row.fill(0.0),
            _ => {}
        }
    }
    for (j, key) in k.chunks_mut(hd).enumerate() {
        let climb = match j {
            70..140 => 3.0,
            140..150 | 230.. => 15.0,
            _ => 0.0,
        };
        key.iter_mut().for_each(|x| *x = *x * 0.125 + climb);
    }
    let ((qb, q), (kb, k)) = (gpu.up(&q), gpu.up(&k));
    let (vb, v) = gpu.up(&noise(3, keys * hd));
    let (before, scale) = (noise(4, rows * QH * hd), 1.0 / (hd as f32).sqrt());
    // Every third key of a row is masked, from a key of its own.
    let kept = |r: usize, j: usize| !(r + j).is_multiple_of(3);
    let (mut bits, mut starts) = (Vec::new(), Vec::new());
    for s in 0..2 {
        starts.push(bits.len() as i32 / 8);
        for r in 0..Q[s + 1] - Q[s] {
            for j in 0..KV[s + 1] - KV[s] {
                bits.push(kept(r as usize, j as usize));
            }
        }
        bits.resize(bits.len().next_multiple_of(32), false);
    }
    starts.push(bits.len() as i32 / 8);
    let words: Vec<u32> = (bits.chunks(32))
        .map(|w| (w.iter().enumerate()).fold(0, |a, (i, b)| a | u32::from(*b) << i))
        .collect();
    let (bits, starts) = (gpu.up_u32(&words), gpu.up_i32(&starts));
    let (qi, ki) = (gpu.up_i32(&Q), gpu.up_i32(&KV));
    for &tier in tiers(gpu, hd) {
        for masked in [false, true] {
            let (o, before) = gpu.up(&before);
            let t = |b: u32, rows: usize, width: usize| {
                Tensor::new(b, rows as u32, width as u32, Dtype::Bf16)
            };
            let ends = |b: u32| Tensor::new(b, 3, 1, Dtype::I32);
            let mask = if masked {
                dense::RaggedMask::Custom(dense::CustomMask {
                    bits: Tensor::new(bits, 1, 4 * words.len() as u32, Dtype::U8),
                    indptr: ends(starts),
                })
            } else {
                dense::RaggedMask::Segments
            };
            gpu.run(|c| {
                let (q, o) = (t(qb, rows, QH * hd), t(o, rows, QH * hd));
                let (k, v) = (t(kb, keys, hd), t(vb, keys, hd));
                dense::ragged(
                    c,
                    tier,
                    q,
                    k,
                    v,
                    ends(qi),
                    ends(ki),
                    hd as u32,
                    1,
                    scale,
                    mask,
                    o,
                )
            });
            let got = gpu.down(o, rows * QH * hd);
            for (r, row) in got.chunks(QH * hd).enumerate() {
                let what = format!("{hd}, {}, masked {masked}: row {r}", tier.name());
                let Some(s) = (0..2).find(|&s| (Q[s]..Q[s + 1]).contains(&(r as i32))) else {
                    assert_eq!(row, &before[r * QH * hd..][..QH * hd], "{what}");
                    continue;
                };
                let (row0, key0) = (Q[s] as usize, KV[s] as usize);
                let lost = |_: usize, j: usize| {
                    if masked && !kept(r - row0, j - key0) {
                        f64::NEG_INFINITY
                    } else {
                        0.0
                    }
                };
                close(
                    row,
                    &attend(&q, &k, &v, hd, r, key0..KV[s + 1] as usize, lost),
                    &what,
                );
            }
        }
    }
}

/// Heads 64 and 128 wide over 4,096 keys, each tier held to what a single
/// rounding of the exact answer to bf16 loses, where a sum can lose more:
/// weights all alike; scores that climb by 240, so a row's base moves; a
/// first round 60 below thousands of small weights; values that cancel to a
/// hundredth. On an L40S both tiers stood within a thousandth of that
/// rounding's rms, and fell short of the exact answer by a hundredth of it at
/// most, as a cooperative matrix's own sum is cut and not rounded.
#[test]
fn a_long_sum_loses_no_more_than_one_rounding() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let mut answers = Vec::new();
    for hd in [64, 128] {
        for case in ["flat", "climb", "late", "cancel"] {
            long_sum(&mut gpu, hd, case, &mut answers);
        }
    }
    // Every figure is said before the first is held to its bound.
    for (what, got, want, hd) in &answers {
        let own = apart(got.iter().map(|&v| f64::from(v)), want, *hd);
        eprintln!("{what}: {own}");
    }
    for (what, got, want, hd) in &answers {
        held_to_one_rounding(what, got, want, *hd, [1.02, 0.05]);
    }
}

/// What a tier answered, the exact answer, and the head's width.
type Answer = (String, Vec<f32>, Vec<f64>, usize);

fn long_sum(gpu: &mut Gpu, hd: usize, case: &str, answers: &mut Vec<Answer>) {
    const ROWS: usize = 32;
    const KEYS: usize = 4096;
    // (scores a key's share along `q`'s own direction adds to noise of one)
    let (along, beside) = match case {
        "climb" => (16.0, 1.0),
        "late" => (16.0, 0.05),
        "flat" => (0.0, 0.0),
        _ => (0.0, 1.0),
    };
    let root = (hd as f32).sqrt();
    let mut q = noise(1, ROWS * QH * hd);
    let (mut k, mut v) = (noise(2, KEYS * hd), noise(3, KEYS * hd));
    q.iter_mut().for_each(|x| *x = *x * beside + along / root);
    for (j, key) in k.chunks_mut(hd).enumerate() {
        let score = match case {
            "climb" => 240.0 * j as f32 / KEYS as f32,
            "late" if j >= 64 => 60.0,
            _ => 0.0,
        };
        for x in key {
            *x = *x * if case == "late" { 0.05 } else { 1.0 } + score / 16.0;
        }
    }
    if case == "cancel" {
        // Keys alike in pairs, their values opposite but for a hundredth.
        let rest = noise(4, KEYS * hd);
        for at in (0..KEYS * hd).filter(|at| at / hd % 2 == 1) {
            k[at] = k[at - hd];
            v[at] = rest[at] / 100.0 - v[at - hd];
        }
    }
    let ((qb, q), (kb, k), (vb, v)) = (gpu.up(&q), gpu.up(&k), gpu.up(&v));
    // Rows of both halves of a group's 32: an exact row is a second's work.
    let held = || (0..ROWS).step_by(5);
    let want: Vec<f64> = std::thread::scope(|on| {
        let (q, k, v) = (&q, &k, &v);
        let rows: Vec<_> = held()
            .map(|r| on.spawn(move || attend(q, k, v, hd, r, 0..KEYS, |_, _| 0.0)))
            .collect();
        rows.into_iter()
            .flat_map(|row| row.join().expect("an exact row"))
            .collect()
    });
    let (qi, ki) = (gpu.up_i32(&[0, ROWS as i32]), gpu.up_i32(&[0, KEYS as i32]));
    for &tier in tiers(gpu, hd) {
        let o = gpu.zeros(ROWS * QH * hd);
        let t = |b: u32, rows: usize, width: usize| {
            Tensor::new(b, rows as u32, width as u32, Dtype::Bf16)
        };
        let ends = |b: u32| Tensor::new(b, 2, 1, Dtype::I32);
        gpu.run(|c| {
            let (q, o) = (t(qb, ROWS, QH * hd), t(o, ROWS, QH * hd));
            let (k, v) = (t(kb, KEYS, hd), t(vb, KEYS, hd));
            let mask = dense::RaggedMask::Segments;
            dense::ragged(
                c,
                tier,
                q,
                k,
                v,
                ends(qi),
                ends(ki),
                hd as u32,
                1,
                1.0 / root,
                mask,
                o,
            )
        });
        let got = gpu.down(o, ROWS * QH * hd);
        let what = format!("{case}, {hd} wide, {}", tier.name());
        let got = held()
            .flat_map(|r| got[r * QH * hd..][..QH * hd].to_vec())
            .collect();
        answers.push((what, got, want.clone(), hd));
    }
}

/// The rows a picture's and a clip's attention run, at each tier: a lane of
/// 4,111 and a pair of 7,800, whose last rounds of keys are part-filled. Each
/// asked row answers the reference; the rows about them, another lane's, stay as
/// they were; and the pair's second lane comes out as it does alone, bit for bit
/// but at the matrix tier.
#[test]
fn a_picture_s_and_a_clip_s_rows_answer_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const HD: usize = 128;
    const WIDE: usize = QH * HD;
    for (rows, ends) in [
        (4_150, vec![17, 4_128]),
        (15_640, vec![9, 7_809, 15_609]),
        (15_640, vec![7_809, 15_609]),
    ] {
        let [(qb, q), (kb, k), (vb, v)] =
            [(1, WIDE), (2, HD), (3, HD)].map(|(seed, wide)| gpu.up(&noise(seed, rows * wide)));
        let bounds = gpu.up_i32(&ends);
        for &tier in tiers(&gpu, HD) {
            let (o, before) = gpu.up(&noise(4, rows * WIDE));
            let t = |b: u32, wide: usize| Tensor::new(b, rows as u32, wide as u32, Dtype::Bf16);
            gpu.run(|c| {
                let bounds = Tensor::new(bounds, ends.len() as u32, 1, Dtype::I32);
                dense::ragged(
                    c,
                    tier,
                    t(qb, WIDE),
                    t(kb, HD),
                    t(vb, HD),
                    bounds,
                    bounds,
                    HD as u32,
                    1,
                    1.0 / (HD as f32).sqrt(),
                    dense::RaggedMask::Segments,
                    t(o, WIDE),
                )
            });
            let got = gpu.down(o, rows * WIDE);
            let what = format!("{rows} rows by {ends:?}, {}", tier.name());
            let (first, last) = (ends[0] as usize, ends[ends.len() - 1] as usize);
            for r in (0..first).chain(last..rows) {
                let at = r * WIDE..(r + 1) * WIDE;
                assert_eq!(got[at.clone()], before[at], "{what}: row {r} of no lane");
            }
            for lane in ends.windows(2) {
                let (lo, hi) = (lane[0] as usize, lane[1] as usize);
                for r in [lo, lo + 1, lo + 15, lo + 40, (lo + hi) / 2, hi - 33, hi - 1] {
                    let exact = attend(&q, &k, &v, HD, r, lo..hi, |_, _| 0.0);
                    close(
                        &got[r * WIDE..][..WIDE],
                        &exact,
                        &format!("{what}: row {r}"),
                    );
                }
            }
            if ends.len() == 2 && rows == 15_640 {
                let pair = gpu.up_i32(&[9, 7_809, 15_609]);
                let (beside, _) = gpu.up(&noise(4, rows * WIDE));
                gpu.run(|c| {
                    let bounds = Tensor::new(pair, 3, 1, Dtype::I32);
                    let segments = dense::RaggedMask::Segments;
                    let (q, k, v, o) = (t(qb, WIDE), t(kb, HD), t(vb, HD), t(beside, WIDE));
                    let scale = 1.0 / (HD as f32).sqrt();
                    dense::ragged(
                        c, tier, q, k, v, bounds, bounds, HD as u32, 1, scale, segments, o,
                    )
                });
                let beside = gpu.down(beside, rows * WIDE);
                if tier == Tier::Bf16Matrix {
                    // It starts a tile's rounds at the tile's first key, so its
                    // sums are rounded otherwise beside another lane's rows.
                    for r in first..first + 32 {
                        let exact = attend(&q, &k, &v, HD, r, first..last, |_, _| 0.0);
                        let what = format!("{what}: row {r} beside another lane");
                        close(&beside[r * WIDE..][..WIDE], &exact, &what);
                    }
                } else {
                    assert_eq!(
                        got[first * WIDE..last * WIDE],
                        beside[first * WIDE..last * WIDE],
                        "{what}: alone and beside another lane"
                    );
                }
            }
        }
    }
}
