//! Dense attention over segments leaves a row of no segment as it was
//! (another lane's, whose memory the output may be) and lands zero for a
//! row whose segment has no keys: the ragged form tiled (bf16 at 64), the
//! scalar one (bf16 at 32, f32 at 64), under a relative bias of T5's buckets
//! and under one its rows gate, and the bidirectional one, tiled and (at 40)
//! scalar.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::attn::dense;
use backend_gpu::kernels_slang::elemwise::posenc;
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, noise};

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
    for (form, dtype, d) in [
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
    ] {
        let what = format!("{form} {dtype:?} at {d}");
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
                dense::ragged(c, q, k, v, qi, ki, d as u32, 1, scale, mask, o)
            } else {
                dense::bidirectional(c, q, k, v, t(qi, 3, 1, Dtype::I32), 0, d as u32, scale, o)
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
        dense::bidirectional(c, t(x), t(x), t(x), ends, 0, HD as u32, 1.0, t(o))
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
