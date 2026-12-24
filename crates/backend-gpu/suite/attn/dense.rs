//! Dense attention over segments leaves a row of no segment as it was
//! (another lane's, whose memory the output may be) and lands zero for a
//! row whose segment has no keys: the ragged form tiled (bf16 at 64), the
//! scalar one (bf16 at 32, f32 at 64), and the bidirectional one.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::attn::dense;
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, noise};

const QH: usize = 2;
const ROWS: usize = 7;
const KEYS: usize = 4;
/// Rows 0, 5 and 6 are of no segment; rows 3 and 4 are of one with no keys
/// in the ragged form.
const Q_INDPTR: [i32; 3] = [1, 3, 5];
const KV_INDPTR: [i32; 3] = [0, 3, 3];

/// Row `r`'s answer over keys `keys` (one kv head).
fn attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d: usize,
    r: usize,
    keys: std::ops::Range<usize>,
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
        ("dense", Dtype::Bf16, 64),
    ] {
        let what = format!("{form} {dtype:?} at {d}");
        let ragged = form == "ragged";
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
                dense::ragged(c, q, k, v, qi, ki, d as u32, 1, scale, None, o)
            } else {
                dense::bidirectional(c, q, k, v, t(qi, 3, 1, Dtype::I32), 0, d as u32, scale, o)
            }
        });
        let n = ROWS * QH * d;
        let got = match dtype {
            Dtype::F32 => gpu.down_f32(ob, n),
            _ => gpu.down(ob, n),
        };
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
                        &attend(&q, &k, &v, d, r, keys),
                        &format!("{what}: row {r}"),
                    );
                }
            }
        }
    }
}
