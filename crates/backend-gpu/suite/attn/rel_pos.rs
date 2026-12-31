//! `attn.rel_pos` on the first device against an f64 host reference: two
//! clips of different sizes side by side, whole and cut to the second clip's
//! window of the fire's rows, over each whole clip and over chunks of it,
//! at rows as wide as an encoder's and as wide as the kernel takes.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::attn::rel_pos::{Weights, attention, table_rows};
use backend_gpu::kernels_slang::tensor::Placed;
use poem_ir::{Chunks, Dtype};

use crate::gpu::{Gpu, close, noise};

/// The rows attended: `c` channels in `heads` heads, `clips` rows a clip.
#[derive(Clone, Copy, Debug)]
struct Form {
    c: usize,
    heads: usize,
    clips: [usize; 2],
}

const FORMS: [Form; 3] = [
    // (more keys than a workgroup scores at once, and few)
    Form {
        c: 128,
        heads: 2,
        clips: [150, 9],
    },
    // (a speech encoder's rows)
    Form {
        c: 1280,
        heads: 8,
        clips: [19, 9],
    },
    // (the widest)
    Form {
        c: 2048,
        heads: 8,
        clips: [5, 3],
    },
];
const SCALE: f64 = 0.125;
const BASE: f64 = 10000.0;

struct Host {
    form: Form,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    rel_k: Vec<f32>,
    u: Vec<f32>,
    w: Vec<f32>,
}

impl Host {
    /// Each clip's rows of `o`, clip after clip.
    fn answer(&self, chunks: Option<Chunks>) -> Vec<f64> {
        let at = |x: &[f32], i: usize| f64::from(x[i]);
        let Form { c, heads, clips } = self.form;
        let d = c / heads;
        // `rel_k * P(r)` for each distance `r` of the longer clip.
        let far = clips[0] as i64 - 1;
        let table: Vec<Vec<f64>> = (-far..=far)
            .map(|r| {
                let wave: Vec<f64> = (0..c)
                    .map(|i| {
                        let angle = r as f64 / BASE.powf((i / 2 * 2) as f64 / c as f64);
                        if i % 2 == 0 { angle.sin() } else { angle.cos() }
                    })
                    .collect();
                (0..c)
                    .map(|o| (0..c).map(|i| at(&self.rel_k, o * c + i) * wave[i]).sum())
                    .collect()
            })
            .collect();
        let mut out = Vec::new();
        let mut first = 0;
        for n in clips {
            for i in 0..n {
                let (lo, hi) = Chunks::bounds(chunks, n as u32, i as u32);
                for h in 0..heads {
                    let cell = |row: usize, e: usize| (first + row) * c + h * d + e;
                    let keys = lo as usize..hi as usize;
                    let scores: Vec<f64> = keys
                        .clone()
                        .map(|j| {
                            let rel = &table[(i as i64 - j as i64 + far) as usize];
                            let dot: f64 = (0..d)
                                .map(|e| {
                                    let q = at(&self.q, cell(i, e));
                                    (q + at(&self.u, h * d + e)) * at(&self.k, cell(j, e))
                                        + (q + at(&self.w, h * d + e)) * rel[h * d + e]
                                })
                                .sum();
                            dot * SCALE
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
                    out.extend((0..d).map(|e| {
                        let read = keys.clone().zip(&scores);
                        read.map(|(j, s)| (s - top).exp() / sum * at(&self.v, cell(j, e)))
                            .sum::<f64>()
                    }));
                }
            }
            first += n;
        }
        out
    }
}

#[test]
fn a_relative_position_attention_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    for form in FORMS {
        attends(&mut gpu, form);
    }
}

fn attends(gpu: &mut Gpu, form: Form) {
    let Form { c, heads, clips } = form;
    let d = c / heads;
    let rows: usize = clips.iter().sum();
    let [one, two] = clips.map(|n| n as i32);
    let boxes = gpu.up_i32(&[one, 1, 1, 0, two, 1, 1, one]);
    let mut plane = |seed: u64| gpu.up(&noise(seed, rows * c));
    let ((q, qr), (k, kr), (v, vr)) = (plane(1), plane(2), plane(3));
    let (kb, rel_k) = gpu.up(&noise(4, c * c));
    let (u, w) = (noise(5, c), noise(6, c));
    let t = |b: u32, r: usize, w: usize, of: Dtype| Tensor::new(b, r as u32, w as u32, of);
    let weights = Weights {
        rel_k: t(kb, c, c, Dtype::Bf16),
        bias_u: t(gpu.up_f32(&u), heads, d, Dtype::F32),
        bias_v: t(gpu.up_f32(&w), heads, d, Dtype::F32),
    };
    let host = Host {
        form,
        q: qr,
        k: kr,
        v: vr,
        rel_k,
        u,
        w,
    };
    for chunks in [None, Some(Chunks { size: 8, left: 2 })] {
        let want = host.answer(chunks);
        // Both clips in one window, then the second alone, its rows and its
        // clip behind the first's.
        for (clip, first) in [(0usize, 0usize), (1, clips[0])] {
            let n = rows - first;
            let own = |b: u32| -> Placed { (t(b, n, c, Dtype::Bf16), (first * c) as u32).into() };
            let boxes = t(boxes, 2 - clip, 4, Dtype::I32);
            let o = gpu.zeros(rows * c);
            let reach = table_rows(n as u32, chunks) as usize;
            let table = t(gpu.up_f32(&vec![0.0; reach * c]), reach, c, Dtype::F32);
            gpu.run(|ctx| {
                attention(
                    ctx,
                    [q, k, v].map(own),
                    (boxes, 4 * clip as u32).into(),
                    weights,
                    heads as u32,
                    SCALE as f32,
                    BASE as f32,
                    chunks,
                    table,
                    own(o),
                    first as u32,
                )
            });
            let label = format!("rel_pos, {form:?}, {chunks:?}, from row {first}");
            close(
                &gpu.down(o, rows * c)[first * c..],
                &want[first * c..],
                &label,
            );
        }
    }
}
