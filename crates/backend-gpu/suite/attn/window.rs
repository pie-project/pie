//! `attn.voxel_window` on the first device against an f64 host reference:
//! clips of several shapes side by side, whole and cut to the later clips'
//! window of the fire's rows; one longer than a workgroup's run of rows
//! along a line, one narrower than the window on every axis. Every head
//! width the kernel holds, in one dispatch, and cut into several within a clip.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::attn::window::{STRIP, Window, attention};
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, noise};

const HEADS: [usize; 3] = [64, 32, 8];
const C: usize = 128;
const CLIPS: [[usize; 3]; 3] = [[3, 4, 37], [5, 6, 13], [2, 1, 3]];
const CELLS: [[usize; 3]; 2] = [[3, 5, 7], [11, 11, 11]];
const SCALE: f32 = 0.125;

/// The cells an axis of `n` gives cell `i`.
fn span(i: usize, n: usize, window: usize) -> std::ops::Range<usize> {
    let w = window.min(n);
    let from = i.saturating_sub(window / 2).min(n - w);
    from..from + w
}

/// Each clip's rows of `o` in heads of `dim`, clip after clip.
fn reference(planes: [&[f32]; 3], window: [usize; 3], dim: usize) -> Vec<f64> {
    let [q, k, v] = planes;
    let at = |x: &[f32], r: usize, c: usize| f64::from(x[r * C + c]);
    let mut out = Vec::new();
    let mut first = 0;
    for [t, h, w] in CLIPS {
        for r in 0..t * h * w {
            let (ft, fh, fw) = (r / (h * w), r / w % h, r % w);
            let (st, sh, sw) = (
                span(ft, t, window[0]),
                span(fh, h, window[1]),
                span(fw, w, window[2]),
            );
            let keys: Vec<usize> = st
                .flat_map(|a| sh.clone().map(move |b| (a * h + b) * w))
                .flat_map(|line| sw.clone().map(move |c| first + line + c))
                .collect();
            for head in 0..C / dim {
                let cols = head * dim..(head + 1) * dim;
                let scores: Vec<f64> = (keys.iter())
                    .map(|&key| {
                        let dot = cols.clone().map(|c| at(q, first + r, c) * at(k, key, c));
                        dot.sum::<f64>() * f64::from(SCALE)
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
                for c in cols {
                    let mixed = (keys.iter().zip(&scores))
                        .map(|(&key, s)| (s - top).exp() * at(v, key, c))
                        .sum::<f64>();
                    out.push(mixed / sum);
                }
            }
        }
        first += t * h * w;
    }
    out
}

#[test]
fn a_voxel_window_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let counts = CLIPS.map(|clip| clip.iter().product::<usize>());
    let rows: usize = counts.iter().sum();
    let mut boxes = Vec::new();
    let mut off = 0;
    for (clip, n) in CLIPS.iter().zip(counts) {
        boxes.extend(clip.map(|d| d as i32));
        boxes.push(off);
        off += n as i32;
    }
    let (all, later) = (gpu.up_i32(&boxes), gpu.up_i32(&boxes[4..]));
    let mut plane = |seed: u64| {
        let values = noise(seed, rows * C);
        let (whole, held) = gpu.up(&values);
        let (cut, _) = gpu.up(&values[counts[0] * C..]);
        (whole, cut, held)
    };
    let ((q, qc, qr), (k, kc, kr), (v, vc, vr)) = (plane(1), plane(2), plane(3));
    for (cells, dim) in CELLS
        .into_iter()
        .flat_map(|cells| HEADS.map(|dim| (cells, dim)))
    {
        let want = reference([&qr, &kr, &vr], cells, dim);
        // The last fire's grid holds no clip of its first rows, another
        // class's: they stay as they were.
        let mut others = want.clone();
        others[..counts[0] * C].fill(0.0);
        for (planes, grid, clips, first, want, strip) in [
            ([q, k, v], all, CLIPS.len(), 0, &want, STRIP),
            ([q, k, v], all, CLIPS.len(), 0, &want, 96),
            (
                [qc, kc, vc],
                later,
                CLIPS.len() - 1,
                counts[0],
                &want,
                STRIP,
            ),
            ([qc, kc, vc], later, CLIPS.len() - 1, counts[0], &want, 32),
            ([q, k, v], later, CLIPS.len() - 1, 0, &others, STRIP),
        ] {
            let n = (rows - first) * C;
            let t = |b: u32| Tensor::new(b, (rows - first) as u32, C as u32, Dtype::Bf16);
            let o = gpu.zeros(n);
            let table = Tensor::new(grid, clips as u32, 4, Dtype::I32);
            let window = Window {
                cells: cells.map(|d| d as u32),
                head_dim: dim as u32,
                sm_scale: SCALE,
                strip,
            };
            gpu.run(|c| attention(c, planes.map(t), table, window, t(o), first as u32));
            let label = format!(
                "a window of {cells:?}, heads of {dim}, from row {first}, {clips} clips, strips of {strip}"
            );
            close(&gpu.down(o, n), &want[first * C..], &label);
        }
    }
}
