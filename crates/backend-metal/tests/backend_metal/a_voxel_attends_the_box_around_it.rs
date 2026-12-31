#![cfg(target_vendor = "apple")]
//! `attn.voxel_window` answers a host reference on either kernel: two clips
//! of a fire behind another class's rows, no side of the first a whole number
//! of tiles, and the second narrower than the box; the same bits by strips.

use crate::common::{bytes, f32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::attn::voxel_window::{Kernel, fire_kernel};
use poem_ir::Dtype;

const HEADS: usize = 3;
const DIM: usize = 64;
const C: usize = HEADS * DIM;
const WINDOW: [usize; 3] = [5, 3, 11];
const CLIPS: [[usize; 3]; 2] = [[6, 5, 21], [2, 7, 3]];
/// Another class's rows, before the planes' first in the fire.
const BEFORE: usize = 24;
const SCALE: f32 = 0.125;

/// The cells of `n` that cell `at` reads through a side of `window`.
fn reads(at: usize, window: usize, n: usize) -> std::ops::Range<usize> {
    let held = window.min(n);
    let from = at.saturating_sub(window / 2).min(n - held);
    from..from + held
}

fn reference([q, k, v]: [&[f32]; 3]) -> Vec<f64> {
    let mut want = vec![0f64; q.len()];
    let mut off = 0;
    for [t, h, w] in CLIPS {
        for r in 0..t * h * w {
            let at = [r / (h * w), r / w % h, r % w];
            let [ts, hs, ws] = std::array::from_fn(|i| reads(at[i], WINDOW[i], [t, h, w][i]));
            let keys: Vec<usize> = (ts.flat_map(|t| hs.clone().map(move |h| (t, h))))
                .flat_map(|(t, y)| ws.clone().map(move |x| off + (t * h + y) * w + x))
                .collect();
            for head in (0..C).step_by(DIM) {
                let score = |j: usize| -> f64 {
                    (head..head + DIM)
                        .map(|c| f64::from(q[(off + r) * C + c]) * f64::from(k[j * C + c]))
                        .sum()
                };
                let scores: Vec<f64> = (keys.iter())
                    .map(|&j| score(j) * f64::from(SCALE))
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = scores.iter().map(|s| (s - top).exp()).sum();
                for c in head..head + DIM {
                    want[(off + r) * C + c] = (scores.iter().zip(&keys))
                        .map(|(s, j)| (s - top).exp() / total * f64::from(v[j * C + c]))
                        .sum();
                }
            }
        }
        off += t * h * w;
    }
    want
}

#[test]
fn a_voxel_attends_the_box_around_it() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let (handles, pipes) = (Handles::new(), Pipelines::new());
    let upload = |bytes: &[u8]| {
        let mut buffer = Buffer::zeroed(&dev, bytes.len() as u64).unwrap();
        buffer.write(0, bytes).unwrap();
        buffer
    };
    let bound = |b: &Buffer, rows: usize, width: usize, dtype: Dtype| {
        let handle = handles.bind(b, 0, b.bytes()).unwrap();
        Tensor::new(handle, rows as u32, width as u32, dtype)
    };
    let rows: usize = CLIPS
        .iter()
        .map(|clip| clip.iter().product::<usize>())
        .sum();
    let planes = [3, 5, 11].map(|seed| vals(rows * C, seed));
    let want = reference([&planes[0], &planes[1], &planes[2]]);
    let mut off = BEFORE;
    let mut grid = Vec::new();
    for clip in CLIPS {
        grid.extend(clip.map(|side| side as i32));
        grid.push(off as i32);
        off += clip.iter().product::<usize>();
    }
    let grid = upload(
        &grid
            .iter()
            .flat_map(|n| n.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let [q, k, v] = planes.map(|plane| upload(&bytes(&plane)));
    let size = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
    for kernel in [Kernel::Simdgroup, Kernel::Nax] {
        if kernel == Kernel::Nax && dev.family() < 10 {
            continue;
        }
        // One launch, then strips of rows that end inside a tile.
        let [raw, strips] = [u32::MAX, 101].map(|most| {
            let out = upload(&vec![0xa5; rows * C * 2]);
            let frame = dev.frame().unwrap();
            fire_kernel(
                &Sink::new(&dev, &frame, &pipes, &handles),
                (kernel, most),
                [&q, &k, &v].map(|b| bound(b, rows, C, Dtype::Bf16)),
                (bound(&grid, CLIPS.len(), 4, Dtype::I32), BEFORE as u32),
                WINDOW.map(|side| side as u32),
                DIM as u32,
                SCALE,
                bound(&out, rows, C, Dtype::Bf16),
            )
            .unwrap();
            frame.commit().unwrap();
            handles
                .read(handles.bind(&out, 0, out.bytes()).unwrap(), out.bytes())
                .unwrap()
        });
        assert!(raw == strips, "{kernel:?}: strips answer other bits");
        for (cell, (got, want)) in f32s(&raw).iter().zip(&want).enumerate() {
            // (the answer lands in bf16, half a step of which is 0.4%)
            assert!(
                (f64::from(*got) - want).abs() < 0.02 * size + 0.004 * want.abs(),
                "{kernel:?}, row {} channel {}: {got}, not {want}",
                cell / C,
                cell % C
            );
        }
    }
}
