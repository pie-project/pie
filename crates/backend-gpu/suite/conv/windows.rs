//! `conv.windows` and its inverse on the first device against the layout
//! walked on the host: two clips behind another's rows, tiled by windows that
//! pad both axes and by ones a whole axis long.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::conv::windows;
use poem_ir::Dtype;

use crate::gpu::{Gpu, noise};

const C: usize = 4;
/// Each clip's `(t, h, w)`, and the fire's rows before the first's.
const CLIPS: [[usize; 3]; 2] = [[1, 5, 7], [2, 4, 6]];
const BEFORE: usize = 11;

/// Each window-major row's raster row (`None`, a padding row), and each
/// window's first row, then the end.
fn laid(size: [usize; 2]) -> (Vec<Option<usize>>, Vec<i32>) {
    let (mut rows, mut bounds, mut first) = (Vec::new(), vec![0], 0);
    for [t, h, w] in CLIPS {
        let [wh, ww] = [
            if size[0] == 0 { h } else { size[0] },
            if size[1] == 0 { w } else { size[1] },
        ];
        for at in 0..t * h.div_ceil(wh) * w.div_ceil(ww) {
            let (frame, tile) = (
                at / (h.div_ceil(wh) * w.div_ceil(ww)),
                at % (h.div_ceil(wh) * w.div_ceil(ww)),
            );
            for within in 0..wh * ww {
                let y = tile / w.div_ceil(ww) * wh + within / ww;
                let x = tile % w.div_ceil(ww) * ww + within % ww;
                rows.push((y < h && x < w).then_some(first + (frame * h + y) * w + x));
            }
            bounds.push(rows.len() as i32);
        }
        first += t * h * w;
    }
    (rows, bounds)
}

#[test]
fn windows_and_their_inverse_answer_the_layout() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let raster: usize = CLIPS.iter().map(|c| c.iter().product::<usize>()).sum();
    let mut boxes = Vec::new();
    let mut at = BEFORE;
    for clip in CLIPS {
        boxes.extend(clip.map(|n| n as i32));
        boxes.push(at as i32);
        at += clip.iter().product::<usize>();
    }
    let grid = Tensor::new(gpu.up_i32(&boxes), CLIPS.len() as u32, 4, Dtype::I32);
    let (x, held) = gpu.up(&noise(5, raster * C));
    let t = |b: u32, rows: usize| Tensor::new(b, rows as u32, C as u32, Dtype::Bf16);
    for size in [[3usize, 3], [0, 4]] {
        let (rows, bounds) = laid(size);
        // One entry past the last window's end, which repeats it.
        let entries = bounds.len() + 1;
        let (y, back) = (gpu.zeros(rows.len() * C), gpu.zeros(raster * C));
        let ends = gpu.up_i32(&vec![-1; entries]);
        let tiles = size.map(|n| n as u32);
        gpu.run(|c| {
            let ends = Tensor::new(ends, entries as u32, 1, Dtype::I32);
            let y = t(y, rows.len());
            windows::windows(c, t(x, raster), grid, tiles, y, ends, BEFORE as u32)?;
            windows::unwindows(c, y, grid, tiles, t(back, raster), BEFORE as u32)
        });
        let want: Vec<f32> = (rows.iter())
            .flat_map(|row| match row {
                Some(row) => held[row * C..][..C].to_vec(),
                None => vec![0.0; C],
            })
            .collect();
        assert_eq!(gpu.down(y, rows.len() * C), want, "windows of {size:?}");
        let ends = gpu.down_u32(ends, entries);
        let last = bounds[bounds.len() - 1];
        let want: Vec<u32> = (bounds.iter().chain([&last])).map(|&b| b as u32).collect();
        assert_eq!(ends, want, "bounds of {size:?}");
        assert_eq!(gpu.down(back, raster * C), held, "the inverse of {size:?}");
    }
}
