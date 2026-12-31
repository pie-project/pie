//! `conv.windows` and its inverse on the first device against the layout
//! walked on the host: two clips behind another's rows, tiled by windows that
//! pad both axes and by ones a whole axis long.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::conv::windows;
use backend_gpu::kernels_slang::tensor::Placed;
use poem::ops::{attn, conv, elemwise};
use poem::{ForwardHybrid, Input, InputAxis, Request, StateRows, trace_hybrid};
use poem_compiler::VoxelLadder;
use poem_ir::{Dtype, RaggedMask};

use crate::backend::{self, Clips, Lane, Seated};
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
        let moved: Vec<f32> = (rows.iter())
            .flat_map(|row| match row {
                Some(row) => held[row * C..][..C].to_vec(),
                None => vec![0.0; C],
            })
            .collect();
        assert_eq!(gpu.down(y, rows.len() * C), moved, "windows of {size:?}");
        let ends = gpu.down_u32(ends, entries);
        let last = bounds[bounds.len() - 1];
        let want: Vec<u32> = (bounds.iter().chain([&last])).map(|&b| b as u32).collect();
        assert_eq!(ends, want, "bounds of {size:?}");
        assert_eq!(gpu.down(back, raster * C), held, "the inverse of {size:?}");

        // A clip a window: the second's rows, its clip and its bounds behind
        // the first's, over planes bound whole.
        let (y, back) = (gpu.zeros(rows.len() * C), gpu.zeros(raster * C));
        let own = CLIPS.map(|[t, h, w]| {
            let [wh, ww] =
                [[size[0], h], [size[1], w]].map(|[of, all]| if of == 0 { all } else { of });
            let held = t * h.div_ceil(wh) * w.div_ceil(ww);
            (t * h * w, held * wh * ww, held + 1)
        });
        let bounds_of = own.map(|(_, _, bounds)| bounds);
        let ends = gpu.up_i32(&vec![-1; bounds_of.iter().sum()]);
        let (mut raw, mut tiled, mut bound) = (0, 0, 0);
        for (clip, (raw_rows, tiled_rows, bounds)) in own.into_iter().enumerate() {
            let from =
                |of: Tensor, first: usize| -> Placed { (of, first as u32 * of.width).into() };
            let grid = from(Tensor::new(grid.buf, 1, 4, Dtype::I32), clip);
            let ends = from(Tensor::new(ends, bounds as u32, 1, Dtype::I32), bound);
            let base = (BEFORE + raw) as u32;
            let y = from(t(y, tiled_rows), tiled);
            gpu.run(|c| windows::windows(c, from(t(x, raw_rows), raw), grid, tiles, y, ends, base));
            gpu.run(|c| windows::unwindows(c, y, grid, tiles, from(t(back, raw_rows), raw), base));
            (raw, tiled, bound) = (raw + raw_rows, tiled + tiled_rows, bound + bounds);
        }
        assert_eq!(
            gpu.down(y, rows.len() * C),
            moved,
            "a clip a window of {size:?}"
        );
        assert_eq!(gpu.down(back, raster * C), held, "its inverse of {size:?}");
        let got = gpu.down_u32(ends, bound);
        let (first, second) = got.split_at(bounds_of[0]);
        let whole: Vec<u32> = laid(size).1.iter().map(|&b| b as u32).collect();
        let (one, two) = (&whole[..bounds_of[0]], &whole[bounds_of[0] - 1..]);
        assert_eq!(first, one, "the first clip's bounds of {size:?}");
        let two: Vec<u32> = two.iter().map(|b| b - two[0]).collect();
        assert_eq!(second, two, "the second clip's bounds of {size:?}");
    }
}

/// A picture read by its patches whose grid is halved past them, its last
/// cells attended a window at a time (Hiera's).
struct Halved;

const PATCH: [u32; 3] = [1, 4, 4];
const HEAD: u32 = 64;

impl ForwardHybrid for Halved {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let (mut grid, patches) = (inputs.grid(), inputs.token_grid(PATCH));
        let x = inputs.input("picture", Dtype::Bf16, InputAxis::Voxel, HEAD, None);
        let rows = conv::patchify(&x, &grid, PATCH, &patches);
        let mut x = conv::unpatchify(&rows, &patches, PATCH, &grid);
        for _ in 0..3 {
            (x, grid) = conv::max_down(&x, &grid, [1, 2, 2]);
        }
        let (tiled, bounds) = conv::windows(&x, &grid, [2, 2], [1, 1]);
        let y = attn::ragged(
            &tiled,
            &tiled,
            &tiled,
            &bounds,
            &bounds,
            HEAD,
            0.125,
            RaggedMask::None,
        )
        .expect("one shape of heads");
        let y = conv::unwindows(&y, &grid, [2, 2], [1, 1]);
        poem::output("cells", &elemwise::cast(&y, Dtype::F32), Some(&grid));
    }
}

/// A class one patch of whose picture is less than a cell where its windows
/// are tiled is no class the kernels refuse: the load's own fire of it holds
/// a window, and a request's picture is read. A picture of no window is
/// still refused, by name.
#[test]
fn a_class_whose_windows_lie_past_its_patch_is_served() {
    let Some(device) = super::own_rows::device() else {
        return;
    };
    let trace = trace_hybrid("halved-past-its-patch", &Halved, backend::PLATFORM);
    let (shell, dir) = super::own_rows::load(&trace, VoxelLadder::new(256, 4), &device);
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.expect("the load names the class");
    let refused = &shell.named().unservable;
    assert!(refused.is_empty(), "held unservable: {refused:?}");
    shell.open(0).expect("slot 0 opens");
    // Ones: every window's attention over them is ones.
    let mut fire = |side: u32| {
        let tokens = vec![0u32; (side / PATCH[1]).pow(2) as usize];
        let lanes = [Seated {
            kv_less: true,
            ..Seated::of(Lane {
                slot: 0,
                word: (trace.facts).word(&Request::new(tokens.len() as u32, false)),
                tokens: &tokens,
            })
        }];
        let payload = [0x80u8, 0x3f].repeat((side * side * HEAD) as usize);
        let clips = [Clips {
            lane: 0,
            boxes: &[[1, side, side]],
            payload: &payload,
            input: 0,
        }];
        shell.fire_planes(&lanes, &clips)
    };
    let planes = fire(16).expect("a picture of one whole window is read");
    let got = &planes[0].values[planes[0].lanes[0].clone()];
    assert_eq!(got.len(), 4 * HEAD as usize, "its four cells");
    assert!(got.iter().all(|v| (v - 1.0).abs() < 1e-2), "{got:?}");
    let why = match fire(4) {
        Ok(_) => panic!("a picture of no window is refused"),
        Err(why) => why.to_string(),
    };
    assert!(why.contains("names no segment"), "{why}");
}
