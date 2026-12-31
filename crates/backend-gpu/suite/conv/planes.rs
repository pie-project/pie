//! What a vision tower does to a frame's plane, on the first device against
//! the host's rule: its blocks' largest values, its bilinear resampling, its
//! channels spread over it, its rows folded, averaged and repeated. Two clips
//! of unlike boxes, their rows after a row no clip holds, which is left as it
//! was; rows of an odd width too, which start or end mid-word.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::conv::resample;
use backend_gpu::kernels_slang::tensor::Placed;
use poem_ir::Dtype;

use crate::gpu::{Gpu, noise};

const REST: u32 = 0x4048_4048;

type Box3 = [usize; 3];

/// The clip table of `boxes`, their rows one after another from row 1, and
/// the rows it spans.
fn table(boxes: &[Box3]) -> (Vec<i32>, usize) {
    let (mut out, mut row) = (Vec::new(), 1);
    for &[t, h, w] in boxes {
        out.extend([t, h, w, row].map(|v| v as i32));
        row += t * h * w;
    }
    (out, row)
}

/// One launch's operands.
#[derive(Clone, Copy)]
struct Window {
    x: Placed,
    grid: Placed,
    to: Placed,
    y: Placed,
    bases: [u32; 2],
}

struct Planes {
    gpu: Gpu,
    /// `x`'s channels.
    wide: usize,
    boxes: Vec<Box3>,
    grid: u32,
    x: u32,
    held: Vec<f32>,
    rows: usize,
}

impl Planes {
    fn t(handle: u32, rows: usize, width: usize, dtype: Dtype) -> Tensor {
        Tensor::new(handle, rows as u32, width as u32, dtype)
    }

    /// `x` anew, of `wide` channels.
    fn is_of(&mut self, wide: usize) {
        self.wide = wide;
        let values = noise(21, (self.rows * wide).next_multiple_of(2));
        (self.x, self.held) = self.gpu.up(&values);
    }

    /// Column `col` of voxel `(t, h, w)` of clip `clip`.
    fn at(&self, clip: usize, [t, h, w]: Box3, col: usize) -> f32 {
        let before: usize = (self.boxes[..clip].iter())
            .map(|b| b.iter().product::<usize>())
            .sum();
        let [_, high, wide] = self.boxes[clip];
        self.held[(1 + before + (t * high + h) * wide + w) * self.wide + col]
    }

    /// What a kernel lands of `wide` bf16 a row, `boxes` its clips' own, over
    /// what was there: launched a clip at a time, the planes and the tables
    /// bound whole, so the second starts behind the first's rows.
    fn landed(
        &mut self,
        (boxes, wide): (&[Box3], usize),
        run: impl Fn(
            &backend_gpu::kernels_slang::encode::Ctx<'_>,
            Window,
        ) -> Result<(), backend_gpu::kernels_slang::Error>,
    ) -> Vec<f32> {
        let (to, rows) = table(boxes);
        let to = self.gpu.up_i32(&to);
        let words = (rows * wide).div_ceil(2);
        let y = self.gpu.up_u32(&vec![REST; words]);
        let (mut x_row, mut y_row) = (0, 0);
        for (clip, (from, land)) in self.boxes.iter().zip(boxes).enumerate() {
            // (row 0, which no clip holds, is the first launch's)
            let ahead = usize::from(clip == 0);
            let own = [from, land].map(|b| ahead + b.iter().product::<usize>());
            let placed = |b: u32, at: usize, rows: usize, w: usize, d: Dtype| -> Placed {
                (Self::t(b, rows, w, d), (at * w) as u32).into()
            };
            let window = Window {
                x: placed(self.x, x_row, own[0], self.wide, Dtype::Bf16),
                grid: placed(self.grid, clip, 1, 4, Dtype::I32),
                to: placed(to, clip, 1, 4, Dtype::I32),
                y: placed(y, y_row, own[1], wide, Dtype::Bf16),
                bases: [x_row as u32, y_row as u32],
            };
            self.gpu.run(|c| run(c, window));
            (x_row, y_row) = (x_row + own[0], y_row + own[1]);
        }
        (self.gpu.down_u32(y, words).iter())
            .flat_map(|word| [word << 16, word & 0xffff_0000].map(f32::from_bits))
            .collect()
    }

    /// `got`'s rows from row 1 are `want` of each clip's voxels in
    /// `boxes`, within `slack`, and row 0 is as it was.
    fn answers(
        &self,
        what: &str,
        (got, wide): (&[f32], usize),
        boxes: &[Box3],
        slack: f32,
        want: impl Fn(usize, Box3, usize) -> f32,
    ) {
        let rest = f32::from_bits(REST & 0xffff_0000);
        assert!(
            got[..wide].iter().all(|v| *v == rest),
            "{what}: a row of no clip was written"
        );
        let mut row = 1;
        for (clip, &[ts, hs, ws]) in boxes.iter().enumerate() {
            for v in 0..ts * hs * ws {
                let voxel = [v / (hs * ws), v / ws % hs, v % ws];
                for col in 0..wide {
                    let (got, want) = (got[row * wide + col], want(clip, voxel, col));
                    assert!(
                        (got - want).abs() <= slack * want.abs().max(1.0),
                        "{what}: clip {clip}'s {voxel:?} column {col} is {got}, the host's {want}"
                    );
                }
                row += 1;
            }
        }
    }
}

#[test]
fn a_frame_s_plane_is_pooled_and_resampled_as_the_host_does() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let boxes = vec![[2, 6, 8], [1, 3, 10]];
    let (grid, rows) = table(&boxes);
    let grid = gpu.up_i32(&grid);
    let mut planes = Planes {
        gpu,
        wide: 0,
        boxes: boxes.clone(),
        grid,
        x: 0,
        held: Vec::new(),
        rows,
    };
    for wide in [6, 3] {
        planes.is_of(wide);
        pooled_and_resampled(&mut planes);
        // Blocks of `2 x 2` channels spread over the plane.
        planes.is_of(4 * wide);
        let spread: Vec<Box3> = boxes.iter().map(|&[t, h, w]| [t, 2 * h, 2 * w]).collect();
        let got = planes.landed((&spread, wide), |c, w| {
            resample::pixel_shuffle(c, w.x, w.grid, [1, 2, 2], 0, w.to, w.y, w.bases)
        });
        planes.answers(
            "spread",
            (&got, wide),
            &spread,
            0.0,
            |clip, [t, h, w], col| {
                planes.at(clip, [t, h / 2, w / 2], 4 * col + 2 * (h % 2) + w % 2)
            },
        );
    }
}

fn pooled_and_resampled(planes: &mut Planes) {
    let (boxes, wide) = (planes.boxes.clone(), planes.wide);

    // A block's largest value: time padded at its front to whole blocks.
    let halved: Vec<Box3> = boxes
        .iter()
        .map(|&[t, h, w]| [t.div_ceil(2), h / 2, w / 2])
        .collect();
    let got = planes.landed((&halved, wide), |c, w| {
        resample::max_down(c, w.x, w.grid, [2, 2, 2], w.to, w.y, w.bases)
    });
    planes.answers(
        "the largest",
        (&got, wide),
        &halved,
        0.0,
        |clip, [t, h, w], col| {
            let pad = boxes[clip][0] % 2;
            (0..8)
                .filter_map(|b| {
                    (2 * t + b / 4)
                        .checked_sub(pad)
                        .map(|t| [t, 2 * h + b / 2 % 2, 2 * w + b % 2])
                })
                .map(|v| planes.at(clip, v, col))
                .fold(f32::NEG_INFINITY, f32::max)
        },
    );

    // Three rows of a plane folded into channels, and averaged into one; each
    // voxel repeated over a `2 x 2` block.
    let thirds: Vec<Box3> = boxes.iter().map(|&[t, h, w]| [t, h / 3, w]).collect();
    let got = planes.landed((&thirds, 3 * wide), |c, w| {
        resample::pixel_unshuffle(c, w.x, w.grid, [1, 3, 1], w.to, w.y, w.bases)
    });
    planes.answers(
        "folded",
        (&got, 3 * wide),
        &thirds,
        0.0,
        |clip, [t, h, w], col| planes.at(clip, [t, 3 * h + col % 3, w], col / 3),
    );
    let got = planes.landed((&thirds, wide), |c, w| {
        resample::avg_down(c, w.x, w.grid, [1, 3, 1], 3, w.to, w.y, w.bases)
    });
    planes.answers(
        "averaged",
        (&got, wide),
        &thirds,
        1.0 / 128.0,
        |clip, [t, h, w], col| {
            (0..3)
                .map(|i| planes.at(clip, [t, 3 * h + i, w], col))
                .sum::<f32>()
                / 3.0
        },
    );
    let doubled: Vec<Box3> = boxes.iter().map(|&[t, h, w]| [t, 2 * h, 2 * w]).collect();
    let got = planes.landed((&doubled, wide), |c, w| {
        resample::upsample_nearest(c, w.x, w.grid, [1, 2, 2], false, w.to, w.y, w.bases)
    });
    planes.answers(
        "repeated",
        (&got, wide),
        &doubled,
        0.0,
        |clip, [t, h, w], col| planes.at(clip, [t, h / 2, w / 2], col),
    );

    for (align, sized) in [
        (false, [[2, 9, 5], [1, 7, 10]]),
        (true, [[2, 11, 3], [1, 1, 19]]),
    ] {
        let got = planes.landed((&sized, wide), |c, w| {
            resample::resize_bilinear(c, w.x, w.grid, align, w.to, w.y, w.bases)
        });
        planes.answers(
            "resampled",
            (&got, wide),
            &sized,
            1.0 / 128.0,
            |clip, [t, h, w], col| {
                // The two rows (or columns) read, and the far one's share.
                let taps = |from: usize, to: usize, o: usize| {
                    let src = match align {
                        true if to > 1 => o as f32 * (from - 1) as f32 / (to - 1) as f32,
                        true => 0.0,
                        false => ((o as f32 + 0.5) * from as f32 / to as f32 - 0.5).max(0.0),
                    };
                    let lo = (src as usize).min(from - 1);
                    [
                        (lo, 1.0 - (src - lo as f32)),
                        ((lo + 1).min(from - 1), src - lo as f32),
                    ]
                };
                let (from, to) = (boxes[clip], sized[clip]);
                let mut sum = 0.0;
                for (h, a) in taps(from[1], to[1], h) {
                    for (w, b) in taps(from[2], to[2], w) {
                        sum += a * b * planes.at(clip, [t, h, w], col);
                    }
                }
                sum
            },
        );
    }
}
