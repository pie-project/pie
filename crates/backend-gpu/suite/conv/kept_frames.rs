//! A causal convolution over a clip cut into fires, each reading the frames
//! the last one left, answers the host's over the clip whole: two clips of
//! different planes a fire, of one frame and of more than the taps reach, a
//! record cut in pieces, through every kernel that runs it, the two in one
//! window and each in its own, the second behind the first's odd rows.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::conv::cache::{Kept, cache_store};
use backend_gpu::kernels_slang::conv::conv3d::{Conv3d, conv3d};
use backend_gpu::kernels_slang::ssm::StatePool;
use backend_gpu::kernels_slang::tensor::{Placed, Segments};
use poem_ir::{Dtype, PadMode};

use crate::gpu::{Gpu, close, noise};

const PLANES: [[usize; 2]; 2] = [[5, 3], [6, 9]];

/// Each fire's frames of each clip, the last more than the taps reach.
const FIRES: [[usize; 2]; 3] = [[1, 1], [2, 1], [1, 3]];

const KEPT: usize = 2;

#[test]
fn a_convolution_reads_the_frames_the_last_fire_left() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    // The tiled kernels' three widths, the strips', the flat one's (a frame
    // of an odd number of values among its clips) and one channel at a time.
    for (c_in, c_out, depthwise) in [
        (16, 64, false),
        (16, 32, false),
        (16, 8, false),
        (6, 8, false),
        (3, 3, false),
        (3, 3, true),
        (8, 8, true),
    ] {
        for windows in [&[(0, 2)][..], &[(0, 1), (1, 1)]] {
            answers(&mut gpu, (c_in, c_out, depthwise), windows);
        }
    }
}

/// `windows`: the first clip of each, and how many.
fn answers(
    gpu: &mut Gpu,
    (c_in, c_out, depthwise): (usize, usize, bool),
    windows: &[(usize, usize)],
) {
    let what = format!("{c_in} into {c_out}, depthwise {depthwise}, windows {windows:?}");
    let t = |buf: u32, r: usize, w: usize, d: Dtype| Tensor::new(buf, r as u32, w as u32, d);
    let per = if depthwise { 1 } else { c_in };
    let (wb, w) = gpu.up(&noise(19, c_out * 27 * per));
    let x: [Vec<f32>; 2] = std::array::from_fn(|clip| {
        let frames: usize = FIRES.iter().map(|fire| fire[clip]).sum();
        let [h, wide] = PLANES[clip];
        noise(7 + clip as u64, frames * h * wide * c_in)
    });

    // A record a clip after a word of another row's, in pieces of forty
    // voxels, the two records' out of order.
    let (held, piece, pieces) = (KEPT * 6 * 9, 40, 3);
    let slot = 1 + piece * c_in / 2;
    let pool = gpu.zeros(2 * pieces * slot * 2);
    let slots = gpu.up_i32(&[9, 5, 0, 2, 9, 1, 4, 3]);
    let state = StatePool {
        bank: t(0, 2, held * c_in, Dtype::Bf16),
        slots: t(slots, 2, 1 + pieces, Dtype::I32),
        pool: Segments::one(pool, (2 * pieces * slot) as u32),
        origin: 1,
        slot_stride: slot as u32,
        pieces: 1 + pieces as u32,
        piece_first: 1,
        piece_atoms: piece as u32,
        snapshots: None,
    };

    let mut done = [0usize; 2];
    for lens in FIRES {
        let (mut grid, mut fed, mut want, mut rows) = (vec![], vec![], vec![], 0);
        let mut starts = vec![];
        for clip in 0..2 {
            let ([h, wide], frames) = (PLANES[clip], lens[clip]);
            let plane = h * wide;
            grid.extend([frames, h, wide, rows].map(|n| n as i32));
            starts.push(rows);
            fed.extend_from_slice(&x[clip][done[clip] * plane * c_in..][..frames * plane * c_in]);
            rows += frames * plane;
            for row in 0..frames * plane {
                let at = [done[clip] + row / plane, row / wide % h, row % wide];
                for n in 0..c_out {
                    let mut sum = 0f64;
                    for tap in 0..27 {
                        let from = [at[0] + tap / 9, at[1] + tap / 3 % 3, at[2] + tap % 3];
                        if from[0] < KEPT
                            || !(1..=h).contains(&from[1])
                            || !(1..=wide).contains(&from[2])
                        {
                            continue;
                        }
                        let voxel = ((from[0] - KEPT) * h + from[1] - 1) * wide + from[2] - 1;
                        for c in 0..per {
                            let read = if depthwise { n } else { c };
                            sum += f64::from(crate::gpu::widen(crate::gpu::bf16(
                                x[clip][voxel * c_in + read],
                            ))) * f64::from(w[(n * 27 + tap) * per + c]);
                        }
                    }
                    want.push(sum);
                }
            }
            done[clip] += frames;
        }
        let (xb, _) = gpu.up(&fed);
        starts.push(rows);
        let table = gpu.up_i32(&grid);
        let out = gpu.zeros(rows * c_out);
        for &(first, clips) in windows {
            let (from, to) = (starts[first], starts[first + clips]);
            let of = |buf: u32, wide: usize| -> Placed {
                let rows = t(buf, to - from, wide, Dtype::Bf16);
                (rows, (from * wide) as u32).into()
            };
            let grid: Placed = (t(table, clips, 4, Dtype::I32), 4 * first as u32).into();
            let kept = Kept {
                state,
                first: first as u32,
            };
            gpu.run(|c| {
                conv3d(
                    c,
                    of(xb, c_in),
                    grid,
                    t(wb, c_out, 27 * per, Dtype::Bf16),
                    None,
                    Conv3d {
                        k: [3; 3],
                        stride: [1; 3],
                        pad: [KEPT as u32, 1, 1],
                        pad_back: [0, 1, 1],
                        causal_t: true,
                        pad_mode: [PadMode::Zero; 3],
                        dilation: [1; 3],
                        depthwise,
                    },
                    grid,
                    of(out, c_out),
                    [from as u32; 2],
                    Some(&kept),
                )?;
                cache_store(c, of(xb, c_in), grid, KEPT as u32, &kept, from as u32)
            });
        }
        close(
            &gpu.down(out, rows * c_out),
            &want,
            &format!("{what}, frames {lens:?}"),
        );
    }
}
