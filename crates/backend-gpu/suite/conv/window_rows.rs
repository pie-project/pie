//! A window's token cells and group norm over planes and a clip table bound
//! whole, the window starting past the fire's first row and its first clip.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::attn::voxel;
use backend_gpu::kernels_slang::conv::conv3d::{self, Conv3d};
use backend_gpu::kernels_slang::conv::{group_norm, rule};
use backend_gpu::kernels_slang::gather::pixels;
use backend_gpu::kernels_slang::ssm::RowSpan;
use backend_gpu::kernels_slang::tensor::Placed;
use poem_ir::{Dtype, PadMode, VoxelSegment};

use crate::gpu::{Gpu, close, noise};

/// Each clip's extent.
const CLIPS: [[usize; 3]; 3] = [[1, 2, 3], [2, 2, 2], [1, 3, 1]];

fn voxels([t, h, w]: [usize; 3]) -> usize {
    t * h * w
}

/// The table, a clip's first row `firsts` of it.
fn table(gpu: &mut Gpu, firsts: [usize; 3]) -> Tensor {
    let rows: Vec<i32> = (CLIPS.iter().zip(firsts))
        .flat_map(|([t, h, w], first)| [*t, *h, *w, first].map(|v| v as i32))
        .collect();
    Tensor::new(gpu.up_i32(&rows), 3, 4, Dtype::I32)
}

#[test]
fn a_windows_cells_are_read_past_the_first_row_and_clip() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const ROWS: usize = 24;
    const WIDTH: usize = 6;
    const FIRSTS: [usize; 3] = [1, 9, 19];
    let tgrid = table(&mut gpu, FIRSTS);
    let at: Vec<i32> = (0..ROWS as i32).map(|row| 100 + row).collect();
    let positions = Tensor::new(gpu.up_i32(&at), ROWS as u32, 1, Dtype::I32);
    let cell = |row: usize| -> [f64; WIDTH] {
        let clip = (CLIPS.iter().zip(FIRSTS))
            .find(|(clip, first)| (*first..first + voxels(**clip)).contains(&row));
        let Some(([t, h, w], first)) = clip else {
            return [100.0 + row as f64, 0.0, 0.0, 0.0, 0.0, 0.0];
        };
        let local = row - first;
        let (plane, column) = (local / w, local % w);
        [plane / h, plane % h, column, *t, *h, *w].map(|v| v as f64)
    };
    // (rows and clips of each window)
    for windows in [
        vec![((0, ROWS), (0, 3))],
        vec![((0, 7), (0, 1)), ((7, ROWS - 7), (1, 2))],
    ] {
        let landed = gpu.up_f32(&vec![-1.0; ROWS * WIDTH]);
        let y = Tensor::new(landed, ROWS as u32, WIDTH as u32, Dtype::F32);
        for &((row0, rows), (clip0, clips)) in &windows {
            let span = |row0: usize, rows: usize| RowSpan {
                row0: row0 as u32,
                rows: rows as u32,
            };
            let (window, clips) = (span(row0, rows), span(clip0, clips));
            gpu.run(|c| rule::cells(c, tgrid, clips, positions, 0, y, row0 as u32, window));
        }
        let want: Vec<f64> = (0..ROWS).flat_map(cell).collect();
        let what = format!("cells, windows {}", windows.len());
        close(&gpu.down_f32(landed, ROWS * WIDTH), &want, &what);
    }
}

#[test]
fn a_windows_clips_are_normed_past_the_first_row_and_clip() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const CHANNELS: usize = 16;
    const GROUPS: usize = 4;
    const EPS: f32 = 1e-5;
    let firsts = [0, 6, 14];
    let rows = CLIPS.iter().map(|&clip| voxels(clip)).sum::<usize>();
    let grid = table(&mut gpu, firsts);
    let (x, values) = gpu.up(&noise(91, rows * CHANNELS));
    let (gain, shift) = (noise(92, CHANNELS), noise(93, CHANNELS));
    let plane = |buf| Tensor::new(buf, 1, CHANNELS as u32, Dtype::F32);
    let (weight, bias) = (plane(gpu.up_f32(&gain)), plane(gpu.up_f32(&shift)));
    let mut want = vec![0.0f64; rows * CHANNELS];
    for (clip, first) in CLIPS.iter().zip(firsts) {
        let own = first..first + voxels(*clip);
        for group in 0..GROUPS {
            let each = CHANNELS / GROUPS;
            let columns = group * each..(group + 1) * each;
            let cells: Vec<usize> = (own.clone())
                .flat_map(|row| columns.clone().map(move |column| row * CHANNELS + column))
                .collect();
            let count = cells.len() as f64;
            let mean = cells.iter().map(|&at| f64::from(values[at])).sum::<f64>() / count;
            let spread = cells
                .iter()
                .map(|&at| (f64::from(values[at]) - mean).powi(2));
            let scale = (spread.sum::<f64>() / count + f64::from(EPS)).sqrt();
            for at in cells {
                let (gain, shift) = (gain[at % CHANNELS], shift[at % CHANNELS]);
                want[at] =
                    (f64::from(values[at]) - mean) / scale * f64::from(gain) + f64::from(shift);
            }
        }
    }
    let floats = group_norm::scratch_floats(3, GROUPS as u32) as usize;
    let room = gpu.up_f32(&vec![0.0; floats]);
    let split = floats - 3 * GROUPS * 2;
    let partials = Tensor::new(room, split as u32, 1, Dtype::F32);
    let stats = gpu.up_f32(&[0.0; 3 * GROUPS * 2]);
    let stats = Tensor::new(stats, (3 * GROUPS * 2) as u32, 1, Dtype::F32);
    let xt = Tensor::new(x, rows as u32, CHANNELS as u32, Dtype::Bf16);
    for windows in [
        vec![((0, rows), (0, 3))],
        vec![((0, 6), (0, 1)), ((6, rows - 6), (1, 2))],
    ] {
        let landed = gpu.zeros(rows * CHANNELS);
        let y = Tensor::new(landed, rows as u32, CHANNELS as u32, Dtype::Bf16);
        for &((row0, held), (clip0, clips)) in &windows {
            let span = |row0: usize, rows: usize| RowSpan {
                row0: row0 as u32,
                rows: rows as u32,
            };
            let (window, clips) = (span(row0, held), span(clip0, clips));
            gpu.run(|c| {
                group_norm::group_norm(
                    c,
                    xt,
                    grid,
                    GROUPS as u32,
                    weight,
                    bias,
                    EPS,
                    false,
                    partials,
                    stats,
                    y,
                    row0 as u32,
                    window,
                    clips,
                )
            });
        }
        let what = format!("group norm, windows {}", windows.len());
        close(&gpu.down(landed, rows * CHANNELS), &want, &what);
    }
}

/// Rows `first` on, `rows` of them, of a plane bound whole.
fn from(of: Tensor, first: usize, rows: usize) -> Placed {
    let own = Tensor::new(of.buf, rows as u32, of.width, of.dtype);
    (own, first as u32 * of.width).into()
}

/// The fire's clips in one window, and one clip then the other two:
/// `(clip, clips, row, rows)`, row 0 and 1 no clip's.
fn cuts() -> [Vec<[usize; 4]>; 2] {
    let rows: usize = 2 + CLIPS.map(voxels).iter().sum::<usize>();
    let first = 2 + voxels(CLIPS[0]);
    [
        vec![[0, 3, 0, rows]],
        vec![[0, 1, 0, first], [1, 2, first, rows - first]],
    ]
}

/// The table of [`cuts`]' clips.
fn boxes(gpu: &mut Gpu) -> Tensor {
    let one = 2 + voxels(CLIPS[0]);
    table(gpu, [2, one, one + voxels(CLIPS[1])])
}

/// A convolution a strip a channel, one of odd rows and a tiled one land in
/// two windows, bit for bit, what they land in one, and so does the table
/// they read.
#[test]
fn a_convolution_lands_in_windows_what_it_lands_whole() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let grid = boxes(&mut gpu);
    let rows = cuts()[0][0][3];
    for (c_in, c_out) in [(6usize, 6usize), (6, 5), (16, 32), (16, 6)] {
        let t = |b: u32, w: usize| Tensor::new(b, rows as u32, w as u32, Dtype::Bf16);
        let x = t(gpu.up(&noise(91, rows * c_in)).0, c_in);
        let taps = 9 * c_in;
        let w = gpu.up(&noise(92, c_out * taps)).0;
        let w = Tensor::new(w, c_out as u32, taps as u32, Dtype::Bf16);
        let shape = Conv3d {
            k: [1, 3, 3],
            stride: [1; 3],
            pad: [0, 1, 1],
            pad_back: [0, 1, 1],
            causal_t: false,
            pad_mode: [PadMode::Zero; 3],
            dilation: [1; 3],
            depthwise: false,
        };
        let same = rule::GridRule::Conv {
            k: shape.k,
            stride: shape.stride,
            pad: shape.pad,
            pad_back: shape.pad_back,
            causal_t: false,
        };
        // (whole words)
        let values = (rows * c_out).next_multiple_of(2);
        let landed = cuts().map(|windows| {
            let y = t(gpu.zeros(values), c_out);
            let to = Tensor::new(gpu.up_i32(&[-1; 12]), 3, 4, Dtype::I32);
            for [clip, clips, row, held] in windows {
                let (own, land) = (from(grid, clip, clips), from(to, clip, clips));
                // (the first window's first clip lies behind two rows of none)
                let first = if clip == 0 { 2 } else { row as u32 };
                gpu.run(|c| rule::derive_grid(c, own, same, land, first));
                let (x, y) = (from(x, row, held), from(y, row, held));
                let bases = [row as u32; 2];
                gpu.run(|c| conv3d::conv3d(c, x, own, w, None, shape, land, y, bases, None));
            }
            (gpu.down(y.buf, values), gpu.down_u32(to.buf, 12))
        });
        let what = format!("{c_in} channels into {c_out}");
        assert!(
            landed[0].0[2 * c_out..].iter().any(|v| *v != 0.0),
            "{what}: nothing landed"
        );
        assert_eq!(landed[0].1, gpu.down_u32(grid.buf, 12), "{what}: its table");
        assert_eq!(landed[0], landed[1], "{what}");
    }
}

/// A clip's attention over its voxels, and pictures' bytes, likewise.
#[test]
fn voxels_and_pixels_land_in_windows_what_they_land_whole() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const C: usize = 6;
    let grid = boxes(&mut gpu);
    let rows = cuts()[0][0][3];
    let t = |b: u32, w: usize, d: Dtype| Tensor::new(b, rows as u32, w as u32, d);
    let [q, k, v] = [93, 94, 95].map(|seed| t(gpu.up(&noise(seed, rows * C)).0, C, Dtype::Bf16));
    const PATCH: usize = 2;
    let wide = 3 * PATCH * PATCH;
    let bytes: Vec<u32> = (0..(rows * wide / 4) as u32)
        .map(|i| i.wrapping_mul(0x9e37_79b9))
        .collect();
    let picture = t(gpu.up_u32(&bytes), wide, Dtype::U8);
    let landed = cuts().map(|windows| {
        let (o, y) = (gpu.zeros(rows * C), gpu.zeros(rows * wide));
        for [clip, clips, row, held] in windows {
            let own = |of: Tensor| from(of, row, held);
            gpu.run(|c| {
                voxel::attention(
                    c,
                    own(q),
                    own(k),
                    own(v),
                    from(grid, clip, clips),
                    VoxelSegment::Clip,
                    0.5,
                    own(t(o, C, Dtype::Bf16)),
                    row as u32,
                )
            });
            let (mean, std) = ([0.5, 0.4, 0.3], [0.2, 0.3, 0.4]);
            let y = own(t(y, wide, Dtype::Bf16));
            gpu.run(|c| pixels::pixels(c, own(picture), PATCH as u32, mean, std, true, 1, y));
        }
        [gpu.down(o, rows * C), gpu.down(y, rows * wide)]
    });
    for of in &landed[0] {
        assert!(of.iter().any(|v| *v != 0.0), "nothing landed");
    }
    assert_eq!(landed[0], landed[1]);
}
