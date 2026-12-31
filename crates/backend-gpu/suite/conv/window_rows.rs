//! A window's token cells, and a convolution of odd rows, over planes and a
//! clip table bound whole, the window starting past the fire's first row and
//! its first clip.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::conv::conv3d::{self, Conv3d};
use backend_gpu::kernels_slang::conv::rule;
use backend_gpu::kernels_slang::ssm::RowSpan;
use backend_gpu::kernels_slang::tensor::Placed;
use poem_ir::{Dtype, PadMode};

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
