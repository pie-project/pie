//! `gather.segment_pool` on the first device against the host: each lane's
//! first row, last row and mean, of bf16 and of f32 rows, 1 and 6 wide, a
//! lane of no rows among them, the bounds a window's (rows of the fire
//! past its first lanes') and its seats' packed out of order.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::gather::rows::segment_pool;
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, noise};

const ROWS: usize = 9;

#[test]
fn a_lanes_rows_pool_to_its_first_last_or_mean() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    // The window's lanes: rows 6..9, none, 2..6 of the fire.
    let seats = [[6i32, 9], [9, 9], [2, 6]];
    let lanes = seats.len();
    let bounds = Tensor::new(
        gpu.up_i32(seats.as_flattened()),
        lanes as u32,
        2,
        Dtype::I32,
    );
    for width in [1usize, 6] {
        let values = noise(width as u64, ROWS * width);
        let (bf, rounded) = gpu.up(&values);
        let f = gpu.up_f32(&values);
        for (dtype, buf, held) in [(Dtype::Bf16, bf, &rounded), (Dtype::F32, f, &values)] {
            for pooling in 0u32..3 {
                let mut want = vec![0.0f64; lanes * width];
                for lane in 0..lanes {
                    let [lo, hi] = seats[lane].map(|row| row as usize);
                    if hi == lo {
                        continue;
                    }
                    let (a, b) = match pooling {
                        0 => (lo, lo + 1),
                        1 => (hi - 1, hi),
                        _ => (lo, hi),
                    };
                    for c in 0..width {
                        let sum: f64 = (a..b).map(|r| f64::from(held[r * width + c])).sum();
                        want[lane * width + c] = sum / (b - a) as f64;
                    }
                }
                let y = gpu.up_f32(&vec![7.0; lanes * width]);
                gpu.run(|c| {
                    segment_pool(
                        c,
                        Tensor::new(buf, ROWS as u32, width as u32, dtype),
                        bounds,
                        pooling,
                        Tensor::new(y, lanes as u32, width as u32, Dtype::F32),
                        backend_gpu::kernels_slang::ssm::RowSpan {
                            row0: 0,
                            rows: lanes as u32,
                        },
                    )
                });
                close(
                    &gpu.down_f32(y, lanes * width),
                    &want,
                    &format!("pooling {pooling} of {dtype:?}, {width} wide"),
                );
            }
        }
    }
}
