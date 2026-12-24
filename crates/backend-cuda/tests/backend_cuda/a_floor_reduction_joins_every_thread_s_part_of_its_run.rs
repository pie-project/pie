#![cfg(all(feature = "device", feature = "cuda"))]

//! A floor reduction deals each output's run to as many threads as it fills
//! and joins their parts: over a row, a head or a stride, whatever the
//! run's length leaves of a thread's turn, a sum is the run's within
//! rounding and a peak is its own element, of the rows the staged window
//! names alone. A row of infinities peaks at one.

use backend_cuda::floor::{Staged, dispatch_reduce};
use backend_cuda::kernels_cuda::Tensor;
use poem::Dtype;
use poem_ir::{ReduceAxis, ReduceOp};

const ROWS: usize = 9;
/// The outputs of a row reduced by heads or strides.
const OUTS: usize = 6;

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn a_floor_reduction_joins_every_thread_s_part_of_its_run() {
    if !crate::common::require_device() {
        return;
    }
    let device = backend_cuda::device::Context::bind(0, None).expect("bind cuda device 0");
    let poison = f32::from_bits(0x7fc0_dead);
    let (rows, first) = (5usize, 3usize);
    let mut win = backend_cuda::device::Buffer::zeroed(16).expect("win");
    let words = [rows as u32, first as u32, 1, 1];
    let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    win.write(0, &raw).expect("upload window");
    let staged = Staged {
        win: win.ptr(),
        follows: Staged::RESULT | 0b1,
        fan: 1,
    };

    // One thread, a warp, two, four, and the block, none dividing the run.
    for run in [7usize, 45, 100, 201, 1003] {
        for axis in [
            ReduceAxis::Row,
            ReduceAxis::Head(run as u32),
            ReduceAxis::Stride(OUTS as u32),
        ] {
            let outs = if axis == ReduceAxis::Row { 1 } else { OUTS };
            let width = run * outs;
            let x: Vec<f32> = (0..ROWS * width)
                .map(|i| match i / width {
                    4 => f32::NEG_INFINITY,
                    5 => f32::INFINITY,
                    _ => ((i * 7919) % 2003) as f32 / 1001.0 - 0.9,
                })
                .collect();
            let mut d_x = backend_cuda::device::Buffer::zeroed(x.len() * 4).expect("x");
            d_x.write(0, &bytes(&x)).expect("upload x");
            let mut d_y = backend_cuda::device::Buffer::zeroed(ROWS * outs * 4).expect("y");
            for op in [ReduceOp::Sum, ReduceOp::Max, ReduceOp::Min] {
                d_y.write(0, &bytes(&vec![poison; ROWS * outs]))
                    .expect("poison y");
                dispatch_reduce(
                    device.ctx(),
                    Tensor::new(d_x.ptr(), ROWS as u32, width as u32, Dtype::F32),
                    Tensor::new(d_y.ptr(), ROWS as u32, outs as u32, Dtype::F32),
                    op,
                    axis,
                    staged,
                )
                .expect("the reduction launches");
                device.synchronize().expect("sync");
                let mut raw = vec![0u8; ROWS * outs * 4];
                d_y.read(0, &mut raw).expect("read y");
                for (i, &got) in raw.as_chunks::<4>().0.iter().enumerate() {
                    let (got, r, out) = (f32::from_le_bytes(got), i / outs, i % outs);
                    let at = format!("{op:?} over {axis:?} of {width}, row {r} output {out}");
                    if !(first..first + rows).contains(&r) {
                        assert_eq!(got.to_bits(), poison.to_bits(), "{at}: not the window's");
                        continue;
                    }
                    let read = (0..run).map(|k| {
                        let c = match axis {
                            ReduceAxis::Stride(_) => k * outs + out,
                            _ => out * run + k,
                        };
                        x[r * width + c]
                    });
                    match op {
                        ReduceOp::Max => {
                            assert_eq!(got, read.fold(f32::NEG_INFINITY, f32::max), "{at}")
                        }
                        ReduceOp::Min => {
                            assert_eq!(got, read.fold(f32::INFINITY, f32::min), "{at}")
                        }
                        ReduceOp::Sum => {
                            let sum: f64 = read.clone().map(f64::from).sum();
                            let size: f64 = read.map(|v| f64::from(v.abs())).sum();
                            assert!(
                                f64::from(got) == sum
                                    || (f64::from(got) - sum).abs() <= 1e-6 * size
                                        && size.is_finite(),
                                "{at}: {got} vs {sum}"
                            );
                        }
                    }
                }
            }
        }
    }
}
