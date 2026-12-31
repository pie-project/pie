//! `gather.pixels` against the host's arithmetic, in bf16 and in f32, in both
//! orders and with the frame repeated: a window of the patches behind
//! another's, over planes bound whole.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::gather::pixels;
use backend_gpu::kernels_slang::tensor::Placed;
use poem_ir::Dtype;

use crate::gpu::Gpu;

const SIDE: usize = 4;
const RGB: usize = 3 * SIDE * SIDE;
/// The patches before the window, and its own.
const BEHIND: usize = 5;
const ROWS: usize = 9;
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.2613026, 0.2757771];

#[test]
fn a_window_s_pixels_land_as_the_host_normalizes_them() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    for (chw, frames) in [(true, 1), (true, 2), (false, 1), (false, 2)] {
        for dtype in [Dtype::Bf16, Dtype::F32] {
            lands(&mut gpu, chw, frames, dtype);
        }
    }
}

fn lands(gpu: &mut Gpu, chw: bool, frames: usize, dtype: Dtype) {
    let wide = frames * RGB;
    let bytes: Vec<u8> = (0..(BEHIND + ROWS) * RGB)
        .map(|i| (i * 37 % 251) as u8)
        .collect();
    let words: Vec<i32> = (bytes.as_chunks::<4>().0.iter())
        .map(|b| i32::from_le_bytes(*b))
        .collect();
    let x = gpu.up_i32(&words);
    let all = (BEHIND + ROWS) * wide;
    let f32s = dtype == Dtype::F32;
    let y = gpu.up_f32(&vec![0.0; if f32s { all } else { all / 2 }]);
    let window = |b: u32, w: usize, d: Dtype| -> Placed {
        let rows = Tensor::new(b, ROWS as u32, w as u32, d);
        (rows, (BEHIND * w) as u32).into()
    };
    gpu.run(|c| {
        pixels::pixels(
            c,
            window(x, RGB, Dtype::U8),
            SIDE as u32,
            MEAN,
            STD,
            chw,
            frames as u32,
            window(y, wide, dtype),
        )
    });
    let got: Vec<f32> = if f32s {
        gpu.down_f32(y, all)
    } else {
        (gpu.down_u32(y, all / 2).iter())
            .flat_map(|word| [word << 16, word & 0xffff_0000])
            .map(f32::from_bits)
            .collect()
    };
    let near = if f32s { 1e-6 } else { 1.0 / 64.0 };
    for (at, &got) in got.iter().enumerate() {
        let (row, col) = (at / wide, at % wide);
        let want = if row < BEHIND {
            0.0
        } else {
            let (channel, pixel) = if chw {
                (col / (frames * SIDE * SIDE), col % (SIDE * SIDE))
            } else {
                (col % 3, col % RGB / 3)
            };
            let byte = bytes[row * RGB + 3 * pixel + channel];
            (f32::from(byte) / 255.0 - MEAN[channel]) / STD[channel]
        };
        assert!(
            (got - want).abs() <= near,
            "{dtype:?}, chw {chw}, {frames} frames, row {row}, column {col}: {got}, not {want}"
        );
    }
}
