mod argmax;
pub mod markov_walk;
pub mod selector_walk;
pub mod topk;

use backend_gpu::kernels_slang::Tensor;
use poem_ir::Dtype;

use crate::gpu::{Gpu, widen};

/// What a plane holds ahead of a window's rows and past them.
const GUARD: f32 = -7.0;

/// `v` as the rows from value `ahead` of a longer plane of `dtype`, guards
/// on both sides: the whole plane's handle, the window as a kernel binds it
/// with the half it starts at, and `v` as the device holds it.
fn windowed(
    gpu: &mut Gpu,
    v: &[f32],
    width: usize,
    ahead: usize,
    dtype: Dtype,
) -> (u32, (Tensor, u32), Vec<f32>) {
    let guards = vec![GUARD; ahead];
    let plane = [&guards[..], v, &[GUARD; 4]].concat();
    let rows = (v.len() / width) as u32;
    let (whole, held, bound, skip) = if dtype == Dtype::F32 {
        let whole = gpu.up_f32(&plane);
        (whole, plane, gpu.window(whole, 2 * ahead, 2 * v.len()), 0)
    } else {
        let (whole, held) = gpu.up(&plane);
        let skip = ahead % 2;
        let bound = gpu.window(whole, ahead - skip, v.len() + skip);
        (whole, held, bound, skip)
    };
    let held = held[ahead..ahead + v.len()].to_vec();
    let bound = Tensor::new(bound, rows, width as u32, dtype);
    (whole, (bound, skip as u32), held)
}

/// `n` values of a plane of `dtype`.
fn read(gpu: &Gpu, plane: u32, n: usize, dtype: Dtype) -> Vec<f32> {
    if dtype == Dtype::F32 {
        gpu.down_f32(plane, n)
    } else {
        gpu.down(plane, n)
    }
}

fn read_i32(gpu: &Gpu, plane: u32, n: usize) -> Vec<i32> {
    gpu.down_u32(plane, n)
        .into_iter()
        .map(u32::cast_signed)
        .collect()
}

/// `v` as bf16 holds it.
fn rounded(v: f32) -> f32 {
    widen(crate::gpu::bf16(v))
}
