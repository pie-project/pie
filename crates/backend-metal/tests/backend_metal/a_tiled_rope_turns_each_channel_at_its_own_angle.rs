#![cfg(target_vendor = "apple")]

//! `elemwise.rope_axes` in the `interleaved_tiled` form on Metal, in place:
//! V-JEPA 2's encoder head (three axes of 20 channels of a 64-wide head),
//! each channel `k` of an axis turning with its neighbour `k ^ 1` at the
//! frequency of `k mod 10`, the four channels past them untouched.

use crate::common::{bf16_bytes, bf16_floats, bf16_round};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::elemwise::rope_axes::{RopeForm, rope_axes};
use poem_ir::Dtype;

#[test]
fn a_tiled_rope_turns_each_channel_at_its_own_angle() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let (handles, pipelines) = (Handles::new(), Pipelines::new());
    let (rows, heads, head, block) = (5usize, 2usize, 64usize, 20usize);
    let width = heads * head;
    let x: Vec<f32> = (0..rows * width)
        .map(|at| bf16_round((at as f32 * 0.7).sin()))
        .collect();
    let pos: Vec<f32> = (0..rows * 3).map(|at| (at * 7 % 16) as f32).collect();

    let mut x_b = Buffer::zeroed(&device, (x.len() * 2) as u64).expect("x");
    x_b.write(0, &bf16_bytes(&x)).expect("write x");
    let mut p_b = Buffer::zeroed(&device, (pos.len() * 4) as u64).expect("positions");
    let bytes: Vec<u8> = pos.iter().flat_map(|p| p.to_le_bytes()).collect();
    p_b.write(0, &bytes).expect("write positions");
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");
    let (hx, hp) = (bind(&x_b), bind(&p_b));
    let xt = Tensor::new(hx, rows as u32, width as u32, Dtype::Bf16);
    let pt = Tensor::new(hp, rows as u32, 3, Dtype::F32);
    {
        let frame = device.frame().expect("a frame");
        let sink = Sink::new(&device, &frame, &pipelines, &handles);
        let (dims, form) = ([20, 20, 20, 0], RopeForm::InterleavedTiled);
        rope_axes(&sink, xt, pt, dims, [1.0e4; 4], form, 60, 64, xt).expect("the launch");
        frame.commit().expect("the commit");
    }
    let got = bf16_floats(&handles.read(hx, (x.len() * 2) as u64).expect("read x"));

    for (at, got) in got.iter().enumerate() {
        let (row, c) = (at / width, at % head);
        let (axis, k) = (c / block, c % block);
        let want = if axis == 3 {
            x[at]
        } else {
            let freq = 1.0e4f32.powf(-2.0 * (k % (block / 2)) as f32 / block as f32);
            let (sin, cos) = (pos[row * 3 + axis] * freq).sin_cos();
            let other = if k % 2 == 0 { -x[at + 1] } else { x[at - 1] };
            x[at] * cos + other * sin
        };
        assert!((got - want).abs() < 8e-3, "[{at}] = {got}, want {want}");
    }
}
