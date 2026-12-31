#![cfg(all(feature = "device", feature = "cuda"))]

//! `elemwise.rope` by a grid's blocks (`rope_mrope_blocked` of
//! `kernels/cuda/elemwise/rope.cu`) against the host reference: each section
//! of a head's pairs turns by its own axis at a ladder of its own, a pair
//! half the turned columns apart, the columns past them untouched.

use std::ffi::{CString, c_void};

use crate::common::{bf16, bf16_bits};
use backend_cuda::device::Context;
use backend_cuda::device::alloc::Buffer;
use cudarc::driver::sys as dr;

const ROWS: usize = 5;
/// Query heads, then key heads.
const HEADS: [usize; 2] = [3, 2];
const HEAD: usize = 80;
const THETA: f32 = 1.0e4;

fn upload(bytes: &[u8]) -> Buffer {
    let mut buf = Buffer::zeroed(bytes.len()).expect("a device buffer");
    buf.write(0, bytes).expect("the upload");
    buf
}

#[test]
fn a_blocked_rope_turns_each_section_at_its_own_ladder() {
    if !crate::common::require_device() {
        return;
    }
    let device = Context::bind(0, None).expect("bind GPU 0");
    let (major, minor) = device.capability();
    let file = "cuda/elemwise/rope.cu";
    let src = poem_compiler::kernels::builtin_kernel_source(file).expect("rope.cu embedded");
    let arch = backend_cuda::jit::gpu_arch_flag(major as u32, minor as u32, false);
    let entry = "::pie::elemwise::rope_mrope_blocked<::pie::bf16>";
    let compiled = backend_cuda::jit::compile_nvrtc(file, src, &arch, &[], &[], &[entry])
        .expect("NVRTC compiles rope.cu");
    let name = CString::new(compiled.lowered_names[entry].as_str()).unwrap();
    let mut module: dr::CUmodule = core::ptr::null_mut();
    let mut function: dr::CUfunction = core::ptr::null_mut();
    #[allow(unsafe_code)]
    // SAFETY: `compiled.cubin` is an NVRTC CUBIN for the bound device, and
    // `name` a NUL-terminated name of it.
    unsafe {
        assert_eq!(
            dr::cuModuleLoadData(&raw mut module, compiled.cubin.as_ptr().cast()),
            dr::CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            dr::cuModuleGetFunction(&raw mut function, module, name.as_ptr()),
            dr::CUresult::CUDA_SUCCESS
        );
    }

    // No row but the first at time zero.
    let positions: Vec<i32> = (0..ROWS * 3).map(|at| (at * 7 % 46) as i32).collect();
    let d_at = upload(
        &positions
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    for sections in [[13i32, 13, 13], [0, 12, 28]] {
        let half = sections.iter().sum::<i32>() as usize;
        let planes = HEADS.map(|heads| {
            let held: Vec<f32> = (0..ROWS * heads * HEAD)
                .map(|at| bf16((at * at % 997) as f32 / 498.0 - 1.0))
                .collect();
            let bits = held.iter().flat_map(|v| bf16_bits(*v).to_le_bytes());
            (upload(&bits.collect::<Vec<_>>()), held)
        });
        let (mut q, mut k, mut at) = (planes[0].0.ptr(), planes[1].0.ptr(), d_at.ptr());
        let [mut q_heads, mut k_heads] = HEADS.map(|heads| heads as i32);
        let (mut head, mut turned, mut theta) = (HEAD as i32, 2 * half as i32, THETA);
        let [mut s0, mut s1, mut s2] = sections;
        // (no window: every row turns)
        let mut window: dr::CUdeviceptr = 0;
        let mut args: [*mut c_void; 12] = [
            (&raw mut q).cast(),
            (&raw mut k).cast(),
            (&raw mut at).cast(),
            (&raw mut q_heads).cast(),
            (&raw mut k_heads).cast(),
            (&raw mut head).cast(),
            (&raw mut turned).cast(),
            (&raw mut theta).cast(),
            (&raw mut s0).cast(),
            (&raw mut s1).cast(),
            (&raw mut s2).cast(),
            (&raw mut window).cast(),
        ];
        let cfg = dr::CUlaunchConfig {
            gridDimX: ROWS as u32,
            gridDimY: 1,
            gridDimZ: 1,
            blockDimX: 256,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: 0,
            hStream: device.stream().cast(),
            attrs: core::ptr::null_mut(),
            numAttrs: 0,
        };
        #[allow(unsafe_code)]
        // SAFETY: the function is the module's and `args` match its parameters.
        unsafe {
            assert_eq!(
                dr::cuLaunchKernelEx(
                    &raw const cfg,
                    function,
                    args.as_mut_ptr(),
                    core::ptr::null_mut()
                ),
                dr::CUresult::CUDA_SUCCESS
            );
        }
        device.synchronize().expect("the launch completes");

        for ((plane, held), heads) in planes.iter().zip(HEADS) {
            let mut want = held.clone();
            for (n, head) in want.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
                let mut pair = 0;
                for (axis, &s) in sections.iter().enumerate() {
                    for j in 0..s {
                        let by = positions[3 * (n / heads) + axis] as f32
                            * THETA.powf(-(j as f32) / s as f32);
                        let (a, b) = (head[pair], head[pair + half]);
                        head[pair] = a * by.cos() - b * by.sin();
                        head[pair + half] = b * by.cos() + a * by.sin();
                        pair += 1;
                    }
                }
            }
            let mut raw = vec![0u8; held.len() * 2];
            plane.read(0, &mut raw).expect("the readback");
            for (i, (bits, want)) in raw.as_chunks::<2>().0.iter().zip(&want).enumerate() {
                let got = f32::from_bits(u32::from(u16::from_le_bytes(*bits)) << 16);
                assert!(
                    (got - want).abs() <= 1e-2,
                    "{sections:?} [{i}]: {got}, want {want}"
                );
            }
        }
    }
}
