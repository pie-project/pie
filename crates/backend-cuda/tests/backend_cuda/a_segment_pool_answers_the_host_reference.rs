#![cfg(all(feature = "device", feature = "cuda"))]

//! `gather.segment_pool`'s kernel (`kernels/cuda/gather/rows.cu`, launched by
//! `kernels/cuda/gather/gather.poem`) against the host reference: each lane's
//! rows of a fire pooled to one f32 row, its first, its last or their mean,
//! zeros for a lane of none, over bf16 and f32 rows, the seats packed out of
//! order.

use std::ffi::{CString, c_void};

use backend_cuda::device::Context;
use backend_cuda::device::alloc::Buffer;
use cudarc::driver::sys as dr;
use poem_ir::KernelImpl;

const WIDTH: usize = 300;
/// Lane row counts: an empty lane between two, and one of a single row.
const LANES: [usize; 4] = [3, 0, 1, 6];

fn bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
}

fn upload(bytes: &[u8]) -> Buffer {
    let mut buf = Buffer::zeroed(bytes.len().max(4)).expect("a device buffer");
    buf.write(0, bytes).expect("the upload");
    buf
}

fn reference(x: &[f32], seats: &[[i32; 2]], pooling: i32) -> Vec<f32> {
    let mut out = vec![0f32; seats.len() * WIDTH];
    for (l, o) in out.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        let [lo, hi] = seats[l].map(|row| row as usize);
        if hi <= lo {
            continue;
        }
        let row = |r: usize| &x[r * WIDTH..(r + 1) * WIDTH];
        match pooling {
            0 => o.copy_from_slice(row(lo)),
            1 => o.copy_from_slice(row(hi - 1)),
            _ => {
                for (c, o) in o.iter_mut().enumerate() {
                    let sum: f32 = (lo..hi).map(|r| row(r)[c]).sum();
                    *o = sum / (hi - lo) as f32;
                }
            }
        }
    }
    out
}

#[test]
fn a_segment_pool_answers_the_host_reference() {
    let specs = poem_compiler::kernels::builtin_specs("cuda");
    let spec = specs
        .iter()
        .find(|s| s.symbol == "gather.segment_pool")
        .expect("the CUDA catalog carries `gather.segment_pool`");
    assert!(matches!(spec.impl_, KernelImpl::PoemConfigure(_)));
    if !crate::common::require_device() {
        return;
    }

    let device = Context::bind(0, None).expect("bind GPU 0");
    let (major, minor) = device.capability();
    let stream = device.stream();
    let src = poem_compiler::kernels::builtin_kernel_source("cuda/gather/rows.cu")
        .expect("cuda/gather/rows.cu embedded");
    let arch = backend_cuda::jit::gpu_arch_flag(major as u32, minor as u32, false);
    let entries = [
        "::pie::gather::segment_pool<::pie::bf16>",
        "::pie::gather::segment_pool<float>",
    ];
    let compiled =
        backend_cuda::jit::compile_nvrtc("cuda/gather/rows.cu", src, &arch, &[], &[], &entries)
            .expect("NVRTC compiles rows.cu");
    let mut module: dr::CUmodule = core::ptr::null_mut();
    #[allow(unsafe_code)]
    // SAFETY: `compiled.cubin` is an NVRTC CUBIN for the bound device.
    unsafe {
        assert_eq!(
            dr::cuModuleLoadData(&raw mut module, compiled.cubin.as_ptr().cast()),
            dr::CUresult::CUDA_SUCCESS
        );
    }
    let function = |name: &str| {
        let lowered = compiled
            .lowered_names
            .get(name)
            .map_or(name, String::as_str);
        let name = CString::new(lowered).unwrap();
        let mut f: dr::CUfunction = core::ptr::null_mut();
        #[allow(unsafe_code)]
        // SAFETY: `module` is live and `name` NUL-terminated.
        unsafe {
            assert_eq!(
                dr::cuModuleGetFunction(&raw mut f, module, name.as_ptr()),
                dr::CUresult::CUDA_SUCCESS
            );
        }
        f
    };

    let rows: usize = LANES.iter().sum();
    // The seats' rows packed last seat first.
    let mut end = rows as i32;
    let seats = LANES.map(|n| {
        end -= n as i32;
        [end, end + n as i32]
    });
    // bf16-exact values, so the bf16 and f32 kernels pool the same numbers.
    let x: Vec<f32> = (0..rows * WIDTH)
        .map(|i| {
            let v = ((i as u32).wrapping_mul(2_654_435_761) >> 20) as f32 / 4096.0 - 0.5;
            f32::from_bits(u32::from(bf16_bits(v)) << 16)
        })
        .collect();
    let d_bounds = upload(
        &(seats.iter().flatten())
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let lanes = LANES.len();
    for (entry, bytes) in [
        (
            entries[0],
            x.iter()
                .flat_map(|v| bf16_bits(*v).to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
        (entries[1], x.iter().flat_map(|v| v.to_le_bytes()).collect()),
    ] {
        let d_x = upload(&bytes);
        for pooling in 0..3i32 {
            let d_y = upload(&vec![0xffu8; lanes * WIDTH * 4]);
            let (mut px, mut pc, mut py) = (d_x.ptr(), d_bounds.ptr(), d_y.ptr());
            let (mut width, mut x_rows, mut stated, mut mode) =
                (WIDTH as i32, rows as i32, seats.len() as i32, pooling);
            let mut args: [*mut c_void; 7] = [
                (&raw mut px).cast(),
                (&raw mut pc).cast(),
                (&raw mut py).cast(),
                (&raw mut width).cast(),
                (&raw mut x_rows).cast(),
                (&raw mut stated).cast(),
                (&raw mut mode).cast(),
            ];
            let cfg = dr::CUlaunchConfig {
                gridDimX: lanes as u32,
                gridDimY: 1,
                gridDimZ: 1,
                blockDimX: 128,
                blockDimY: 1,
                blockDimZ: 1,
                sharedMemBytes: 0,
                hStream: stream.cast(),
                attrs: core::ptr::null_mut(),
                numAttrs: 0,
            };
            #[allow(unsafe_code)]
            // SAFETY: the function is the module's and `args` match its parameters.
            unsafe {
                assert_eq!(
                    dr::cuLaunchKernelEx(
                        &raw const cfg,
                        function(entry),
                        args.as_mut_ptr(),
                        core::ptr::null_mut()
                    ),
                    dr::CUresult::CUDA_SUCCESS
                );
            }
            device.synchronize().expect("the launch completes");
            let mut raw = vec![0u8; lanes * WIDTH * 4];
            d_y.read(0, &mut raw).expect("the readback");
            let got: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| f32::from_le_bytes(*w))
                .collect();
            let want = reference(&x, &seats, pooling);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-5,
                    "{entry} pooling {pooling}: lane {} column {}: {g} against {w}",
                    i / WIDTH,
                    i % WIDTH
                );
            }
        }
    }
}
