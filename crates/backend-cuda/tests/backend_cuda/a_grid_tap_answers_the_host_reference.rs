#![cfg(all(feature = "device", feature = "cuda"))]

//! `gather.grid_taps`'s kernel (`kernels/cuda/gather/pixels.cu`, launched by
//! `kernels/cuda/gather/gather.poem`) against the host reference, each kind
//! over stills smaller and larger than the table: corners (the grid
//! stretched corner to corner), axes (a unit tap a coordinate) and centres
//! (sampled at each patch's centre, a tap off the table weighing nothing or
//! reading its edge).

use std::ffi::{CString, c_void};

use backend_cuda::device::Context;
use backend_cuda::device::alloc::Buffer;
use cudarc::driver::sys as dr;
use poem_ir::{KernelImpl, TapKind};

const SIDE: i32 = 32;
/// Each still's `(rows, cols)` of patches: one patch, small, and past the table.
const GRIDS: [(i32, i32); 4] = [(1, 1), (3, 5), (40, 24), (32, 32)];

fn upload(bytes: &[u8]) -> Buffer {
    let mut buf = Buffer::zeroed(bytes.len().max(4)).expect("a device buffer");
    buf.write(0, bytes).expect("the upload");
    buf
}

fn bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// An axis's two taps and weights, as Transformers' interpolation helper
/// computes them.
fn axis(index: i32, size: i32, kind: TapKind) -> ([i32; 2], [f32; 2]) {
    let src = if kind != TapKind::Corners {
        (index as f32 + 0.5) * SIDE as f32 / size as f32 - 0.5
    } else {
        index as f32 * (SIDE - 1) as f32 / (size - 1).max(1) as f32
    };
    let floor = src.floor();
    let (mut taps, mut weights) = ([0; 2], [0f32; 2]);
    for t in 0..2 {
        let raw = floor as i32 + t as i32;
        taps[t] = raw.clamp(0, SIDE - 1);
        weights[t] = (1.0 - (src - floor - t as f32).abs()).max(0.0);
        if kind == TapKind::CentresZeros && !(0..SIDE).contains(&raw) {
            weights[t] = 0.0;
        }
    }
    (taps, weights)
}

fn reference(kind: TapKind, row: i32, col: i32, rows: i32, cols: i32) -> (Vec<i32>, Vec<f32>) {
    if kind == TapKind::Axes {
        return (
            vec![col.min(SIDE - 1), SIDE + row.min(SIDE - 1)],
            vec![1.0, 1.0],
        );
    }
    let (h, hw) = axis(row, rows, kind);
    let (w, ww) = axis(col, cols, kind);
    let (mut ids, mut weights) = (Vec::new(), Vec::new());
    for a in 0..2 {
        for b in 0..2 {
            ids.push(h[a] * SIDE + w[b]);
            weights.push(hw[a] * ww[b]);
        }
    }
    (ids, weights)
}

#[test]
fn a_grid_tap_answers_the_host_reference() {
    let specs = poem_compiler::kernels::builtin_specs("cuda");
    let spec = specs
        .iter()
        .find(|s| s.symbol == "gather.grid_taps")
        .expect("the CUDA catalog carries `gather.grid_taps`");
    assert!(matches!(spec.impl_, KernelImpl::PoemConfigure(_)));
    if !crate::common::require_device() {
        return;
    }

    let device = Context::bind(0, None).expect("bind GPU 0");
    let (major, minor) = device.capability();
    let stream = device.stream();
    let src = poem_compiler::kernels::builtin_kernel_source("cuda/gather/pixels.cu")
        .expect("cuda/gather/pixels.cu embedded");
    let arch = backend_cuda::jit::gpu_arch_flag(major as u32, minor as u32, false);
    let entry = "::pie::gather::grid_taps";
    let compiled =
        backend_cuda::jit::compile_nvrtc("cuda/gather/pixels.cu", src, &arch, &[], &[], &[entry])
            .expect("NVRTC compiles pixels.cu");
    let mut module: dr::CUmodule = core::ptr::null_mut();
    #[allow(unsafe_code)]
    // SAFETY: `compiled.cubin` is an NVRTC CUBIN for the bound device.
    unsafe {
        assert_eq!(
            dr::cuModuleLoadData(&raw mut module, compiled.cubin.as_ptr().cast()),
            dr::CUresult::CUDA_SUCCESS
        );
    }
    let lowered = compiled
        .lowered_names
        .get(entry)
        .map_or(entry, String::as_str);
    let name = CString::new(lowered).unwrap();
    let mut function: dr::CUfunction = core::ptr::null_mut();
    #[allow(unsafe_code)]
    // SAFETY: `module` is live and `name` NUL-terminated.
    unsafe {
        assert_eq!(
            dr::cuModuleGetFunction(&raw mut function, module, name.as_ptr()),
            dr::CUresult::CUDA_SUCCESS
        );
    }

    // Each still's patches row by row, `(t, row, col)`, after the last's, the
    // first's behind 700 of the fire's that the kernel is not bound.
    let (mut positions, mut grids, mut segments, mut owner) = (vec![], vec![], vec![700], vec![]);
    for (i, &(rows, cols)) in GRIDS.iter().enumerate() {
        grids.extend([1, rows, cols]);
        for r in 0..rows {
            for c in 0..cols {
                positions.extend([0, r, c]);
                owner.push(i);
            }
        }
        segments.push(segments.last().unwrap() + rows * cols);
    }
    let patches = owner.len();
    let (d_pos, d_grids, d_segs) = (
        upload(&bytes(&positions)),
        upload(&bytes(&grids)),
        upload(&bytes(&segments)),
    );

    for kind in [
        TapKind::Corners,
        TapKind::Axes,
        TapKind::CentresZeros,
        TapKind::CentresEdge,
    ] {
        let taps = kind.taps() as usize;
        let d_ids = upload(&vec![0xffu8; patches * taps * 4]);
        let d_w = upload(&vec![0xffu8; patches * taps * 4]);
        let (mut pp, mut pg, mut ps, mut pi, mut pw) = (
            d_pos.ptr(),
            d_grids.ptr(),
            d_segs.ptr(),
            d_ids.ptr(),
            d_w.ptr(),
        );
        let (mut code, mut side, mut images, mut n) =
            (kind.code() as i32, SIDE, GRIDS.len() as i32, patches as i32);
        let mut args: [*mut c_void; 9] = [
            (&raw mut pp).cast(),
            (&raw mut pg).cast(),
            (&raw mut ps).cast(),
            (&raw mut pi).cast(),
            (&raw mut pw).cast(),
            (&raw mut code).cast(),
            (&raw mut side).cast(),
            (&raw mut images).cast(),
            (&raw mut n).cast(),
        ];
        let cfg = dr::CUlaunchConfig {
            gridDimX: patches.div_ceil(256) as u32,
            gridDimY: 1,
            gridDimZ: 1,
            blockDimX: 256,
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
                    function,
                    args.as_mut_ptr(),
                    core::ptr::null_mut()
                ),
                dr::CUresult::CUDA_SUCCESS
            );
        }
        device.synchronize().expect("the launch completes");
        let mut raw = vec![0u8; patches * taps * 4];
        d_ids.read(0, &mut raw).expect("the ids' readback");
        let ids: Vec<i32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        d_w.read(0, &mut raw).expect("the weights' readback");
        let weights: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();

        for p in 0..patches {
            let (rows, cols) = GRIDS[owner[p]];
            let (row, col) = (positions[p * 3 + 1], positions[p * 3 + 2]);
            let (want_ids, want_w) = reference(kind, row, col, rows, cols);
            let at = p * taps..(p + 1) * taps;
            assert_eq!(
                ids[at.clone()],
                want_ids[..],
                "{kind:?} patch ({row}, {col}) of {rows}x{cols}"
            );
            for (g, w) in weights[at].iter().zip(&want_w) {
                assert!(
                    (g - w).abs() <= 1e-6,
                    "{kind:?} patch ({row}, {col}) of {rows}x{cols}: weight {g} against {w}"
                );
            }
        }
    }
}
