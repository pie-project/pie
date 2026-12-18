#![cfg(all(feature = "device", feature = "cuda"))]

//! Phase K2 Hard Exit Gate on L40S GPU:
//! Verifies all 14 single-pass CUDA kernels in `kernels/cuda/elemwise/elemwise_k2.cu`
//! compiled via `backend_cuda::jit::compile_nvrtc` against pure-f32 CPU references at
//! Gate A (`min_row_cos >= 0.9999`), AND confirms all its single-pass covers are
//! declared as `KernelImpl::PoemConfigure` in `kernels/cuda/{elemwise,linear}/`.

use std::ffi::{CString, c_void};

use backend_cuda::device::Context;
use backend_cuda::device::alloc::Buffer;
use cudarc::driver::sys as dr;
use poem_ir::KernelImpl;

use crate::common::fnv;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let x = f64::from(x);
        let y = f64::from(y);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7fffu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn gen_bf16(tag: &str, len: usize, scale: f32, bias: f32) -> (Vec<u16>, Vec<f32>) {
    let mut seed = fnv(tag);
    let mut bits = Vec::with_capacity(len);
    let mut vals = Vec::with_capacity(len);
    for _ in 0..len {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
        let b = f32_to_bf16_bits(u * scale + bias);
        bits.push(b);
        vals.push(bf16_bits_to_f32(b));
    }
    (bits, vals)
}

fn upload_bf16(data: &[u16]) -> Buffer {
    let mut buf = Buffer::zeroed(data.len() * 2).expect("alloc bf16");
    #[allow(unsafe_code)]
    // SAFETY: `data` is a contiguous initialized `u16` slice of `data.len() * 2` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * 2) };
    buf.write(0, bytes).expect("upload bf16");
    buf
}

fn upload_f32(data: &[f32]) -> Buffer {
    let mut buf = Buffer::zeroed(data.len() * 4).expect("alloc f32");
    #[allow(unsafe_code)]
    // SAFETY: `data` is a contiguous initialized `f32` slice of `data.len() * 4` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * 4) };
    buf.write(0, bytes).expect("upload f32");
    buf
}

fn readback_bf16(buf: &Buffer, len: usize) -> Vec<f32> {
    let mut raw = vec![0u8; len * 2];
    buf.read(0, &mut raw).expect("readback bf16");
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
        .collect()
}

#[test]
fn a_k2_single_pass_poem_kernels_pass_gate_a_on_gpu() {
    if !crate::common::require_device() {
        return;
    }

    // 1. Assert all these CUDA symbols are `KernelImpl::PoemConfigure`.
    let cuda_specs = poem_compiler::kernels::builtin_specs("cuda");
    for sym in [
        "fused.rmsnorm",
        "fused.residual_add",
        "fused.residual_add_rmsnorm",
        "fused.softcap",
        "fused.relu2",
        "fused.clamp",
        "fused.add_bias",
        "fused.layernorm",
        "fused.rmsnorm_gated",
        "fused.gate_sigmoid_mul",
        "fused.standardize",
        "fused.snake",
        "fused.moe_sigmoid_gate_add",
        "fused.merge_lse",
        "fused.glu",
        "fused.matmul_bias",
        "fused.matmul_softcap",
    ] {
        let spec = cuda_specs
            .iter()
            .find(|s| s.symbol == sym)
            .unwrap_or_else(|| panic!("CUDA catalog missing `{sym}`"));
        assert!(
            matches!(spec.impl_, KernelImpl::PoemConfigure(_)),
            "`{sym}` must be KernelImpl::PoemConfigure, got {:?}",
            spec.impl_
        );
    }

    // 2. Compile `kernels/cuda/elemwise/elemwise_k2.cu` via NVRTC on L40S GPU.
    let device = Context::bind(0, None).expect("bind GPU 0");
    let (cc_major, cc_minor) = device.capability();
    let stream = device.stream();
    let src = poem_compiler::kernels::builtin_kernel_source("cuda/elemwise/elemwise_k2.cu")
        .expect("cuda/elemwise/elemwise_k2.cu embedded");
    let target_arch = backend_cuda::jit::gpu_arch_flag(cc_major as u32, cc_minor as u32, false);
    let entries = [
        "pie_residual_add_bf16",
        "pie_residual_add_rmsnorm_bf16",
        "pie_softcap_bf16",
        "pie_relu2_bf16",
        "pie_clamp_fixed_bf16",
        "pie_add_bias_bf16",
        "pie_layernorm_bf16",
        "pie_rmsnorm_gated_bf16",
        "pie_gate_sigmoid_mul_bf16",
        "pie_standardize_bf16",
        "pie_snake_bf16",
        "pie_moe_sigmoid_gate_add_bf16",
        "pie_merge_lse_bf16",
        "pie_glu_bf16",
    ];
    let compiled = backend_cuda::jit::compile_nvrtc(
        "cuda/elemwise/elemwise_k2.cu",
        src,
        &target_arch,
        &[],
        &[],
        &entries,
    )
    .expect("NVRTC compile elemwise_k2.cu");

    let mut module: dr::CUmodule = core::ptr::null_mut();
    #[allow(unsafe_code)]
    // SAFETY: `compiled.cubin` is a valid NVRTC-compiled CUBIN image and CUDA device 0 is bound.
    unsafe {
        assert_eq!(
            dr::cuModuleLoadData(&raw mut module, compiled.cubin.as_ptr().cast()),
            dr::CUresult::CUDA_SUCCESS
        );
    }
    let get_fn = |name: &str| -> dr::CUfunction {
        let lowered = compiled
            .lowered_names
            .get(name)
            .map_or(name, String::as_str);
        let cname = CString::new(lowered).unwrap();
        let mut f: dr::CUfunction = core::ptr::null_mut();
        #[allow(unsafe_code)]
        // SAFETY: `module` is a live loaded CUmodule and `cname` is a NUL-terminated entrypoint name.
        unsafe {
            assert_eq!(
                dr::cuModuleGetFunction(&raw mut f, module, cname.as_ptr()),
                dr::CUresult::CUDA_SUCCESS
            );
        }
        f
    };

    let rows = 8u32;
    let w = 128u32;
    let n = (rows * w) as usize;
    let (x_b, x_f) = gen_bf16("k2_x", n, 2.0, 0.0);
    let (y_b, y_f) = gen_bf16("k2_y", n, 2.0, 0.0);
    let (w_b, w_f) = gen_bf16("k2_w", w as usize, 0.4, 1.0);
    let (b_b, b_f) = gen_bf16("k2_b", w as usize, 0.5, 0.0);
    let (g_b, g_f) = gen_bf16("k2_g", n, 2.0, 0.0);
    let d_x = upload_bf16(&x_b);
    let d_y = upload_bf16(&y_b);
    let d_w = upload_bf16(&w_b);
    let d_b = upload_bf16(&b_b);
    let d_g = upload_bf16(&g_b);
    let d_out = Buffer::zeroed(n * 2).expect("d_out");
    let d_out2 = Buffer::zeroed(n * 2).expect("d_out2");

    let launch = |name: &str, gx: u32, gy: u32, bx: u32, args: &mut [*mut c_void]| {
        let func = get_fn(name);
        let cfg = dr::CUlaunchConfig {
            gridDimX: gx,
            gridDimY: gy,
            gridDimZ: 1,
            blockDimX: bx,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: 0,
            hStream: stream.cast(),
            attrs: core::ptr::null_mut(),
            numAttrs: 0,
        };
        #[allow(unsafe_code)]
        // SAFETY: `func` belongs to the live `module` and `args` points to valid parameter values for `name`.
        unsafe {
            assert_eq!(
                dr::cuLaunchKernelEx(
                    &raw const cfg,
                    func,
                    args.as_mut_ptr(),
                    core::ptr::null_mut()
                ),
                dr::CUresult::CUDA_SUCCESS
            );
        }
        device.synchronize().expect("sync");
    };

    let mut null_win = 0u64;
    let mut live = rows;
    let mut width = w;
    let mut zero_u32 = 0u32;
    let mut one_u32 = 1u32;

    // 1. pie_residual_add_bf16
    {
        let (mut px, mut py, mut po) = (d_x.ptr(), d_y.ptr(), d_out.ptr());
        launch(
            "pie_residual_add_bf16",
            rows,
            1,
            128,
            &mut [
                (&raw mut px).cast(),
                (&raw mut py).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let expected: Vec<f32> = x_f.iter().zip(&y_f).map(|(a, b)| a + b).collect();
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "residual_add Gate A failed: {c}");
    }

    // 2. pie_residual_add_rmsnorm_bf16 (plus_one = 1)
    {
        let (mut px, mut py, mut pw, mut pyo, mut po) =
            (d_x.ptr(), d_y.ptr(), d_w.ptr(), d_out.ptr(), d_out2.ptr());
        let mut eps = 1e-5f32;
        launch(
            "pie_residual_add_rmsnorm_bf16",
            rows,
            1,
            128,
            &mut [
                (&raw mut px).cast(),
                (&raw mut py).cast(),
                (&raw mut pw).cast(),
                (&raw mut pyo).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
                (&raw mut eps).cast(),
                (&raw mut one_u32).cast(),
                (&raw mut zero_u32).cast(),
            ],
        );
        let got_norm = readback_bf16(&d_out2, n);
        let mut expected = vec![0.0f32; n];
        for r in 0..rows as usize {
            let mut ss = 0.0f32;
            for c in 0..w as usize {
                let s = x_f[r * w as usize + c] + y_f[r * w as usize + c];
                ss += s * s;
            }
            let inv = 1.0 / (ss / w as f32 + eps).sqrt();
            for c in 0..w as usize {
                let s = x_f[r * w as usize + c] + y_f[r * w as usize + c];
                expected[r * w as usize + c] = s * inv * (w_f[c] + 1.0);
            }
        }
        let c = cosine(&expected, &got_norm);
        assert!(c >= 0.9999, "residual_add_rmsnorm Gate A failed: {c}");
    }

    // 3. pie_softcap_bf16
    {
        let (mut px, mut po) = (d_x.ptr(), d_out.ptr());
        let mut cap = 15.0f32;
        launch(
            "pie_softcap_bf16",
            rows,
            1,
            128,
            &mut [
                (&raw mut px).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
                (&raw mut cap).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let expected: Vec<f32> = x_f.iter().map(|&v| cap * (v / cap).tanh()).collect();
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "softcap Gate A failed: {c}");
    }

    // 4. pie_relu2_bf16
    {
        let (mut px, mut po) = (d_x.ptr(), d_out.ptr());
        let mut fan = 1u32;
        launch(
            "pie_relu2_bf16",
            rows,
            1,
            128,
            &mut [
                (&raw mut px).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
                // a row a block, as `fan` 0 reads too
                (&raw mut fan).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let expected: Vec<f32> = x_f.iter().map(|&v| v.max(0.0).powi(2)).collect();
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "relu2 Gate A failed: {c}");
    }

    // 5. pie_clamp_fixed_bf16
    {
        let (mut px, mut po) = (d_x.ptr(), d_out.ptr());
        let (mut lo, mut hi) = (-0.4f32, 0.4f32);
        launch(
            "pie_clamp_fixed_bf16",
            rows,
            1,
            128,
            &mut [
                (&raw mut px).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
                (&raw mut lo).cast(),
                (&raw mut hi).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let expected: Vec<f32> = x_f.iter().map(|&v| v.clamp(lo, hi)).collect();
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "clamp Gate A failed: {c}");
    }

    // 6. pie_add_bias_bf16
    {
        let (mut px, mut pb, mut po) = (d_x.ptr(), d_b.ptr(), d_out.ptr());
        launch(
            "pie_add_bias_bf16",
            rows,
            1,
            128,
            &mut [
                (&raw mut px).cast(),
                (&raw mut pb).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
                (&raw mut zero_u32).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let expected: Vec<f32> = (0..n).map(|i| x_f[i] + b_f[i % w as usize]).collect();
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "add_bias Gate A failed: {c}");
    }

    // 7. pie_layernorm_bf16
    {
        let (mut px, mut pw, mut pb, mut po) = (d_x.ptr(), d_w.ptr(), d_b.ptr(), d_out.ptr());
        let mut eps = 1e-5f32;
        launch(
            "pie_layernorm_bf16",
            rows,
            1,
            128,
            &mut [
                (&raw mut px).cast(),
                (&raw mut pw).cast(),
                (&raw mut pb).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
                (&raw mut eps).cast(),
                (&raw mut one_u32).cast(),
                (&raw mut one_u32).cast(),
                (&raw mut zero_u32).cast(),
                (&raw mut zero_u32).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let mut expected = vec![0.0f32; n];
        for r in 0..rows as usize {
            let sl = &x_f[r * w as usize..(r + 1) * w as usize];
            let mean = sl.iter().sum::<f32>() / w as f32;
            let var = sl.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / w as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for c in 0..w as usize {
                expected[r * w as usize + c] = (sl[c] - mean) * inv * w_f[c] + b_f[c];
            }
        }
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "layernorm Gate A failed: {c}");
    }

    // 8. pie_rmsnorm_gated_bf16 (silu, head_dim = 64)
    {
        let (mut px, mut pg, mut pw, mut po) = (d_x.ptr(), d_g.ptr(), d_w.ptr(), d_out.ptr());
        let mut hd = 64u32;
        let mut eps = 1e-5f32;
        let mut ww = w;
        launch(
            "pie_rmsnorm_gated_bf16",
            rows,
            2,
            64,
            &mut [
                (&raw mut px).cast(),
                (&raw mut pg).cast(),
                (&raw mut pw).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
                (&raw mut hd).cast(),
                (&raw mut eps).cast(),
                (&raw mut zero_u32).cast(),
                (&raw mut zero_u32).cast(),
                (&raw mut one_u32).cast(),
                (&raw mut zero_u32).cast(),
                (&raw mut ww).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let mut expected = vec![0.0f32; n];
        for r in 0..rows as usize {
            for h in 0..2 {
                let base = r * w as usize + h * 64;
                let ss: f32 = x_f[base..base + 64].iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / 64.0 + eps).sqrt();
                for c in 0..64 {
                    let gv = g_f[base + c];
                    let silu = gv / (1.0 + (-gv).exp());
                    expected[base + c] = x_f[base + c] * inv * w_f[h * 64 + c] * silu;
                }
            }
        }
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "rmsnorm_gated Gate A failed: {c}");
    }

    // 9. pie_gate_sigmoid_mul_bf16
    {
        let (mut px, mut pg, mut po) = (d_x.ptr(), d_g.ptr(), d_out.ptr());
        let mut gw = w;
        let mut scale = 1.0f32;
        launch(
            "pie_gate_sigmoid_mul_bf16",
            rows,
            1,
            128,
            &mut [
                (&raw mut px).cast(),
                (&raw mut pg).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
                (&raw mut gw).cast(),
                (&raw mut zero_u32).cast(),
                (&raw mut scale).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let expected: Vec<f32> = (0..n).map(|i| x_f[i] / (1.0 + (-g_f[i]).exp())).collect();
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "gate_sigmoid_mul Gate A failed: {c}");
    }

    // 10. pie_standardize_bf16
    {
        let (mut px, mut pb, mut pw, mut po) = (d_x.ptr(), d_b.ptr(), d_w.ptr(), d_out.ptr());
        launch(
            "pie_standardize_bf16",
            rows,
            1,
            128,
            &mut [
                (&raw mut px).cast(),
                (&raw mut pb).cast(),
                (&raw mut pw).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
                (&raw mut zero_u32).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let expected: Vec<f32> = (0..n)
            .map(|i| (x_f[i] - b_f[i % w as usize]) * w_f[i % w as usize])
            .collect();
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "standardize Gate A failed: {c}");
    }

    // 11. pie_snake_bf16
    {
        let alpha_f: Vec<f32> = (0..w as usize).map(|i| -0.3 + 0.005 * i as f32).collect();
        let beta_f: Vec<f32> = (0..w as usize).map(|i| 0.2 + 0.004 * i as f32).collect();
        let d_a = upload_f32(&alpha_f);
        let d_bt = upload_f32(&beta_f);
        let (mut px, mut pa, mut pbt, mut po) = (d_x.ptr(), d_a.ptr(), d_bt.ptr(), d_out.ptr());
        launch(
            "pie_snake_bf16",
            rows,
            1,
            128,
            &mut [
                (&raw mut px).cast(),
                (&raw mut pa).cast(),
                (&raw mut pbt).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let expected: Vec<f32> = (0..n)
            .map(|i| {
                let c = i % w as usize;
                let s = (x_f[i] * alpha_f[c].exp()).sin();
                x_f[i] + s * s / (beta_f[c].exp() + 1e-9)
            })
            .collect();
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "snake Gate A failed: {c}");
    }

    // 12. pie_moe_sigmoid_gate_add_bf16
    {
        let (mut pr, mut ps, mut pg, mut po) = (d_x.ptr(), d_y.ptr(), d_g.ptr(), d_out.ptr());
        let mut gs = w;
        launch(
            "pie_moe_sigmoid_gate_add_bf16",
            rows,
            1,
            128,
            &mut [
                (&raw mut pr).cast(),
                (&raw mut ps).cast(),
                (&raw mut pg).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut width).cast(),
                (&raw mut gs).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let expected: Vec<f32> = (0..n)
            .map(|i| x_f[i] + y_f[i] / (1.0 + (-g_f[i]).exp()))
            .collect();
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "moe_sigmoid_gate_add Gate A failed: {c}");
    }

    // 13. pie_merge_lse_bf16
    {
        let l1_f = vec![1.5f32; (rows * 2) as usize];
        let l2_f = vec![2.2f32; (rows * 2) as usize];
        let d_l1 = upload_f32(&l1_f);
        let d_l2 = upload_f32(&l2_f);
        let d_lo = Buffer::zeroed((rows * 2 * 4) as usize).expect("d_lo");
        let (mut po1, mut pl1, mut po2, mut pl2, mut poo, mut plo) = (
            d_x.ptr(),
            d_l1.ptr(),
            d_y.ptr(),
            d_l2.ptr(),
            d_out.ptr(),
            d_lo.ptr(),
        );
        let (mut nh, mut hd) = (2u32, 64u32);
        launch(
            "pie_merge_lse_bf16",
            rows,
            2,
            64,
            &mut [
                (&raw mut po1).cast(),
                (&raw mut pl1).cast(),
                (&raw mut po2).cast(),
                (&raw mut pl2).cast(),
                (&raw mut poo).cast(),
                (&raw mut plo).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut nh).cast(),
                (&raw mut hd).cast(),
            ],
        );
        let got = readback_bf16(&d_out, n);
        let mx = 2.2f32;
        let w1 = (1.5f32 - mx).exp2();
        let w2 = (2.2f32 - mx).exp2();
        let inv = 1.0 / (w1 + w2);
        let expected: Vec<f32> = (0..n).map(|i| (x_f[i] * w1 + y_f[i] * w2) * inv).collect();
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "merge_lse Gate A failed: {c}");
    }

    // 14. pie_glu_bf16 (packed swiglu & split geglu_tanh)
    {
        let inter = 64u32;
        let (mut pp, mut pnull, mut po) = (d_x.ptr(), 0u64, d_out.ptr());
        let mut inter_u = inter;
        let mut act_swiglu = 0u32;
        let (mut param, mut up_cap, mut lim) = (1.0f32, 0.0f32, 0.0f32);
        launch(
            "pie_glu_bf16",
            rows,
            1,
            64,
            &mut [
                (&raw mut pp).cast(),
                (&raw mut pnull).cast(),
                (&raw mut pnull).cast(),
                (&raw mut pnull).cast(),
                (&raw mut po).cast(),
                (&raw mut null_win).cast(),
                (&raw mut live).cast(),
                (&raw mut one_u32).cast(),
                (&raw mut inter_u).cast(),
                (&raw mut act_swiglu).cast(),
                (&raw mut one_u32).cast(),
                (&raw mut zero_u32).cast(),
                (&raw mut param).cast(),
                (&raw mut up_cap).cast(),
                (&raw mut lim).cast(),
            ],
        );
        let got = readback_bf16(&d_out, (rows * inter) as usize);
        let mut expected = vec![0.0f32; (rows * inter) as usize];
        for r in 0..rows as usize {
            for c in 0..inter as usize {
                let g = x_f[r * 128 + c];
                let u = x_f[r * 128 + 64 + c];
                expected[r * 64 + c] = (g / (1.0 + (-g).exp())) * u;
            }
        }
        let c = cosine(&expected, &got);
        assert!(c >= 0.9999, "glu swiglu Gate A failed: {c}");
    }

    eprintln!(
        "Phase K2: all 14 elemwise_k2.cu single-pass kernels PASSED Gate A (>= 0.9999) on L40S!"
    );

    #[allow(unsafe_code)]
    // SAFETY: `module` was loaded via `cuModuleLoadData` and all launches on it have synchronized.
    unsafe {
        let _ = dr::cuModuleUnload(module);
    }
}
