#![cfg(all(feature = "device", feature = "cuda"))]

//! Phase K3 Hard Exit Gate on L40S GPU:
//! 1. Asserts `0 KernelImpl::Builtin` across all 6 GPU/spatial backends
//!    (`cuda`, `rocm`, `metal`, `vulkan`, `wgpu`, `cerebras`).
//! 2. Asserts `collective.all_reduce` strictly respects `when = {"ipc_p2p": True}`
//!    (matches on NVLink/P2P, declines cleanly to NCCL on PCIe).
//! 3. Compiles and verifies all 11 Phase K3 macro CUDA kernels via NVRTC on L40S
//!    against pure-f32 CPU references at Gate A (`cos >= 0.9999`):
//!    - `cuda/ssm/ssm_k3.cu`: `pie_gdn_gates`
//!    - `cuda/elemwise/hc_k3.cu`: `pie_hc_rmsnorm_f32`, `pie_hc_mix_bf16`,
//!      `pie_hc_inject_bf16`, `pie_ple_gate_bf16`, `pie_modulate_bf16`
//!    - `cuda/attn/mla_k3.cu`: `pie_mla_latents_bf16`, `pie_mla_decode_bf16`
//!    - `cuda/collective/all_reduce.cu`: `pie_p2p_all_reduce_bf16`
//!    - `cuda/linear/moe_k3.cu`: `pie_lora_add_bf16`, `pie_moe_combine_bf16`

use std::ffi::{CString, c_void};

use backend_cuda::device::Context;
use backend_cuda::device::alloc::Buffer;
use backend_cuda::layout_abi::PieSeqKvMeta;
use cudarc::driver::sys as dr;
use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
use poem_ir::{BoundAttr, Dtype, KernelImpl};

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

fn gen_f32(tag: &str, len: usize, scale: f32, bias: f32) -> Vec<f32> {
    let mut seed = fnv(tag);
    let mut vals = Vec::with_capacity(len);
    for _ in 0..len {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
        vals.push(u * scale + bias);
    }
    vals
}

fn upload_bytes(bytes: &[u8]) -> Buffer {
    let mut buf = Buffer::zeroed(bytes.len().max(4)).expect("alloc buf");
    buf.write(0, bytes).expect("upload bytes");
    buf
}

fn upload_bf16(data: &[u16]) -> Buffer {
    #[allow(unsafe_code)]
    // SAFETY: `data` is a contiguous initialized `u16` slice of `data.len() * 2` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * 2) };
    upload_bytes(bytes)
}

fn upload_f32(data: &[f32]) -> Buffer {
    #[allow(unsafe_code)]
    // SAFETY: `data` is a contiguous initialized `f32` slice of `data.len() * 4` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * 4) };
    upload_bytes(bytes)
}

fn upload_u32(data: &[u32]) -> Buffer {
    #[allow(unsafe_code)]
    // SAFETY: `data` is a contiguous initialized `u32` slice of `data.len() * 4` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * 4) };
    upload_bytes(bytes)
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

fn readback_f32(buf: &Buffer, len: usize) -> Vec<f32> {
    let mut raw = vec![0u8; len * 4];
    buf.read(0, &mut raw).expect("readback f32");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

struct NvrtcMod {
    module: dr::CUmodule,
}

impl NvrtcMod {
    fn compile(rel_path: &str, target_arch: &str, entries: &[&str]) -> Self {
        let src = poem_compiler::kernels::builtin_kernel_source(rel_path)
            .unwrap_or_else(|| panic!("embedded kernel source `{rel_path}` missing"));
        let compiled =
            backend_cuda::jit::compile_nvrtc(rel_path, src, target_arch, &[], &[], entries)
                .unwrap_or_else(|e| panic!("NVRTC compile `{rel_path}` failed: {e}"));
        let mut module: dr::CUmodule = core::ptr::null_mut();
        #[allow(unsafe_code)]
        // SAFETY: `compiled.cubin` is a valid NVRTC-compiled CUBIN image on the bound CUDA device.
        unsafe {
            assert_eq!(
                dr::cuModuleLoadData(&raw mut module, compiled.cubin.as_ptr().cast()),
                dr::CUresult::CUDA_SUCCESS,
                "cuModuleLoadData failed for `{rel_path}`"
            );
        }
        Self { module }
    }

    fn func(&self, name: &str) -> dr::CUfunction {
        let cname = CString::new(name).unwrap();
        let mut f: dr::CUfunction = core::ptr::null_mut();
        #[allow(unsafe_code)]
        // SAFETY: `self.module` is a live loaded CUmodule and `cname` is a NUL-terminated entrypoint.
        unsafe {
            assert_eq!(
                dr::cuModuleGetFunction(&raw mut f, self.module, cname.as_ptr()),
                dr::CUresult::CUDA_SUCCESS,
                "cuModuleGetFunction `{name}` failed"
            );
        }
        f
    }

    #[allow(unsafe_code)]
    unsafe fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
        stream: *mut c_void,
    ) {
        let f = self.func(name);
        let cu_stream: dr::CUstream = stream.cast();
        // SAFETY: caller guarantees `args` matches `f`'s kernel ABI and buffers outlive the synchronized launch.
        unsafe {
            assert_eq!(
                dr::cuLaunchKernel(
                    f,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    0,
                    cu_stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                dr::CUresult::CUDA_SUCCESS,
                "cuLaunchKernel `{name}` failed"
            );
            assert_eq!(
                dr::cuStreamSynchronize(cu_stream),
                dr::CUresult::CUDA_SUCCESS
            );
        }
    }
}

impl Drop for NvrtcMod {
    fn drop(&mut self) {
        #[allow(unsafe_code)]
        // SAFETY: `self.module` was loaded via `cuModuleLoadData` and all launches on it have synchronized.
        unsafe {
            let _ = dr::cuModuleUnload(self.module);
        }
    }
}

#[test]
fn a_k3_macro_p2p_and_tier2_so_gate_passes_on_gpu() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    // 1. Assert 0 `KernelImpl::Builtin` across all 6 GPU/spatial backends.
    for target in ["cuda", "rocm", "metal", "vulkan", "wgpu", "cerebras"] {
        let specs = poem_compiler::kernels::builtin_specs(target);
        assert!(!specs.is_empty(), "[{target}] specs should not be empty");
        for spec in specs {
            assert!(
                !matches!(spec.impl_, KernelImpl::Builtin),
                "[{target}] `{}` must not be KernelImpl::Builtin after Phase K3",
                spec.symbol
            );
        }
    }

    // 2. Assert `collective.all_reduce` strictly respects `when = {"ipc_p2p": True}`.
    let ar_spec = poem_compiler::kernels::builtin_specs("cuda")
        .iter()
        .find(|s| s.symbol == "collective.all_reduce")
        .expect("cuda collective.all_reduce spec");
    let KernelImpl::PoemConfigure(ar_cfg) = &ar_spec.impl_ else {
        panic!("collective.all_reduce must be PoemConfigure");
    };
    let mut ar_call = CallSnapshot {
        symbol: "collective.all_reduce".into(),
        bucket_rows: 8,
        ..Default::default()
    };
    ar_call.dtypes.insert("x".into(), Dtype::Bf16);
    ar_call.cols.insert("x".into(), 128);
    ar_call.attrs.insert("world_size".into(), BoundAttr::U32(2));
    assert!(
        eval_configure_variants(
            ar_cfg,
            &ar_call,
            &DevSnapshot {
                target: "cuda".into(),
                ipc_p2p: false,
                ..Default::default()
            }
        )
        .expect("eval p2p=false")
        .is_none(),
        "collective.all_reduce must decline on non-P2P topologies"
    );
    assert!(
        eval_configure_variants(
            ar_cfg,
            &ar_call,
            &DevSnapshot {
                target: "cuda".into(),
                ipc_p2p: true,
                ..Default::default()
            }
        )
        .expect("eval p2p=true")
        .is_some(),
        "collective.all_reduce must match when ipc_p2p == true"
    );

    // 3. Compile & verify all 11 Phase K3 macro CUDA kernels on L40S at Gate A (>= 0.9999).
    let device = Context::bind(0, None).expect("bind GPU 0");
    let (cc_major, cc_minor) = device.capability();
    let stream = device.stream();
    let arch = backend_cuda::jit::gpu_arch_flag(cc_major as u32, cc_minor as u32, false);
    let null_win: u64 = 0;

    // --- 3a. `pie_gdn_gates` ---
    {
        let m = NvrtcMod::compile("cuda/ssm/ssm_k3.cu", &arch, &["pie_gdn_gates"]);
        let rows = 8u32;
        let v_heads = 32u32;
        let (ba_b, ba_f) = gen_bf16("k3_gdn_ba", (rows * 2 * v_heads) as usize, 2.0, 0.0);
        let dt_f = gen_f32("k3_gdn_dt", v_heads as usize, 1.0, 0.2);
        let alog_f = gen_f32("k3_gdn_alog", v_heads as usize, 1.0, -1.0);
        let d_ba = upload_bf16(&ba_b);
        let d_dt = upload_f32(&dt_f);
        let d_alog = upload_f32(&alog_f);
        let d_out = Buffer::zeroed((rows * 2 * v_heads * 4) as usize).unwrap();
        let (mut p_ba, mut p_dt, mut p_al, mut p_out) =
            (d_ba.ptr(), d_dt.ptr(), d_alog.ptr(), d_out.ptr());
        let (mut p_win, mut p_rows, mut p_vh) = (null_win, rows, v_heads);
        let (mut ba_f32, mut dt_f32, mut al_f32) = (0u32, 1u32, 1u32);
        let mut args: [*mut c_void; 10] = [
            (&raw mut p_ba).cast(),
            (&raw mut p_dt).cast(),
            (&raw mut p_al).cast(),
            (&raw mut p_out).cast(),
            (&raw mut p_win).cast(),
            (&raw mut p_rows).cast(),
            (&raw mut p_vh).cast(),
            (&raw mut ba_f32).cast(),
            (&raw mut dt_f32).cast(),
            (&raw mut al_f32).cast(),
        ];
        #[allow(unsafe_code)]
        // SAFETY: `args` points to live device pointers/scalars matching `pie_gdn_gates` ABI.
        unsafe {
            m.launch("pie_gdn_gates", (rows, 1, 1), (32, 1, 1), &mut args, stream);
        }
        let got = readback_f32(&d_out, (rows * 2 * v_heads) as usize);
        let mut want = vec![0.0f32; (rows * 2 * v_heads) as usize];
        for r in 0..rows as usize {
            let base = r * (2 * v_heads as usize);
            for h in 0..v_heads as usize {
                let b = ba_f[base + h];
                let a = ba_f[base + v_heads as usize + h];
                let z = a + dt_f[h];
                let sp = if z > 20.0 { z } else { (z.exp() + 1.0).ln() };
                want[base + h] = -(alog_f[h].exp() * sp);
                want[base + v_heads as usize + h] = 1.0 / (1.0 + (-b).exp());
            }
        }
        let cos = cosine(&got, &want);
        eprintln!("[K3 Gate A] pie_gdn_gates: cos={cos:.6}");
        assert!(cos >= 0.9999, "pie_gdn_gates cos={cos}");
    }

    // --- 3b. `hc_k3.cu` (5 kernels) ---
    {
        let m = NvrtcMod::compile(
            "cuda/elemwise/hc_k3.cu",
            &arch,
            &[
                "pie_hc_rmsnorm_f32",
                "pie_hc_mix_bf16",
                "pie_hc_inject_bf16",
                "pie_ple_gate_bf16",
                "pie_modulate_bf16",
            ],
        );
        let rows = 8u32;
        let hidden = 64u32;
        let streams = 4u32;
        let sh = hidden * streams;

        // pie_hc_rmsnorm_f32
        {
            let (s_b, s_f) = gen_bf16("k3_hc_rms", (rows * sh) as usize, 2.0, 0.1);
            let d_in = upload_bf16(&s_b);
            let d_out = Buffer::zeroed((rows * sh * 4) as usize).unwrap();
            let (mut p_in, mut p_out, mut p_win) = (d_in.ptr(), d_out.ptr(), null_win);
            let (mut p_rows, mut p_w, mut p_eps) = (rows, sh, 1e-6f32);
            let mut args: [*mut c_void; 6] = [
                (&raw mut p_in).cast(),
                (&raw mut p_out).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_w).cast(),
                (&raw mut p_eps).cast(),
            ];
            #[allow(unsafe_code)]
            // SAFETY: `args` points to live device pointers/scalars matching `pie_hc_rmsnorm_f32` ABI.
            unsafe {
                m.launch(
                    "pie_hc_rmsnorm_f32",
                    (rows, 1, 1),
                    (128, 1, 1),
                    &mut args,
                    stream,
                );
            }
            let got = readback_f32(&d_out, (rows * sh) as usize);
            let mut want = vec![0.0f32; (rows * sh) as usize];
            for r in 0..rows as usize {
                let row = &s_f[r * sh as usize..(r + 1) * sh as usize];
                let ss: f32 = row.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / sh as f32 + 1e-6).sqrt();
                for c in 0..sh as usize {
                    want[r * sh as usize + c] = row[c] * inv;
                }
            }
            let cos = cosine(&got, &want);
            eprintln!("[K3 Gate A] pie_hc_rmsnorm_f32: cos={cos:.6}");
            assert!(cos >= 0.9999, "pie_hc_rmsnorm_f32 cos={cos}");
        }

        // pie_hc_mix_bf16
        {
            let (g_b, g_f) = gen_bf16("k3_hc_mix_g", (rows * sh) as usize, 2.0, 0.0);
            let (n_b, n_f) = gen_bf16("k3_hc_mix_n", (rows * sh) as usize, 2.0, 0.0);
            let d_g = upload_bf16(&g_b);
            let d_n = upload_bf16(&n_b);
            let d_out = Buffer::zeroed((rows * hidden * 2) as usize).unwrap();
            let (mut p_g, mut p_n, mut p_out, mut p_win) =
                (d_g.ptr(), d_n.ptr(), d_out.ptr(), null_win);
            let (mut p_rows, mut p_h, mut p_s) = (rows, hidden, streams);
            let mut args: [*mut c_void; 7] = [
                (&raw mut p_g).cast(),
                (&raw mut p_n).cast(),
                (&raw mut p_out).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_h).cast(),
                (&raw mut p_s).cast(),
            ];
            #[allow(unsafe_code)]
            // SAFETY: `args` points to live device pointers/scalars matching `pie_hc_mix_bf16` ABI.
            unsafe {
                m.launch(
                    "pie_hc_mix_bf16",
                    (rows, 1, 1),
                    (64, 1, 1),
                    &mut args,
                    stream,
                );
            }
            let got = readback_bf16(&d_out, (rows * hidden) as usize);
            let mut want = vec![0.0f32; (rows * hidden) as usize];
            for r in 0..rows as usize {
                for c in 0..hidden as usize {
                    let mut acc = 0.0f32;
                    for s in 0..streams as usize {
                        let idx = r * sh as usize + s * hidden as usize + c;
                        acc += n_f[idx] / (1.0 + (-g_f[idx]).exp());
                    }
                    want[r * hidden as usize + c] = acc / streams as f32;
                }
            }
            let cos = cosine(&got, &want);
            eprintln!("[K3 Gate A] pie_hc_mix_bf16: cos={cos:.6}");
            assert!(cos >= 0.9999, "pie_hc_mix_bf16 cos={cos}");
        }

        // pie_hc_inject_bf16
        {
            let (o_b, o_f) = gen_bf16("k3_hc_inj_o", (rows * hidden) as usize, 2.0, 0.0);
            let (g_b, g_f) = gen_bf16("k3_hc_inj_g", (rows * streams) as usize, 2.0, 0.0);
            let (h_b, h_f) = gen_bf16("k3_hc_inj_h", (rows * sh) as usize, 2.0, 0.0);
            let d_o = upload_bf16(&o_b);
            let d_g = upload_bf16(&g_b);
            let d_h = upload_bf16(&h_b);
            let d_out = Buffer::zeroed((rows * sh * 2) as usize).unwrap();
            let (mut p_o, mut p_g, mut p_h, mut p_out, mut p_win) =
                (d_o.ptr(), d_g.ptr(), d_h.ptr(), d_out.ptr(), null_win);
            let (mut p_rows, mut p_hid, mut p_s) = (rows, hidden, streams);
            let mut args: [*mut c_void; 8] = [
                (&raw mut p_o).cast(),
                (&raw mut p_g).cast(),
                (&raw mut p_h).cast(),
                (&raw mut p_out).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_hid).cast(),
                (&raw mut p_s).cast(),
            ];
            #[allow(unsafe_code)]
            // SAFETY: `args` points to live device pointers/scalars matching `pie_hc_inject_bf16` ABI.
            unsafe {
                m.launch(
                    "pie_hc_inject_bf16",
                    (rows, 1, 1),
                    (128, 1, 1),
                    &mut args,
                    stream,
                );
            }
            let got = readback_bf16(&d_out, (rows * sh) as usize);
            let mut want = vec![0.0f32; (rows * sh) as usize];
            for r in 0..rows as usize {
                for s in 0..streams as usize {
                    let g = 2.0 / (1.0 + (-(g_f[r * streams as usize + s] / streams as f32)).exp());
                    for c in 0..hidden as usize {
                        let idx = r * sh as usize + s * hidden as usize + c;
                        want[idx] = h_f[idx] + o_f[r * hidden as usize + c] * g;
                    }
                }
            }
            let cos = cosine(&got, &want);
            eprintln!("[K3 Gate A] pie_hc_inject_bf16: cos={cos:.6}");
            assert!(cos >= 0.9999, "pie_hc_inject_bf16 cos={cos}");
        }

        // pie_ple_gate_bf16
        {
            let (k_b, k_f) = gen_bf16("k3_ple_k", (rows * sh) as usize, 2.0, 0.0);
            let (q_b, q_f) = gen_bf16("k3_ple_q", (rows * sh) as usize, 2.0, 0.0);
            let (v_b, v_f) = gen_bf16("k3_ple_v", (rows * hidden) as usize, 2.0, 0.0);
            let d_k = upload_bf16(&k_b);
            let d_q = upload_bf16(&q_b);
            let d_v = upload_bf16(&v_b);
            let d_out = Buffer::zeroed((rows * sh * 2) as usize).unwrap();
            let (mut p_k, mut p_q, mut p_v, mut p_out, mut p_win) =
                (d_k.ptr(), d_q.ptr(), d_v.ptr(), d_out.ptr(), null_win);
            let (mut p_rows, mut p_hid, mut p_s) = (rows, hidden, streams);
            let mut args: [*mut c_void; 8] = [
                (&raw mut p_k).cast(),
                (&raw mut p_q).cast(),
                (&raw mut p_v).cast(),
                (&raw mut p_out).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_hid).cast(),
                (&raw mut p_s).cast(),
            ];
            #[allow(unsafe_code)]
            // SAFETY: `args` points to live device pointers/scalars matching `pie_ple_gate_bf16` ABI.
            unsafe {
                m.launch(
                    "pie_ple_gate_bf16",
                    (rows, streams, 1),
                    (64, 1, 1),
                    &mut args,
                    stream,
                );
            }
            let got = readback_bf16(&d_out, (rows * sh) as usize);
            let mut want = vec![0.0f32; (rows * sh) as usize];
            for r in 0..rows as usize {
                for s in 0..streams as usize {
                    let base = (r * streams as usize + s) * hidden as usize;
                    let dot: f32 = (0..hidden as usize)
                        .map(|c| k_f[base + c] * q_f[base + c])
                        .sum();
                    let d = dot / (hidden as f32).sqrt();
                    let sgn = if d > 0.0 {
                        1.0
                    } else if d < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    let g = 1.0 / (1.0 + (-(sgn * d.abs().max(1e-6).sqrt())).exp());
                    for c in 0..hidden as usize {
                        want[base + c] = v_f[r * hidden as usize + c] * g;
                    }
                }
            }
            let cos = cosine(&got, &want);
            eprintln!("[K3 Gate A] pie_ple_gate_bf16: cos={cos:.6}");
            assert!(cos >= 0.9999, "pie_ple_gate_bf16 cos={cos}");
        }

        // pie_modulate_bf16 (form = 0 scale_shift)
        {
            let (x_b, x_f) = gen_bf16("k3_mod_x", (rows * hidden) as usize, 2.0, 0.0);
            let (m_b, m_f) = gen_bf16("k3_mod_m", (rows * 2 * hidden) as usize, 1.0, 0.0);
            let d_x = upload_bf16(&x_b);
            let d_m = upload_bf16(&m_b);
            let d_out = Buffer::zeroed((rows * hidden * 2) as usize).unwrap();
            let (mut p_x, mut p_m, mut p_lane, mut p_out, mut p_win) =
                (d_x.ptr(), d_m.ptr(), 0u64, d_out.ptr(), null_win);
            let (mut p_rows, mut p_w, mut p_form, mut p_f32) = (rows, hidden, 0u32, 0u32);
            let mut args: [*mut c_void; 9] = [
                (&raw mut p_x).cast(),
                (&raw mut p_m).cast(),
                (&raw mut p_lane).cast(),
                (&raw mut p_out).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_w).cast(),
                (&raw mut p_form).cast(),
                (&raw mut p_f32).cast(),
            ];
            #[allow(unsafe_code)]
            // SAFETY: `args` points to live device pointers/scalars matching `pie_modulate_bf16` ABI.
            unsafe {
                m.launch(
                    "pie_modulate_bf16",
                    (rows, 1, 1),
                    (64, 1, 1),
                    &mut args,
                    stream,
                );
            }
            let got = readback_bf16(&d_out, (rows * hidden) as usize);
            let mut want = vec![0.0f32; (rows * hidden) as usize];
            for r in 0..rows as usize {
                for c in 0..hidden as usize {
                    let sc = m_f[r * 2 * hidden as usize + c];
                    let sh = m_f[r * 2 * hidden as usize + hidden as usize + c];
                    want[r * hidden as usize + c] = x_f[r * hidden as usize + c] * (sc + 1.0) + sh;
                }
            }
            let cos = cosine(&got, &want);
            eprintln!("[K3 Gate A] pie_modulate_bf16: cos={cos:.6}");
            assert!(cos >= 0.9999, "pie_modulate_bf16 cos={cos}");
        }
    }

    // --- 3c. `mla_k3.cu` (`pie_mla_latents_bf16` & `pie_mla_decode_bf16`) ---
    {
        let m = NvrtcMod::compile(
            "cuda/attn/mla_k3.cu",
            &arch,
            &["pie_mla_latents_bf16", "pie_mla_decode_bf16"],
        );
        let rows = 4u32;
        let rank = 128u32;
        let pe_dim = 32u32;
        let total = rank + pe_dim;
        let eps = 1e-6f32;

        // pie_mla_latents_bf16
        {
            let (kva_b, kva_f) = gen_bf16("k3_mla_kva", (rows * total) as usize, 2.0, 0.0);
            let (w_b, w_f) = gen_bf16("k3_mla_w", rank as usize, 0.5, 1.0);
            let d_kva = upload_bf16(&kva_b);
            let d_w = upload_bf16(&w_b);
            let d_kvc = Buffer::zeroed((rows * rank * 2) as usize).unwrap();
            let d_kpe = Buffer::zeroed((rows * pe_dim * 2) as usize).unwrap();
            let (mut p_kva, mut p_w, mut p_kvc, mut p_kpe, mut p_win) =
                (d_kva.ptr(), d_w.ptr(), d_kvc.ptr(), d_kpe.ptr(), null_win);
            let (mut p_rows, mut p_tot, mut p_rank, mut p_eps, mut p_wf32) =
                (rows, total, rank, eps, 0u32);
            let mut args: [*mut c_void; 10] = [
                (&raw mut p_kva).cast(),
                (&raw mut p_w).cast(),
                (&raw mut p_kvc).cast(),
                (&raw mut p_kpe).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_tot).cast(),
                (&raw mut p_rank).cast(),
                (&raw mut p_eps).cast(),
                (&raw mut p_wf32).cast(),
            ];
            #[allow(unsafe_code)]
            // SAFETY: `args` points to live device pointers/scalars matching `pie_mla_latents_bf16` ABI.
            unsafe {
                m.launch(
                    "pie_mla_latents_bf16",
                    (rows, 1, 1),
                    (128, 1, 1),
                    &mut args,
                    stream,
                );
            }
            let got_c = readback_bf16(&d_kvc, (rows * rank) as usize);
            let got_pe = readback_bf16(&d_kpe, (rows * pe_dim) as usize);
            let mut want_c = vec![0.0f32; (rows * rank) as usize];
            let mut want_pe = vec![0.0f32; (rows * pe_dim) as usize];
            for r in 0..rows as usize {
                let row = &kva_f[r * total as usize..(r + 1) * total as usize];
                let ss: f32 = row[..rank as usize].iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / rank as f32 + eps).sqrt();
                for c in 0..rank as usize {
                    want_c[r * rank as usize + c] = row[c] * inv * w_f[c];
                }
                for c in 0..pe_dim as usize {
                    want_pe[r * pe_dim as usize + c] = row[rank as usize + c];
                }
            }
            let cos_c = cosine(&got_c, &want_c);
            let cos_pe = cosine(&got_pe, &want_pe);
            eprintln!("[K3 Gate A] pie_mla_latents_bf16: cos_c={cos_c:.6}, cos_pe={cos_pe:.6}");
            assert!(cos_c >= 0.9999 && cos_pe >= 0.9999);
        }

        // pie_mla_decode_bf16
        {
            let num_seqs = 2u32;
            let q_heads = 4u32;
            let page_size = 4u32;
            let num_pages = 3u32;
            let kv_lens = [5u32, 3u32]; // seq0: 2 pages (4+1), seq1: 1 page (3)
            let sm_scale = 1.0 / ((rank + pe_dim) as f32).sqrt();
            let (qn_b, qn_f) =
                gen_bf16("k3_mla_qn", (num_seqs * q_heads * rank) as usize, 1.0, 0.0);
            let (qp_b, qp_f) = gen_bf16(
                "k3_mla_qp",
                (num_seqs * q_heads * pe_dim) as usize,
                1.0,
                0.0,
            );
            let (kv_b, kv_f) = gen_bf16(
                "k3_mla_kv",
                (num_pages * page_size * total) as usize,
                1.0,
                0.0,
            );
            let d_qn = upload_bf16(&qn_b);
            let d_qp = upload_bf16(&qp_b);
            let d_kv = upload_bf16(&kv_b);
            let d_indptr = upload_u32(&[0, 2, 3]);
            let d_indices = upload_u32(&[0, 2, 1]);
            let d_last = upload_u32(&[1, 3]);
            let meta = PieSeqKvMeta {
                kv_page_indptr: d_indptr.ptr(),
                kv_page_indices: d_indices.ptr(),
                kv_last_page_lens: d_last.ptr(),
                num_seqs,
                page_size,
                max_pages_per_seq: 2,
                ..PieSeqKvMeta::default()
            };
            #[allow(unsafe_code)]
            // SAFETY: `PieSeqKvMeta` is a `#[repr(C)]` plain-old-data struct fully initialized above.
            let meta_bytes = unsafe {
                std::slice::from_raw_parts(
                    (&raw const meta).cast::<u8>(),
                    std::mem::size_of::<PieSeqKvMeta>(),
                )
            };
            let d_meta = upload_bytes(meta_bytes);
            let d_out = Buffer::zeroed((num_seqs * q_heads * rank * 2) as usize).unwrap();
            let (mut p_qn, mut p_qp, mut p_kv, mut p_meta, mut p_out) = (
                d_qn.ptr(),
                d_qp.ptr(),
                d_kv.ptr(),
                d_meta.ptr(),
                d_out.ptr(),
            );
            let (mut p_qh, mut p_rank, mut p_pe, mut p_scale) = (q_heads, rank, pe_dim, sm_scale);
            let mut args: [*mut c_void; 9] = [
                (&raw mut p_qn).cast(),
                (&raw mut p_qp).cast(),
                (&raw mut p_kv).cast(),
                (&raw mut p_meta).cast(),
                (&raw mut p_out).cast(),
                (&raw mut p_qh).cast(),
                (&raw mut p_rank).cast(),
                (&raw mut p_pe).cast(),
                (&raw mut p_scale).cast(),
            ];
            #[allow(unsafe_code)]
            // SAFETY: `args` points to live device pointers/scalars matching `pie_mla_decode_bf16` ABI.
            unsafe {
                m.launch(
                    "pie_mla_decode_bf16",
                    (num_seqs, q_heads, 1),
                    (128, 1, 1),
                    &mut args,
                    stream,
                );
            }
            let got = readback_bf16(&d_out, (num_seqs * q_heads * rank) as usize);
            let page_tables: [&[u32]; 2] = [&[0, 2], &[1]];
            let mut want = vec![0.0f32; (num_seqs * q_heads * rank) as usize];
            for s in 0..num_seqs as usize {
                for h in 0..q_heads as usize {
                    let qn = &qn_f[(s * q_heads as usize + h) * rank as usize
                        ..(s * q_heads as usize + h + 1) * rank as usize];
                    let qp = &qp_f[(s * q_heads as usize + h) * pe_dim as usize
                        ..(s * q_heads as usize + h + 1) * pe_dim as usize];
                    let mut scores = Vec::new();
                    for kp in 0..kv_lens[s] as usize {
                        let page = page_tables[s][kp / page_size as usize] as usize;
                        let off = kp % page_size as usize;
                        let kv_row = &kv_f[(page * page_size as usize + off) * total as usize..];
                        let mut dot = 0.0f32;
                        for d in 0..rank as usize {
                            dot += qn[d] * kv_row[d];
                        }
                        for d in 0..pe_dim as usize {
                            dot += qp[d] * kv_row[rank as usize + d];
                        }
                        scores.push(dot * sm_scale);
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|&sc| (sc - mx).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    let dst = &mut want[(s * q_heads as usize + h) * rank as usize
                        ..(s * q_heads as usize + h + 1) * rank as usize];
                    for (kp, &w) in exps.iter().enumerate() {
                        let page = page_tables[s][kp / page_size as usize] as usize;
                        let off = kp % page_size as usize;
                        let kv_row = &kv_f[(page * page_size as usize + off) * total as usize..];
                        for d in 0..rank as usize {
                            dst[d] += (w / denom) * kv_row[d];
                        }
                    }
                }
            }
            let cos = cosine(&got, &want);
            eprintln!("[K3 Gate A] pie_mla_decode_bf16: cos={cos:.6}");
            assert!(cos >= 0.9999, "pie_mla_decode_bf16 cos={cos}");
        }
    }

    // --- 3d. `collective/all_reduce_k3.cu` (`pie_p2p_all_reduce_bf16`) ---
    {
        let m = NvrtcMod::compile(
            "cuda/collective/all_reduce_k3.cu",
            &arch,
            &["pie_p2p_all_reduce_bf16"],
        );
        let rows = 8u32;
        let width = 128u32;
        let (a_b, a_f) = gen_bf16("k3_ar_a", (rows * width) as usize, 2.0, 0.0);
        let (b_b, b_f) = gen_bf16("k3_ar_b", (rows * width) as usize, 2.0, 0.0);
        let (c_b, c_f) = gen_bf16("k3_ar_c", (rows * width) as usize, 2.0, 0.0);
        let d_a = upload_bf16(&a_b);
        let d_b = upload_bf16(&b_b);
        let d_c = upload_bf16(&c_b);
        let d_out = Buffer::zeroed((rows * width * 2) as usize).unwrap();
        let (mut p_a, mut p_b, mut p_c, mut p_d, mut p_out, mut p_win) =
            (d_a.ptr(), d_b.ptr(), d_c.ptr(), 0u64, d_out.ptr(), null_win);
        let (mut p_rows, mut p_w, mut p_ws) = (rows, width, 3u32);
        let mut args: [*mut c_void; 9] = [
            (&raw mut p_a).cast(),
            (&raw mut p_b).cast(),
            (&raw mut p_c).cast(),
            (&raw mut p_d).cast(),
            (&raw mut p_out).cast(),
            (&raw mut p_win).cast(),
            (&raw mut p_rows).cast(),
            (&raw mut p_w).cast(),
            (&raw mut p_ws).cast(),
        ];
        #[allow(unsafe_code)]
        // SAFETY: `args` points to live device pointers/scalars matching `pie_p2p_all_reduce_bf16` ABI.
        unsafe {
            m.launch(
                "pie_p2p_all_reduce_bf16",
                (rows, 1, 1),
                (128, 1, 1),
                &mut args,
                stream,
            );
        }
        let got = readback_bf16(&d_out, (rows * width) as usize);
        let want: Vec<f32> = (0..(rows * width) as usize)
            .map(|i| a_f[i] + b_f[i] + c_f[i])
            .collect();
        let cos = cosine(&got, &want);
        eprintln!("[K3 Gate A] pie_p2p_all_reduce_bf16: cos={cos:.6}");
        assert!(cos >= 0.9999, "pie_p2p_all_reduce_bf16 cos={cos}");
    }

    // --- 3e. `linear/moe_k3.cu` (`pie_lora_add_bf16` & `pie_moe_combine_bf16`) ---
    {
        let m = NvrtcMod::compile(
            "cuda/linear/moe_k3.cu",
            &arch,
            &["pie_lora_add_bf16", "pie_moe_combine_bf16"],
        );
        let rows = 8u32;
        let width = 128u32;

        // pie_lora_add_bf16
        {
            let (base_b, base_f) = gen_bf16("k3_lora_base", (rows * width) as usize, 2.0, 0.0);
            let (lora_b, lora_f) = gen_bf16("k3_lora_delta", (rows * width) as usize, 2.0, 0.0);
            let d_base = upload_bf16(&base_b);
            let d_lora = upload_bf16(&lora_b);
            let d_out = Buffer::zeroed((rows * width * 2) as usize).unwrap();
            let (mut p_base, mut p_lora, mut p_out, mut p_win) =
                (d_base.ptr(), d_lora.ptr(), d_out.ptr(), null_win);
            let (mut p_rows, mut p_w, mut p_scale) = (rows, width, 0.25f32);
            let mut args: [*mut c_void; 7] = [
                (&raw mut p_base).cast(),
                (&raw mut p_lora).cast(),
                (&raw mut p_out).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_w).cast(),
                (&raw mut p_scale).cast(),
            ];
            #[allow(unsafe_code)]
            // SAFETY: `args` points to live device pointers/scalars matching `pie_lora_add_bf16` ABI.
            unsafe {
                m.launch(
                    "pie_lora_add_bf16",
                    (rows, 1, 1),
                    (128, 1, 1),
                    &mut args,
                    stream,
                );
            }
            let got = readback_bf16(&d_out, (rows * width) as usize);
            let want: Vec<f32> = (0..(rows * width) as usize)
                .map(|i| base_f[i] + 0.25 * lora_f[i])
                .collect();
            let cos = cosine(&got, &want);
            eprintln!("[K3 Gate A] pie_lora_add_bf16: cos={cos:.6}");
            assert!(cos >= 0.9999, "pie_lora_add_bf16 cos={cos}");
        }

        // pie_moe_combine_bf16
        {
            let top_k = 2u32;
            let (r_b, r_f) = gen_bf16("k3_moe_r", (rows * top_k * width) as usize, 2.0, 0.0);
            let w_f = gen_f32("k3_moe_w", (rows * top_k) as usize, 0.5, 0.5);
            let d_r = upload_bf16(&r_b);
            let d_w = upload_f32(&w_f);
            let d_out = Buffer::zeroed((rows * width * 2) as usize).unwrap();
            let (mut p_r, mut p_w, mut p_out, mut p_win) =
                (d_r.ptr(), d_w.ptr(), d_out.ptr(), null_win);
            let (mut p_rows, mut p_wid, mut p_k) = (rows, width, top_k);
            let mut args: [*mut c_void; 7] = [
                (&raw mut p_r).cast(),
                (&raw mut p_w).cast(),
                (&raw mut p_out).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_wid).cast(),
                (&raw mut p_k).cast(),
            ];
            #[allow(unsafe_code)]
            // SAFETY: `args` points to live device pointers/scalars matching `pie_moe_combine_bf16` ABI.
            unsafe {
                m.launch(
                    "pie_moe_combine_bf16",
                    (rows, 1, 1),
                    (128, 1, 1),
                    &mut args,
                    stream,
                );
            }
            let got = readback_bf16(&d_out, (rows * width) as usize);
            let mut want = vec![0.0f32; (rows * width) as usize];
            for r in 0..rows as usize {
                for c in 0..width as usize {
                    let mut acc = 0.0f32;
                    for k in 0..top_k as usize {
                        acc += w_f[r * top_k as usize + k]
                            * r_f[(r * top_k as usize + k) * width as usize + c];
                    }
                    want[r * width as usize + c] = acc;
                }
            }
            let cos = cosine(&got, &want);
            eprintln!("[K3 Gate A] pie_moe_combine_bf16: cos={cos:.6}");
            assert!(cos >= 0.9999, "pie_moe_combine_bf16 cos={cos}");
        }
    }
}
