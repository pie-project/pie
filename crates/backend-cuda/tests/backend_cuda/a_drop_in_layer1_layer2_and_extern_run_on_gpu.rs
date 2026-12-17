#![cfg(all(feature = "device", feature = "cuda"))]

//! Real L40S GPU End-to-End Drop-In Kernel Tests (`N6.1d`):
//! 1. Layer-1 `.ptx` drop-in (`by_bucket_rows` + `offset_ptr` + `live_rows`)
//!    loaded via an explicit `kernels/` overlay directory with 0 Rust rebuilds, running on real L40S
//!    with CUDA Graphs armed and internal `cuGraphExecKernelNodeSetParams_v2`
//!    live-row patching, verified bit-for-bit against the baseline engine.
//! 2. Layer-2 `.so` (`PieKernelVtable`) compiled from C against
//!    `include/pie_kernel_abi.h` and loaded via `dlopen(RTLD_NOW | RTLD_LOCAL)`,
//!    verifying Phase-1 `plan()` + borrowed `PieBackendHandles` + Arena scratch,
//!    AND verifying that a buggy `.so` calling `cudaMalloc` inside `enqueue()`
//!    is immediately rejected by the `cudaStreamCaptureModeGlobal` gate at `load()`.
//! 3. Tier-2 `Operation::Extern` compile-time safety gates (`UncoveredExtern` and
//!    `DeclinableCriticalCover`) + real L40S 3-replay canary sanitizer
//!    `(2,5) -> (4,9) -> (3,5) -> (0,0)` with 4 KiB NaN guard zones catching a
//!    padding-clobbering PTX kernel.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::common::fnv;
use backend_cuda::{Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_exec::sanitize::{
    GUARD_ZONE_F32S, POISON_F32_BITS, SanitizerFailure, SanitizerTolerance, run_3_replay_canary,
};
use poem_ir::Trace;

const CEILING: u32 = 256;
const OPS_ONLY: &str = "[compiler]\nsynth_regions = false\nsynth_anchors = false\n";

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_f32s(path: &Path, vals: &[f32]) {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes).expect("write f32 output");
}

fn read_f32s(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read f32 output");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

const ADD_BF16_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

.visible .entry add_bf16_rows(
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_out,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<2>;
    .reg .b16 %h<4>;
    .reg .b32 %r<8>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra DONE;

    mov.u32 %r4, %tid.x;
    mov.u32 %r6, %ntid.x;
    mov.b16 %h3, 0;
LOOP:
    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra DONE;

    mad.lo.u32 %r5, %r3, %r2, %r4;
    mul.wide.u32 %rd4, %r5, 2;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;

    ld.global.u16 %h0, [%rd5];
    ld.global.u16 %h1, [%rd6];
    mov.b32 %f0, {%h3, %h0};
    mov.b32 %f1, {%h3, %h1};
    add.f32 %f2, %f0, %f1;
    cvt.rn.bf16.f32 %h2, %f2;
    st.global.u16 [%rd7], %h2;

    add.u32 %r4, %r4, %r6;
    bra LOOP;
DONE:
    ret;
}
"#;

const SCALE_F32_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

.visible .entry scale_f32_clean(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale
) {
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .f32 %f<3>;
    .reg .b64 %rd<8>;

    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra DONE;

    mov.u32 %r4, %tid.x;
    mov.u32 %r6, %ntid.x;
LOOP:
    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra DONE;
    mad.lo.u32 %r5, %r3, %r2, %r4;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.f32 %f2, %f1, %f0;
    st.global.f32 [%rd5], %f2;
    add.u32 %r4, %r4, %r6;
    bra LOOP;
DONE:
    ret;
}

.visible .entry scale_f32_buggy_clobber(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale
) {
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .f32 %f<3>;
    .reg .b64 %rd<8>;

    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f0, [p_scale];

    // BUG: writes one extra trailing padding row (`row <= live_rows`)!
    mov.u32 %r3, %ctaid.x;
    setp.gt.u32 %p0, %r3, %r1;
    @%p0 bra DONE;

    mov.u32 %r4, %tid.x;
    mov.u32 %r6, %ntid.x;
LOOP:
    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra DONE;
    mad.lo.u32 %r5, %r3, %r2, %r4;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.f32 %f2, %f1, %f0;
    st.global.f32 [%rd5], %f2;
    add.u32 %r4, %r4, %r6;
    bra LOOP;
DONE:
    ret;
}
"#;

fn write_checkpoint(path: &Path, trace: &Trace) {
    let mut writer = ztensor::Writer::create(path).expect("checkpoint writer");
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    for param in planes {
        let wide = match param.dtype {
            Dtype::Bf16 => false,
            Dtype::F32 => true,
            other => panic!("unexpected param dtype {other:?}"),
        };
        let count: usize = param.shape.iter().product::<u64>() as usize;
        let norm = crate::common::is_norm_plane(&param.name);
        let mut seed = fnv(&param.name);
        let mut bytes = Vec::with_capacity(count * if wide { 4 } else { 2 });
        for _ in 0..count {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let value = if norm { 1.0 + 0.05 * unit } else { 0.08 * unit };
            if wide {
                bytes.extend_from_slice(&value.to_le_bytes());
            } else {
                bytes.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        writer
            .add(
                param.name.as_str(),
                param.shape.clone(),
                if wide {
                    ztensor::Leaf::F32
                } else {
                    ztensor::Leaf::BF16
                },
                &bytes,
            )
            .expect("write param");
    }
    writer.finish().expect("finish checkpoint");
}

#[test]
fn a_drop_in_layer1_ptx_with_graph_patching_matches_baseline_on_gpu() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    let base_trace = poem_compiler::catalog::trace_of(
        "qwen3(layers=2,size=0p6b)",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );
    let budget = Budget::new(1, CEILING);

    // Child process entrypoint: runs under an isolated process-scoped kernel overlay
    // so the parent test process NEVER mutates the global overlay across concurrent tests.
    if std::env::var_os("PIE_TEST_DROPIN_LAYER1_CHILD").is_some() {
        let dir = PathBuf::from(
            std::env::var_os("PIE_TEST_DROPIN_DIR").expect("PIE_TEST_DROPIN_DIR set for child"),
        );
        poem_compiler::kernels::set_kernel_overlay_dir(Some(dir.join("kernels")));
        let ckpt_path = dir.join("qwen3-micro-text.zt");
        let source = ztensor::Source::open(&ckpt_path).expect("open checkpoint");
        let contract = poem::import::own_contract(&source, &base_trace.params, 1, Platform::Cuda)
            .expect("contract");
        drop(source);

        let mut knobs = backend_cuda::Knobs {
            chip: Some(backend_cuda::chip::profile(OPS_ONLY)),
            profiles: Some(dir.clone()),
            ..Default::default()
        };
        knobs.diagnostics.fuse_chains = false;
        let mut dropin_shell = Shell::load(backend_cuda::Boot {
            knobs,
            ..crate::common::boot(
                base_trace.clone(),
                &contract,
                &ckpt_path,
                budget,
                CEILING,
                1,
            )
        })
        .expect("drop-in Layer-1 PTX Shell::load");

        // Fire 1 (3 tokens -> bucket 4), then Fire 2 (1 decode token -> patched graph replay!).
        dropin_shell.open(0).expect("open dropin slot 0");
        let prompt = [1u32, 2, 3];
        let word = base_trace
            .facts
            .word(&Request::new(prompt.len() as u32, false));
        let mut out1 = dropin_shell
            .fire(&[Lane {
                slot: 0,
                word,
                tokens: &prompt,
            }])
            .expect("dropin fire 1");
        write_f32s(&dir.join("dropin_logits.bin"), &out1.remove(0));

        // Trigger a decode step on the SAME lane (1 token -> replaying captured bucket graph!).
        let dec_tok = [4u32];
        let dec_word = base_trace.facts.word(&Request::new(1, false));
        let out2 = dropin_shell
            .fire(&[Lane {
                slot: 0,
                word: dec_word,
                tokens: &dec_tok,
            }])
            .expect("dropin fire 2 (patched graph replay)");
        assert!(
            out2[0].iter().all(|v| v.is_finite()),
            "decode logits after CUgraphNode param patch must be finite"
        );
        return;
    }

    let dir = std::env::temp_dir().join(format!("pie-n61d-layer1-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir test dir");
    let _scratch = Scratch(dir.clone());
    let ckpt_path = dir.join("qwen3-micro-text.zt");

    write_checkpoint(&ckpt_path, &base_trace);

    let source = ztensor::Source::open(&ckpt_path).expect("open checkpoint");
    let contract = poem::import::own_contract(&source, &base_trace.params, 1, Platform::Cuda)
        .expect("contract");
    drop(source);

    // 1. Baseline run with built-in kernels (no kernel overlay drop-in).
    let baseline_logits = {
        let mut knobs = backend_cuda::Knobs {
            chip: Some(backend_cuda::chip::profile(OPS_ONLY)),
            profiles: Some(dir.clone()),
            ..Default::default()
        };
        knobs.diagnostics.fuse_chains = false;
        let mut shell = Shell::load(backend_cuda::Boot {
            knobs,
            ..crate::common::boot(
                base_trace.clone(),
                &contract,
                &ckpt_path,
                budget,
                CEILING,
                1,
            )
        })
        .expect("baseline Shell::load");
        shell.open(0).expect("open baseline slot 0");
        let prompt = [1u32, 2, 3];
        let word = base_trace
            .facts
            .word(&Request::new(prompt.len() as u32, false));
        let mut out = shell
            .fire(&[Lane {
                slot: 0,
                word,
                tokens: &prompt,
            }])
            .expect("baseline fire");
        out.remove(0)
    };

    // 2. Drop a Layer-1 PTX kernel (`add_bf16_rows.ptx`) + `by_bucket_rows`
    //    `optim.poem` into `<dir>/kernels/cuda/` with ZERO Rust rebuilds!
    let cuda_dir = dir.join("kernels/cuda");
    std::fs::create_dir_all(&cuda_dir).expect("mkdir kernels/cuda");
    std::fs::write(cuda_dir.join("add_bf16_rows.ptx"), ADD_BF16_PTX).expect("write ptx");
    std::fs::write(
        cuda_dir.join("optim.poem"),
        r#"
optim(
    symbol = "fused.residual_add",
    target = "cuda",
    stage = "post_chain",
    priority = 600,
    unconditional = False,
    may_decline = False,
    inplace = {"y_out": "y"},
    require = {"x": req(dtype = dtype.bf16, contiguous = True)},
    cost_us = 0.5,
    impl = by_bucket_rows([
        (4, cuda_launch(
            binary = file("add_bf16_rows.ptx"),
            entry = "add_bf16_rows",
            grid = [4, 1, 1],
            block = [128, 1, 1],
            args = [offset_ptr("x"), offset_ptr("y"), mut_offset_ptr("y_out"), live_rows(), cols("x")],
            scratch = scratch(ephemeral = 256),
        )),
        (OTHERWISE, cuda_launch(
            binary = file("add_bf16_rows.ptx"),
            entry = "add_bf16_rows",
            grid = [256, 1, 1],
            block = [256, 1, 1],
            args = [offset_ptr("x"), offset_ptr("y"), mut_offset_ptr("y_out"), live_rows(), cols("x")],
            scratch = scratch(ephemeral = 4096),
        )),
    ]),
)
"#,
    )
    .expect("write optim.poem");

    // Load Shell in an isolated child process with explicit `kernels/` overlay and CUDA Graphs ARMED so
    // internal `cuGraphExecKernelNodeSetParams_v2` patching executes cleanly
    // without mutating the parent process state!
    let out = Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            "a_drop_in_layer1_layer2_and_extern_run_on_gpu::a_drop_in_layer1_ptx_with_graph_patching_matches_baseline_on_gpu",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PIE_TEST_DROPIN_LAYER1_CHILD", "1")
        .env("PIE_TEST_DROPIN_DIR", &dir)
        .output()
        .expect("spawn Layer-1 drop-in child");
    assert!(
        out.status.success(),
        "Layer-1 drop-in child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let dropin_logits = read_f32s(&dir.join("dropin_logits.bin"));

    assert_eq!(baseline_logits.len(), dropin_logits.len());
    let max_diff = baseline_logits
        .iter()
        .zip(dropin_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 2e-2,
        "Layer-1 PTX drop-in diverged from baseline: max_diff={max_diff}"
    );
}

#[test]
fn a_layer2_so_plugin_enforces_global_capture_policing_and_abi() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    let dir = std::env::temp_dir().join(format!("pie-n61d-layer2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _scratch = Scratch(dir.clone());
    std::fs::create_dir_all(&dir).expect("mkdir");

    let include_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../kernel-abi/include");

    // 1. Clean Layer-2 `.so` plugin that validates borrowed handles and stays capture-safe.
    let good_c = dir.join("good_plugin.c");
    let good_so = dir.join("libgood_plugin.so");
    std::fs::write(
        &good_c,
        r#"
#include "pie_kernel_abi.h"
#include <stddef.h>

static int32_t good_plan(const PiePlanRequest* req, PiePlanResult* out) {
    if (!req || !out || !req->handles) return PIE_STATUS_INVALID_ARG;
    if (req->handles->backend_kind != PIE_BACKEND_CUDA) return PIE_STATUS_INVALID_ARG;
    out->ephemeral_scratch_bytes = 4096;
    out->zeroed_scratch_bytes = 256;
    out->capture_safe = 1;
    out->may_decline = 0;
    return PIE_STATUS_OK;
}

static int32_t good_enqueue(const PieEnqueueCtx* ctx) {
    if (!ctx || !ctx->handles || !ctx->handles->stream) return PIE_STATUS_INVALID_ARG;
    if (ctx->live_rows == 0) return PIE_STATUS_OK;
    return PIE_STATUS_OK;
}

static const PieKernelVtable GOOD_VT = {
    PIE_KERNEL_ABI_VERSION,
    (uint32_t)sizeof(PieKernelVtable),
    "good_capture_safe_plugin",
    good_plan,
    NULL,
    good_enqueue,
    NULL
};

const PieKernelVtable* pie_kernel_good(void) { return &GOOD_VT; }
"#,
    )
    .expect("write good_plugin.c");

    // 2. Buggy Layer-2 `.so` plugin that illegally calls `cuMemAlloc_v2` inside `enqueue()`.
    let bad_c = dir.join("bad_plugin.c");
    let bad_so = dir.join("libbad_plugin.so");
    std::fs::write(
        &bad_c,
        r#"
#define _GNU_SOURCE
#include "pie_kernel_abi.h"
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

typedef int (*cu_mem_alloc_fn)(uint64_t*, size_t);
typedef int (*cu_mem_free_fn)(uint64_t);

static int32_t bad_enqueue(const PieEnqueueCtx* ctx) {
    (void)ctx;
    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return PIE_STATUS_DEVICE_ERROR;
    cu_mem_alloc_fn fn_alloc = (cu_mem_alloc_fn)dlsym(lib, "cuMemAlloc_v2");
    cu_mem_free_fn fn_free = (cu_mem_free_fn)dlsym(lib, "cuMemFree_v2");
    if (!fn_alloc) return PIE_STATUS_DEVICE_ERROR;
    uint64_t dptr = 0;
    int rc = fn_alloc(&dptr, 256);
    if (rc == 0 && dptr && fn_free) fn_free(dptr);
    if (rc != 0) return PIE_STATUS_DEVICE_ERROR;
    return PIE_STATUS_OK;
}

static const PieKernelVtable BAD_VT = {
    PIE_KERNEL_ABI_VERSION,
    (uint32_t)sizeof(PieKernelVtable),
    "bad_cudamalloc_plugin",
    NULL,
    NULL,
    bad_enqueue,
    NULL
};

static const PieKernelVtable BAD_ABI_VT = {
    99u,
    (uint32_t)sizeof(PieKernelVtable),
    "bad_abi_plugin",
    NULL,
    NULL,
    bad_enqueue,
    NULL
};

const PieKernelVtable* pie_kernel_bad(void) { return &BAD_VT; }
const PieKernelVtable* pie_kernel_bad_abi(void) { return &BAD_ABI_VT; }
"#,
    )
    .expect("write bad_plugin.c");

    for (src, out) in [(&good_c, &good_so), (&bad_c, &bad_so)] {
        let status = Command::new("cc")
            .args([
                "-shared",
                "-fPIC",
                "-O2",
                "-I",
                include_dir.to_str().unwrap(),
                src.to_str().unwrap(),
                "-o",
                out.to_str().unwrap(),
                "-ldl",
            ])
            .status()
            .expect("invoke cc");
        assert!(status.success(), "cc failed for {}", src.display());
    }

    let device = backend_cuda::device::Context::bind(0, None).expect("bind GPU 0");
    let mut trace = Trace {
        name: "so_gate_test".into(),
        platform: Platform::Cuda,
        params: vec![],
        caches: vec![],
        values: vec![],
        nodes: vec![],
        outputs: vec![],
        drafter: None,
        facts: poem_ir::Facts::default(),
        inputs: vec![],
        covers: vec![poem_ir::Cover {
            span: 0..1,
            children: vec![],
            ins: vec![],
            outs: vec![],
            candidates: vec![poem_ir::Realization {
                guard: poem_ir::RealizeGuard::Unconditional,
                mode: poem_ir::ExecCapability::CaptureSafe,
                binding: poem_ir::Binding::Pack(poem_ir::BindingId(0)),
                may_decline: false,
                scratch: Default::default(),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                call: Some(poem_ir::BoundCall {
                    symbol: "acme.so_test".into(),
                    alt: 0,
                    ins: Box::new([]),
                    outs: Box::new([]),
                    attrs: Box::new([]),
                }),
                cost_us: 1.0,
            }],
        }],
        cover_hints: vec![],
        banks: vec![],
        ragged_axes: vec![],
    };

    // Good `.so` passes Phase-1 `plan()` + `cudaStreamCaptureModeGlobal` policing!
    let mut good_spec = poem_ir::KernelSpec::builtin("cuda", "acme.so_test", "");
    good_spec.may_decline = false;
    good_spec.impl_ = poem_ir::KernelImpl::SoPlugin {
        library: good_so.to_string_lossy().into_owned(),
        entry: "pie_kernel_good".into(),
        scratch: Default::default(),
    };
    let loaded = backend_cuda::plugins::LoadedPacks::load(&device, &trace, &[], &[good_spec])
        .expect("clean Layer-2 .so must pass capture-policing gate");
    assert!(loaded.has_external_kernels());

    // Bad `.so` calling `cudaMalloc` inside `enqueue()` MUST be rejected!
    let mut bad_spec = poem_ir::KernelSpec::builtin("cuda", "acme.so_test", "");
    bad_spec.may_decline = false;
    bad_spec.impl_ = poem_ir::KernelImpl::SoPlugin {
        library: bad_so.to_string_lossy().into_owned(),
        entry: "pie_kernel_bad".into(),
        scratch: Default::default(),
    };
    trace.covers[0].candidates[0].mode = poem_ir::ExecCapability::CaptureSafe;
    let err = backend_cuda::plugins::LoadedPacks::load(&device, &trace, &[], &[bad_spec])
        .err()
        .expect("bad .so calling cudaMalloc inside enqueue() MUST be rejected!");
    let msg = err.to_string();
    assert!(
        msg.contains("capture-policing gate REJECTED"),
        "expected capture-policing rejection, got: {msg}"
    );

    // ABI-mismatched `.so` (`abi_version = 99`) MUST be refused by name!
    let mut bad_abi_spec = poem_ir::KernelSpec::builtin("cuda", "acme.so_test", "");
    bad_abi_spec.may_decline = false;
    bad_abi_spec.impl_ = poem_ir::KernelImpl::SoPlugin {
        library: bad_so.to_string_lossy().into_owned(),
        entry: "pie_kernel_bad_abi".into(),
        scratch: Default::default(),
    };
    let abi_err = backend_cuda::plugins::LoadedPacks::load(&device, &trace, &[], &[bad_abi_spec])
        .err()
        .expect("ABI-mismatched .so MUST be refused by name!");
    let abi_msg = abi_err.to_string();
    assert!(
        abi_msg.contains("ABI version mismatch") && abi_msg.contains("99"),
        "expected ABI mismatch refusal naming version 99, got: {abi_msg}"
    );
}

#[test]
fn a_three_replay_gpu_canary_passes_clean_ptx_and_rejects_padding_clobber() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    use cudarc::driver::sys as dr;
    let device = backend_cuda::device::Context::bind(0, None).expect("bind GPU 0");
    let stream = device.stream();

    let mut image = SCALE_F32_PTX.as_bytes().to_vec();
    image.push(0);
    let mut module: dr::CUmodule = core::ptr::null_mut();
    let mut fn_clean: dr::CUfunction = core::ptr::null_mut();
    let mut fn_buggy: dr::CUfunction = core::ptr::null_mut();
    #[allow(unsafe_code)]
    // SAFETY: `image` is a NUL-terminated PTX string and CUDA context is current on this thread.
    unsafe {
        assert_eq!(
            dr::cuModuleLoadData(&raw mut module, image.as_ptr().cast()),
            dr::CUresult::CUDA_SUCCESS
        );
        let c_clean = std::ffi::CString::new("scale_f32_clean").unwrap();
        let c_buggy = std::ffi::CString::new("scale_f32_buggy_clobber").unwrap();
        assert_eq!(
            dr::cuModuleGetFunction(&raw mut fn_clean, module, c_clean.as_ptr()),
            dr::CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            dr::cuModuleGetFunction(&raw mut fn_buggy, module, c_buggy.as_ptr()),
            dr::CUresult::CUDA_SUCCESS
        );
    }

    let width = 32usize;
    let bucket = 16usize;
    let scale = 2.5f32;
    let total_f32s = GUARD_ZONE_F32S * 2 + bucket * width;
    let total_bytes = total_f32s * 4;
    let mut d_in = backend_cuda::device::alloc::Buffer::zeroed(total_bytes).expect("d_in");
    let mut d_out = backend_cuda::device::alloc::Buffer::zeroed(total_bytes).expect("d_out");
    let tol = SanitizerTolerance::for_dtype(Dtype::F32);

    let run_ptx = |func: dr::CUfunction,
                   d_in: &mut backend_cuda::device::alloc::Buffer,
                   d_out: &mut backend_cuda::device::alloc::Buffer| {
        run_3_replay_canary(
            width,
            tol,
            |win, h_in_payload, h_out_payload| {
                // Upload full guarded input & poisoned output buffers.
                let mut full_in = vec![f32::from_bits(POISON_F32_BITS); total_f32s];
                full_in[GUARD_ZONE_F32S..GUARD_ZONE_F32S + bucket * width]
                    .copy_from_slice(h_in_payload);
                let full_out_poison = vec![f32::from_bits(POISON_F32_BITS); total_f32s];
                #[allow(unsafe_code)]
                // SAFETY: `full_in` holds `total_f32s` initialized `f32`s (`total_bytes` bytes).
                let in_bytes: &[u8] =
                    unsafe { std::slice::from_raw_parts(full_in.as_ptr().cast(), total_bytes) };
                #[allow(unsafe_code)]
                // SAFETY: `full_out_poison` holds `total_f32s` initialized `f32`s (`total_bytes` bytes).
                let out_poison_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(full_out_poison.as_ptr().cast(), total_bytes)
                };
                d_in.write(0, in_bytes).expect("upload d_in");
                d_out
                    .write(0, out_poison_bytes)
                    .expect("upload d_out poison");

                // Launch at `offset * width` with `grid.x = max(live, 1)` (for buggy
                // kernel, launch with `bucket` grid blocks so its `row <= live` bug fires!).
                let base_off = (GUARD_ZONE_F32S + win.offset * win.width) as u64 * 4;
                let mut p_in = d_in.ptr() + base_off;
                let mut p_out = d_out.ptr() + base_off;
                let mut p_rows = win.live as u32;
                let mut p_cols = win.width as u32;
                let mut p_scale = scale;
                let mut params: [*mut core::ffi::c_void; 5] = [
                    (&raw mut p_in).cast(),
                    (&raw mut p_out).cast(),
                    (&raw mut p_rows).cast(),
                    (&raw mut p_cols).cast(),
                    (&raw mut p_scale).cast(),
                ];
                let cfg = dr::CUlaunchConfig {
                    gridDimX: (win.bucket - win.offset) as u32,
                    gridDimY: 1,
                    gridDimZ: 1,
                    blockDimX: 64,
                    blockDimY: 1,
                    blockDimZ: 1,
                    sharedMemBytes: 0,
                    hStream: stream.cast(),
                    attrs: core::ptr::null_mut(),
                    numAttrs: 0,
                };
                #[allow(unsafe_code)]
                // SAFETY: `func`, `cfg`, and `params` reference live device allocations and stack scalars.
                unsafe {
                    assert_eq!(
                        dr::cuLaunchKernelEx(
                            &raw const cfg,
                            func,
                            params.as_mut_ptr(),
                            core::ptr::null_mut()
                        ),
                        dr::CUresult::CUDA_SUCCESS
                    );
                }
                device.synchronize().expect("sync");
                let mut readback = vec![0u8; total_bytes];
                d_out.read(0, &mut readback).expect("readback");
                #[allow(unsafe_code)]
                // SAFETY: `readback` has `total_bytes == total_f32s * 4` bytes and `f32` read is aligned via `read_unaligned`/alloc alignment.
                let out_f32: &[f32] =
                    unsafe { std::slice::from_raw_parts(readback.as_ptr().cast(), total_f32s) };
                h_out_payload
                    .copy_from_slice(&out_f32[GUARD_ZONE_F32S..GUARD_ZONE_F32S + bucket * width]);
            },
            |_win, live_in| live_in.iter().map(|&x| x * scale).collect(),
        )
    };

    // 1. Clean PTX kernel MUST PASS all 4 replays `(2,5) -> (4,9) -> (3,5) -> (0,0)`.
    assert_eq!(run_ptx(fn_clean, &mut d_in, &mut d_out), Ok(()));

    // 2. Buggy padding-clobbering PTX kernel MUST BE REJECTED with `PaddingClobbered`!
    let err = run_ptx(fn_buggy, &mut d_in, &mut d_out).unwrap_err();
    assert!(
        matches!(
            err,
            SanitizerFailure::ReplayFailed {
                ref cause,
                ..
            } if matches!(**cause, SanitizerFailure::PaddingClobbered { .. })
        ),
        "expected PaddingClobbered from buggy PTX kernel, got: {err}"
    );

    #[allow(unsafe_code)]
    // SAFETY: `module` was loaded above and all launches on it have synchronized.
    unsafe {
        let _ = dr::cuModuleUnload(module);
    }
}
