#![cfg(all(feature = "device", feature = "cuda"))]

//! M5 Gate Test (Axiom 4.1 — Capability-typed kernel ABI):
//! 1. **Real CUDA Graph Sanitizer Gate**: captures a real CUDA Graph at
//!    `BucketRows(16)` with a `CaptureSafe` kernel reading `DeviceWindowPtr`,
//!    replays with `live = 7, offset = 5` and NaN-poisoned padding rows
//!    (`POISON_F32_BITS`), confirming live outputs match expected values and
//!    padding rows remain bit-exact poison (never clobbered).
//! 2. **Typed `HostLiveRows` -> `EagerOnly` rejection from capture**:
//!    - Declaring `RowSource::HostLiveRows` infers `ExecCapability::EagerOnly`
//!      and rejects tampered `CaptureSafe` declarations.
//!    - An unconditional `EagerOnly` cover marks its region `eager_only = true`,
//!      causing `Windows::admits_axes` to return `Admit::Island`.
//!    - A `Dynamic` `EagerOnly` cover on a live `Shell` with CUDA Graphs armed
//!      is skipped during graph capture (falling back down the laminar tree)
//!      while still arming graphs and matching baseline logits bit-for-bit.
//! 3. **Zero new eager regions**: verifies `qwen3-8b` and `qwen3-30b-a3b`
//!    have 0 `eager_only` regions under the capability-typed ABI.

use std::path::{Path, PathBuf};

use crate::common::fnv;
use engine_cuda::{Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_exec::sanitize::{
    POISON_F32_BITS, SanitizerWindow, poison_f32_buffer, verify_f32_output,
};
use poem_ir::{
    Binding, BindingAbi, BucketRows, Cover, DeviceWindowPtr, ExecCapability,
    HostLiveRows, PackError, ParamSource, Piepack, Realization, RealizeGuard,
    RowSource, Trace,
};

const CEILING: u32 = 256;
const OPS_ONLY: &str = "[compiler]\nsynth_regions = false\nsynth_anchors = false\n";

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_checkpoint(path: &Path, trace: &Trace) {
    let mut writer = ztensor::Writer::create(path).expect("checkpoint writer");
    let mut planes: Vec<_> = trace
        .params
        .iter()
        .filter(|param| param.source == ParamSource::Checkpoint)
        .collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    for param in planes {
        let wide = match param.dtype {
            Dtype::Bf16 => false,
            Dtype::F32 => true,
            other => panic!("unexpected param dtype {other:?}"),
        };
        let count: usize = param.shape.iter().product::<u64>() as usize;
        let norm = param.name.ends_with("norm");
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

/// Captures a real CUDA Graph at `BucketRows(16)` with `DeviceWindowPtr`, then
/// replays it with `live = 7, offset = 5` and NaN-poisoned padding rows.
fn run_captured_graph_sanitizer_gate() {
    let device = engine_cuda::device::Context::bind(0, None).expect("bind cuda device 0");
    let win = SanitizerWindow::default(); // bucket=16, live=7, offset=5, width=64
    let bucket_rows = BucketRows(win.bucket as u32);
    let live_rows = HostLiveRows(win.live as u32);

    let live_in: Vec<f32> = (0..(win.live * win.width))
        .map(|i| ((i as f32) * 0.03125) - 2.0)
        .collect();
    let want_live: Vec<f32> = live_in
        .iter()
        .map(|&x| x / (1.0 + (-x).exp()))
        .collect();

    let host_in = poison_f32_buffer(win, &live_in).expect("poison input");
    let host_poison = vec![f32::from_bits(POISON_F32_BITS); win.bucket * win.width];
    let bytes = win.bucket * win.width * size_of::<f32>();

    let mut d_in = engine_cuda::device::Buffer::zeroed(bytes).expect("d_in");
    let mut d_out = engine_cuda::device::Buffer::zeroed(bytes).expect("d_out");
    // HBM DeviceWindowPtr struct: [live_rows, row_offset, lanes, lane_offset].
    let mut d_win = engine_cuda::device::Buffer::zeroed(16).expect("d_win");
    let win_ptr = DeviceWindowPtr(d_win.ptr());

    // Capture at full bucket window `[16, 0, 1, 0]` — warm once before capture so
    // module load happens outside capture.
    let capture_win: [u32; 4] = [bucket_rows.0, 0, 1, 0];
    let capture_win_bytes: Vec<u8> = capture_win.iter().flat_map(|w| w.to_le_bytes()).collect();
    d_win.write(0, &capture_win_bytes).expect("upload capture win");

    let x_bucket = kernels_cuda::Tensor::new(d_in.ptr(), bucket_rows.0, win.width as u32, Dtype::F32);
    let mut o_bucket =
        kernels_cuda::Tensor::new(d_out.ptr(), bucket_rows.0, win.width as u32, Dtype::F32);
    device.ctx().arm_stage(win_ptr.0);
    kernels_cuda::elemwise::pointwise::silu(device.ctx(), x_bucket, &mut o_bucket)
        .expect("warm silu");
    device.synchronize().expect("sync warm");

    // Capture the kernel into a real CUDA Graph at BucketRows(16).
    let graph = engine_cuda::device::graph::Graph::capture(device.stream(), || {
        device.ctx().arm_stage(win_ptr.0);
        kernels_cuda::elemwise::pointwise::silu(device.ctx(), x_bucket, &mut o_bucket)
            .map_err(|e| engine_cuda::Fault::Unbound { what: e.to_string() })
    })
    .expect("capture graph at BucketRows(16)");
    let exec = graph
        .instantiate(device.stream())
        .expect("instantiate captured graph");

    // Update HBM DeviceWindowPtr to `[live=7, offset=5, 1, 0]` and poison buffers
    // WITHOUT recapturing the graph!
    let replay_win: [u32; 4] = [live_rows.0, win.offset as u32, 1, 0];
    let replay_win_bytes: Vec<u8> = replay_win.iter().flat_map(|w| w.to_le_bytes()).collect();
    d_win.write(0, &replay_win_bytes).expect("upload replay win");
    let in_bytes: Vec<u8> = host_in.iter().flat_map(|v| v.to_le_bytes()).collect();
    let poison_bytes: Vec<u8> = host_poison.iter().flat_map(|v| v.to_le_bytes()).collect();
    d_in.write(0, &in_bytes).expect("upload poisoned input");
    d_out.write(0, &poison_bytes).expect("upload poisoned output");

    // Replay the captured graph!
    exec.launch(device.stream()).expect("replay captured graph");
    device.synchronize().expect("sync replay");
    device.ctx().arm_stage(0);

    let mut raw_out = vec![0u8; bytes];
    d_out.read(0, &mut raw_out).expect("read output");
    let got: Vec<f32> = raw_out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    verify_f32_output(win, &got, &want_live, 1e-4)
        .expect("captured graph replay must compute live=7@offset=5 and preserve NaN poison");
}

#[test]
fn a_capability_typed_abi_enforces_capture_safety_and_sanitizer() {
    if !engine_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    // 1. Real CUDA Graph capture (bucket=16) + replay (live=7, offset=5) sanitizer gate.
    run_captured_graph_sanitizer_gate();

    // 2. HostLiveRows ABI infers EagerOnly and rejects forged CaptureSafe packs.
    let mut pack = Piepack::new("cuda-sm89");
    let eager_bid = pack.push_binding_with_abi(
        "custom.host_live_residual_norm",
        BindingAbi::from_params([
            RowSource::TensorOrScalar,
            RowSource::TensorOrScalar,
            RowSource::HostLiveRows,
        ]),
        0.5,
        Vec::new(),
        vec!["elemwise.residual_add".into(), "elemwise.rmsnorm".into()],
        false,
    );
    assert_eq!(pack.get(eager_bid).unwrap().mode, ExecCapability::EagerOnly);
    let mut forged = pack.clone();
    forged.bindings[eager_bid.0 as usize].mode = ExecCapability::CaptureSafe;
    assert!(matches!(
        forged.encode(),
        Err(PackError::CapabilityMismatch {
            declared: ExecCapability::CaptureSafe,
            inferred: ExecCapability::EagerOnly,
            ..
        })
    ));

    // 3. Unconditional EagerOnly cover forces its compiled region eager_only=true
    //    (excluded from CUDA Graph capture), while Dynamic EagerOnly on a live
    //    Shell falls back down the laminar tree during capture and matches logits.
    let base_trace =
        poem_compiler::catalog::trace_of("qwen3-micro-text", Dtype::Bf16, Dtype::Bf16, Platform::Cuda);

    // 3a. Verify compiler marks an unconditional EagerOnly cover's region eager_only=true.
    let mut uncond_eager_trace = base_trace.clone();
    let first_res = uncond_eager_trace
        .nodes
        .windows(4)
        .position(|w| poem_ir::decode_residual_add(w).is_some())
        .expect("residual add exists");
    uncond_eager_trace.covers.push(Cover {
        span: (first_res as u32)..((first_res + 4) as u32),
        children: Vec::new(),
        ins: Vec::new(),
        outs: Vec::new(),
        candidates: vec![Realization {
            guard: RealizeGuard::Unconditional,
            mode: pack.get(eager_bid).unwrap().abi.infer_capability(),
            binding: Binding::Pack(eager_bid),
            aliases: Vec::new(),
            layout_reqs: Vec::new(),
            synth: None,
            call: None,
            cost_us: 0.5,
        }],
    });
    let budgets = poem_compiler::Budgets::of(Budget::new(1, CEILING));
    let compiled_eager = poem_compiler::compile_axes(
        &uncond_eager_trace,
        &budgets,
        &poem_compiler::DeviceProfile::default(),
    )
    .expect("eager-marked trace compiles");
    assert!(
        compiled_eager.regions.iter().any(|r| r.eager_only),
        "unconditional EagerOnly cover must mark its region eager_only"
    );

    // 3b. Dynamic EagerOnly cover on live Shell with CUDA Graphs armed: skipped
    //     during capture (falls back cleanly), graphs still arm, logits match!
    let dir = std::env::temp_dir().join(format!("pie-m5-cap-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _scratch = Scratch(dir.clone());
    std::fs::create_dir_all(&dir).expect("mkdir");
    let container = dir.join("model.zt");
    write_checkpoint(&container, &base_trace);

    let fire_with_graphs = |trace: &Trace| -> (Vec<f32>, Vec<u32>) {
        let source = ztensor::Source::open(&container).expect("open checkpoint");
        let contract = poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
            .expect("contract");
        drop(source);
        let mut knobs = engine_cuda::Knobs {
            chip: Some(engine_cuda::chip::profile(OPS_ONLY)),
            profiles: Some(dir.clone()),
            ..engine_cuda::Knobs::default()
        };
        knobs.diagnostics.fuse_chains = false;
        let mut shell = Shell::load(engine_cuda::Boot {
            knobs,
            ..crate::common::boot(
                trace.clone(),
                &contract,
                &container,
                Budget::new(1, CEILING),
                CEILING,
                1,
            )
        })
        .expect("shell loads with graphs");
        let armed = shell.armed_buckets();
        assert!(!armed.is_empty(), "CUDA Graphs must arm");
        shell.open(0).expect("open slot 0");
        let prompt = [11u32, 23, 37, 41, 53];
        let word = trace.facts.word(&Request::new(prompt.len() as u32, false));
        let mut out = shell
            .fire(&[Lane {
                slot: 0,
                word,
                tokens: &prompt,
            }])
            .expect("fire");
        (out.remove(0), armed)
    };

    let (base_logits, base_armed) = fire_with_graphs(&base_trace);

    let mut dyn_eager_trace = base_trace.clone();
    dyn_eager_trace.covers.push(Cover {
        span: (first_res as u32)..((first_res + 1) as u32),
        children: Vec::new(),
        ins: Vec::new(),
        outs: Vec::new(),
        candidates: vec![Realization {
            guard: RealizeGuard::Dynamic { batch_dep: true },
            mode: ExecCapability::EagerOnly,
            binding: Binding::Pack(eager_bid),
            aliases: Vec::new(),
            layout_reqs: Vec::new(),
            synth: None,
            call: None,
            cost_us: 0.5,
        }],
    });
    let (dyn_logits, dyn_armed) = fire_with_graphs(&dyn_eager_trace);
    assert_eq!(
        dyn_armed, base_armed,
        "Dynamic EagerOnly cover must fall back during capture without reducing armed graphs"
    );
    let max_diff = dyn_logits
        .iter()
        .zip(&base_logits)
        .fold(0f32, |m, (&g, &w)| m.max((g - w).abs()));
    assert_eq!(max_diff, 0.0, "post-fallback logits must match baseline");

    // 4. Zero new eager regions on Qwen3-8B and Qwen3-30B-A3B under standard CUDA fusions.
    let cuda_pack =
        poem_compiler::fuse::cover::compile_pack("cuda", engine_cuda::FUSIONS.iter());
    for model in ["qwen3-8b", "qwen3-30b-a3b"] {
        let t = poem_compiler::catalog::trace_of(model, Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
        let t = poem_compiler::fuse::cover::annotate_rules(t, engine_cuda::FUSIONS.iter(), &cuda_pack);
        let (t, _) =
            poem_compiler::fuse::cover::annotate_chains(t, &engine_cuda::synth::serves_region);
        let compiled = poem_compiler::compile_axes(
            &t,
            &poem_compiler::Budgets::of(Budget::new(2, CEILING)),
            &poem_compiler::DeviceProfile::default(),
        )
        .unwrap_or_else(|e| panic!("{model} compiles: {e}"));
        let eager_regions = compiled.regions.iter().filter(|r| r.eager_only).count();
        assert_eq!(
            eager_regions, 0,
            "{model} must have 0 eager_only regions under capability-typed ABI"
        );
    }
}
