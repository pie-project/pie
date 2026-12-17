#![cfg(all(feature = "device", feature = "cuda"))]

//! Poem 3.0 Phase 4 live-GPU end-to-end continual synthesis & hot-swap test:
//! 1. Boots `qwen3(layers=2,size=0p6b)` with `synth_regions = false` (`synth_anchors = false`),
//!    CUDA Graphs armed, and captures baseline prefill + decode logits & `cover_fingerprint`.
//! 2. Profiles uncovered canonical subgraphs with [`poem_exec::profile::profile_uncovered`].
//! 3. Synthesizes `Binding::SynthRegion` covers out of band, loads `Regions`, and validates a
//!    live GPU kernel through the **NaN-Padded Sanitizer Graduation Gate**
//!    (`bucket = 16 -> live = 7, offset = 5`, `POISON_F32_BITS`), confirming both graduation
//!    of a clean kernel and rejection of a padding-clobbering kernel.
//! 4. Confirms [`Shell::reload_plan`] atomically rejects:
//!    - a changed weight [`poem_ir::LayoutReq`] (no mid-flight weight repacking), and
//!    - an Arena footprint exceeding the existing reservation (no mid-flight VRAM reallocation),
//!      leaving the live shell completely untouched.
//! 5. Commits the valid [`Shell::reload_plan`] at a step boundary, verifying:
//!    - `PlanDigest` and `Shell::cover_fingerprint()` bump,
//!    - armed Graph buckets selectively re-arm,
//!    - uncovered hotspots drop after reload, and
//!    - post-reload prefill + decode logits match the pre-reload baseline on real L40S hardware.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use backend_cuda::{Boot, Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_exec::profile::profile_uncovered;
use poem_exec::sanitize::{
    POISON_F32_BITS, SanitizerFailure, SanitizerWindow, poison_f32_buffer, verify_f32_output,
};
use poem_ir::{LayoutReq, Trace};

const PAGE: u32 = 16;
const TOKENS: u32 = 256;
const DECODES: usize = 4;
const OPS_ONLY: &str = "[compiler]\nsynth_regions = false\nsynth_anchors = false\n";

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The covers' parent links again from their spans, after a `retain`
/// renumbered them: what is left of a laminar forest is laminar, and each
/// cover is the child of the smallest cover that strictly holds it.
fn relink(covers: &mut [poem_ir::Cover]) {
    let spans: Vec<std::ops::Range<u32>> = covers.iter().map(|c| c.span.clone()).collect();
    for cover in covers.iter_mut() {
        cover.children.clear();
    }
    for (child, span) in spans.iter().enumerate() {
        let parent = spans
            .iter()
            .enumerate()
            .filter(|&(_, outer)| {
                outer.start <= span.start && span.end <= outer.end && outer != span
            })
            .min_by_key(|&(_, outer)| outer.end - outer.start)
            .map(|(at, _)| at);
        if let Some(parent) = parent {
            covers[parent]
                .children
                .push(poem_ir::CoverId(u32::try_from(child).expect("a cover id")));
        }
    }
    for cover in covers.iter_mut() {
        cover.children.sort_by_key(|id| spans[id.0 as usize].start);
    }
}

fn fnv(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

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

fn argmax(logits: &[f32]) -> u32 {
    let (at, _) = logits
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(at, best), (i, &v)| {
            if v > best { (i, v) } else { (at, best) }
        });
    u32::try_from(at).expect("vocab index")
}

fn step_slot(shell: &mut Shell, trace: &Trace, slot: u32, tokens: &[u32]) -> Vec<f32> {
    let word = trace.facts.word(&Request::new(
        u32::try_from(tokens.len()).expect("count"),
        false,
    ));
    let mut rows = shell
        .fire(&[Lane { slot, word, tokens }])
        .expect("step fires");
    rows.swap_remove(0)
}

fn run_nan_padded_gpu_sanitizer_gate() {
    let device = backend_cuda::device::Context::bind(0, None).expect("bind cuda device 0");
    let win = SanitizerWindow::default(); // bucket = 16, live = 7, offset = 5, width = 64
    let live_in: Vec<f32> = (0..(win.live * win.width))
        .map(|i| ((i as f32) * 0.03125) - 2.0)
        .collect();
    let want_live: Vec<f32> = live_in.iter().map(|&x| x / (1.0 + (-x).exp())).collect();

    let host_in = poison_f32_buffer(win, &live_in).expect("poison input");
    let host_poison = vec![f32::from_bits(POISON_F32_BITS); win.bucket * win.width];
    let bytes = win.bucket * win.width * size_of::<f32>();

    let mut d_in = backend_cuda::device::Buffer::zeroed(bytes).expect("d_in");
    let mut d_out = backend_cuda::device::Buffer::zeroed(bytes).expect("d_out");
    let in_bytes: Vec<u8> = host_in.iter().flat_map(|v| v.to_le_bytes()).collect();
    let poison_bytes: Vec<u8> = host_poison.iter().flat_map(|v| v.to_le_bytes()).collect();
    d_in.write(0, &in_bytes).expect("upload input");
    d_out.write(0, &poison_bytes).expect("upload poison output");

    // Launch ONLY over the live slice `offset..(offset + live)` via byte offset pointer.
    let row_bytes = (win.width * size_of::<f32>()) as u64;
    let live_offset_bytes = (win.offset as u64) * row_bytes;
    let x_live = backend_cuda::kernels_cuda::Tensor::new(
        d_in.ptr() + live_offset_bytes,
        win.live as u32,
        win.width as u32,
        Dtype::F32,
    );
    let mut o_live = backend_cuda::kernels_cuda::Tensor::new(
        d_out.ptr() + live_offset_bytes,
        win.live as u32,
        win.width as u32,
        Dtype::F32,
    );
    backend_cuda::kernels_cuda::elemwise::pointwise::silu(device.ctx(), x_live, &mut o_live)
        .expect("silu live slice");
    device.synchronize().expect("sync sanitizer launch");

    let mut raw_out = vec![0u8; bytes];
    d_out.read(0, &mut raw_out).expect("read output");
    let got_clean: Vec<f32> = raw_out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    verify_f32_output(win, &got_clean, &want_live, 1e-4)
        .expect("clean kernel passes NaN-padded sanitizer graduation gate");

    // Now simulate a broken kernel that freezes host row count (`bucket = 16`)
    // and overwrites padding rows: gate MUST reject with PaddingClobbered!
    d_out.write(0, &poison_bytes).expect("reset poison output");
    let x_bad = backend_cuda::kernels_cuda::Tensor::new(
        d_in.ptr(),
        win.bucket as u32,
        win.width as u32,
        Dtype::F32,
    );
    let mut o_bad = backend_cuda::kernels_cuda::Tensor::new(
        d_out.ptr(),
        win.bucket as u32,
        win.width as u32,
        Dtype::F32,
    );
    backend_cuda::kernels_cuda::elemwise::pointwise::silu(device.ctx(), x_bad, &mut o_bad)
        .expect("bad silu full bucket");
    device.synchronize().expect("sync bad launch");

    d_out.read(0, &mut raw_out).expect("read bad output");
    let got_bad: Vec<f32> = raw_out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let err = verify_f32_output(win, &got_bad, &want_live, 1e-4)
        .expect_err("padding-clobbering kernel must fail graduation gate");
    assert!(
        matches!(err, SanitizerFailure::PaddingClobbered { .. }),
        "expected PaddingClobbered, got {err:?}"
    );
}

#[test]
fn a_piepack_hot_swaps_at_step_boundary_after_sanitizer_gate() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    // 1. Verify out-of-band NaN-padded GPU Sanitizer Graduation Gate.
    run_nan_padded_gpu_sanitizer_gate();

    // 2. Boot `qwen3(layers=2,size=0p6b)` with synth_regions off (uncovered chains).
    let model = "qwen3(layers=2,size=0p6b)";
    let base_trace =
        poem_compiler::catalog::trace_of(model, Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
    let dir = std::env::temp_dir().join(format!("pie-hotswap-{model}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _scratch = Scratch(dir.clone());
    std::fs::create_dir_all(&dir).expect("mkdir");
    let container = dir.join("model.zt");
    write_checkpoint(&container, &base_trace);
    let source = ztensor::Source::open(&container).expect("open checkpoint");
    let contract = poem::import::own_contract(&source, &base_trace.params, 1, Platform::Cuda)
        .expect("contract");
    drop(source);

    let mut shell = Shell::load(Boot {
        trace: base_trace.clone(),
        contract: &contract,
        checkpoint: &container,
        budget: Budget::new(2, TOKENS),
        patches: None,
        voxels: None,
        page_size: PAGE,
        context: 2 * TOKENS,
        slots: 3,
        kv_budget: Some(backend_cuda::store::KvSize::Bytes(crate::POOL)),
        allowance: engine::Allowance::WHOLE,
        context_declared: false,
        ordinal: 0,
        knobs: backend_cuda::Knobs {
            chip: Some(backend_cuda::chip::profile(OPS_ONLY)),
            profiles: Some(dir.clone()),
            ..backend_cuda::Knobs::default()
        },
        cache_dir: None,
        runahead: engine::runahead::Runahead::F1,
        residency: backend_cuda::experts::Plan::default(),
        world: backend_cuda::World::default(),
        expert: backend_cuda::World::default(),
        comm: core::ptr::null_mut(),
        steps: engine::StepRules::runtime(),
    })
    .expect("initial shell loads");

    assert!(
        shell.regions().is_empty(),
        "baseline loads without synth regions"
    );
    let old_digest = shell.plan_digest();
    let old_fp = shell.cover_fingerprint();
    assert!(
        old_fp.contains(&old_digest.to_hex()),
        "cover_fingerprint must carry active PlanDigest"
    );

    // 3. Run baseline prefill + greedy decode on slot 0.
    let prompt: Vec<u32> = (0..37u32).map(|t| (t * 7 + 11) % 1000).collect();
    shell.open(0).expect("open slot 0");
    let mut baseline = vec![step_slot(&mut shell, &base_trace, 0, &prompt)];
    let mut greedy_tokens = Vec::with_capacity(DECODES);
    for _ in 0..DECODES {
        let next = argmax(baseline.last().expect("baseline step"));
        greedy_tokens.push(next);
        baseline.push(step_slot(&mut shell, &base_trace, 0, &[next]));
    }

    // 4. Profile uncovered canonical subgraphs on the live trace.
    let hotspots_before = profile_uncovered(shell.trace(), 1);
    assert!(
        !hotspots_before.is_empty(),
        "uncovered profiler should discover recurring uncovered subgraphs before synthesis"
    );
    let uncovered_ops_before: usize = hotspots_before.iter().map(|h| h.total_ops()).sum();

    // 5. Out-of-band continual synthesis: retain all in-place residual & RoPE
    //    covers while releasing layer-0 `input_layernorm` and `fused.glu` covers
    //    so `annotate_chains` synthesizes real `Binding::SynthRegion` kernels
    //    (`embed + rmsnorm` and `swiglu`) strictly within the reserved Arena ceiling.
    let synth_catalog = poem_compiler::kernels::builtin_catalog(backend_cuda::KERNEL_TARGET);
    let mut clean_trace = shell.trace().clone();
    clean_trace.covers.retain(|c| {
        let drop_it = c.candidates.iter().any(|cand| {
            cand.call.as_ref().is_some_and(|call| {
                matches!(
                    call.symbol.as_str(),
                    "fused.glu" | "fused.residual_add_rmsnorm"
                )
            })
        });
        let is_first_norm = c.span.start <= 2;
        !drop_it && !is_first_norm
    });
    relink(&mut clean_trace.covers);
    let (chained_trace, regions_map) = poem_compiler::fuse::cover::annotate_chains(
        clean_trace,
        &backend_cuda::synth::serves_region,
    );
    let proposed_trace = poem_compiler::fuse::select::annotate_specs_where(
        chained_trace,
        &synth_catalog,
        |s| s.stage == poem_ir::KernelStage::PostChain,
        &BTreeMap::new(),
    );
    assert!(
        !regions_map.is_empty(),
        "continual synthesis should discover synth regions on qwen3(layers=2,size=0p6b)"
    );
    let proposed_regions = backend_cuda::synth::Regions::load(
        &proposed_trace,
        &regions_map,
        &BTreeMap::new(),
        &shell.tuning(),
    )
    .expect("synthesized regions compile and load");
    let mut specs_v2 = shell.specs().to_vec();
    if let Some(first_sym) = proposed_trace
        .covers
        .iter()
        .flat_map(|c| c.candidates.iter())
        .find_map(|cand| cand.call.as_ref().map(|c| c.symbol.clone()))
        && let Some(spec) = specs_v2.iter_mut().find(|s| s.symbol == first_sym)
    {
        spec.impl_hash = [0x42; 32];
    }
    let profile = poem_compiler::DeviceProfile::default();
    let proposed_compiled = poem_compiler::compile_axes(&proposed_trace, shell.budgets(), &profile)
        .expect("proposed trace compiles");

    // 6a. Negative test: changed weight LayoutReq MUST be rejected without mutating shell.
    if let Some(weight_val) = proposed_trace
        .values
        .iter()
        .position(|d| matches!(d.def, poem_ir::Def::Weight(_)))
    {
        let mut bad_layout_trace = proposed_trace.clone();
        if let Some(first_cover) = bad_layout_trace.covers.first_mut() {
            let idx = first_cover.ins.len() as u8;
            first_cover.ins.push(poem_ir::ValueId(weight_val as u32));
            if let Some(cand) = first_cover.candidates.first_mut() {
                cand.layout_reqs.push((idx, LayoutReq::U4g64Tiled));
            }
        }
        let err = shell
            .reload_plan(
                specs_v2.clone(),
                bad_layout_trace,
                proposed_compiled.clone(),
                backend_cuda::synth::Regions::default(),
            )
            .expect_err("changed LayoutReq must be rejected");
        assert!(
            err.to_string().contains("LayoutReq") || err.to_string().contains("layout changed"),
            "unexpected error: {err}"
        );
        assert_eq!(shell.plan_digest(), old_digest);
    }

    // 6b. Negative test: oversized Arena MUST be rejected without mutating shell.
    let mut bad_arena_compiled = proposed_compiled.clone();
    bad_arena_compiled.arena.bytes = u64::MAX / 2;
    let err = shell
        .reload_plan(
            specs_v2.clone(),
            proposed_trace.clone(),
            bad_arena_compiled,
            backend_cuda::synth::Regions::default(),
        )
        .expect_err("oversized arena must be rejected");
    assert!(
        err.to_string().contains("arena"),
        "unexpected arena error: {err}"
    );
    assert_eq!(shell.plan_digest(), old_digest);

    // 6c. Negative test (Finding 2 + Finding 3): reload with the SAME specs
    //     but new `Binding::SynthRegion` covers and an empty `Regions::default()`.
    //     Finding 2 must still schedule bucket re-arming (because covers/arena
    //     changed), which then fails inside `rearm_bucket` when the missing
    //     region kernel is dispatched. Finding 3 must roll back ALL fields and
    //     restore every parked CUDA Graph bucket so the shell continues serving
    //     baseline logits cleanly.
    let armed_before = shell.armed_buckets();
    let err = shell
        .reload_plan(
            shell.specs().to_vec(),
            proposed_trace.clone(),
            proposed_compiled.clone(),
            backend_cuda::synth::Regions::default(),
        )
        .expect_err("re-arming with missing synthesized regions must fail");
    assert!(
        !err.to_string().contains("ReloadPlan refused"),
        "expected failure during rearm_bucket (post-validation), got: {err}"
    );
    assert_eq!(shell.plan_digest(), old_digest);
    assert_eq!(shell.cover_fingerprint(), old_fp);
    assert!(shell.regions().is_empty());
    assert_eq!(shell.armed_buckets(), armed_before);

    // Confirm the rolled-back shell still serves the baseline prefill accurately
    // using its restored pre-reload CUDA Graphs!
    shell.open(1).expect("open slot 1 after rollback");
    let after_rollback = step_slot(&mut shell, &base_trace, 1, &prompt);
    let rollback_diff = after_rollback
        .iter()
        .zip(&baseline[0])
        .fold(0f32, |m, (&g, &w)| m.max((g - w).abs()));
    assert!(
        rollback_diff == 0.0,
        "rolled-back shell diverged from pre-reload baseline by {rollback_diff}"
    );

    // 7a. Same-spec hot-swap (Finding 2): identical specs + synthesized
    //     regions MUST still re-arm every bucket and bump `PlanDigest` + `cover_fingerprint`.
    let same_spec_plan = shell
        .reload_plan(
            shell.specs().to_vec(),
            proposed_trace.clone(),
            proposed_compiled.clone(),
            backend_cuda::synth::Regions::load(
                &proposed_trace,
                &regions_map,
                &BTreeMap::new(),
                &shell.tuning(),
            )
            .expect("re-load synthesized regions"),
        )
        .expect("same-spec SynthRegion hot-swap commits");
    assert_ne!(
        same_spec_plan.new_digest, old_digest,
        "SynthRegion covers bump PlanDigest"
    );
    assert_eq!(same_spec_plan.buckets_to_rearm, armed_before);
    let same_spec_fp = shell.cover_fingerprint();
    assert_ne!(
        same_spec_fp, old_fp,
        "cover_fingerprint must bump when covers/regions change"
    );
    assert!(same_spec_fp.contains(&same_spec_plan.cover_fingerprint));

    // 7b. Commit a second reload with bumped `specs_v2` `impl_hash` on an active
    //     `Pack` cover, verifying `PlanDigest` and `cover_fingerprint` bump again!
    let plan = shell
        .reload_plan(
            specs_v2,
            proposed_trace,
            proposed_compiled,
            proposed_regions,
        )
        .expect("valid step-boundary ReloadPlan commits");
    assert_ne!(
        plan.new_digest, same_spec_plan.new_digest,
        "impl_hash bump must change PlanDigest"
    );
    assert_ne!(plan.new_digest, old_digest, "plan digest must bump");
    assert_eq!(plan.buckets_to_rearm, armed_before);
    let new_fp = shell.cover_fingerprint();
    assert_ne!(
        new_fp, same_spec_fp,
        "cover_fingerprint must bump on reload"
    );
    assert!(
        new_fp.contains(&plan.cover_fingerprint),
        "new cover_fingerprint must contain bumped PlanDigest + schedule hash"
    );
    assert!(
        !shell.regions().is_empty(),
        "hot-swapped shell must serve synthesized regions"
    );

    let hotspots_after = profile_uncovered(shell.trace(), 1);
    let uncovered_ops_after: usize = hotspots_after.iter().map(|h| h.total_ops()).sum();
    assert!(
        uncovered_ops_after < uncovered_ops_before,
        "uncovered ops should decrease after continual synthesis ({uncovered_ops_before} -> {uncovered_ops_after})"
    );

    // 8. Serve the exact same prompt + greedy sequence on slot 2 post-reload
    //    and verify logits match the pre-reload baseline!
    shell.open(2).expect("open slot 2");
    let mut reloaded = vec![step_slot(&mut shell, &base_trace, 2, &prompt)];
    for &tok in &greedy_tokens {
        reloaded.push(step_slot(&mut shell, &base_trace, 2, &[tok]));
    }
    assert_eq!(reloaded.len(), baseline.len());
    for (step_idx, (got, want)) in reloaded.iter().zip(&baseline).enumerate() {
        assert_eq!(got.len(), want.len());
        let (lo, hi) = want
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let spread = (hi - lo).max(1e-3);
        let max_diff = got
            .iter()
            .zip(want)
            .fold(0f32, |m, (&g, &w)| m.max((g - w).abs()));
        assert!(
            max_diff <= 0.05 * spread,
            "step {step_idx}: post-reload logits diverged by {max_diff} over spread {spread}"
        );
        let (top_want, top_got) = (argmax(want), argmax(got));
        let gap = want[top_want as usize] - want[top_got as usize];
        assert!(
            top_want == top_got || gap <= 2.0 * max_diff,
            "step {step_idx}: top token {top_got} != baseline {top_want} (gap {gap}, diff {max_diff})"
        );
    }
}
