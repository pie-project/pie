#![cfg(all(feature = "device", feature = "cuda"))]

//! When a laminar `Cover` has a `Dynamic` realization that forbids aliasing
//! (`aliases: []`, e.g. ROCm's `fused.residual_add_rmsnorm_matmul`), the arena
//! assigns `y_out` a separate slot distinct from `y`. If that realization
//! declines and falls back to primitive `Elemwise::ResidualAdd`, the in-place
//! primitive dispatcher MUST copy `y -> y_out` (via `inplace_target`) so
//! `y_out` receives the residual sum rather than remaining unwritten.

use std::path::Path;

use backend_cuda::{Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_compiler::testing;
use poem_ir::{Binding, BindingId, Cover, ExecCapability, Realization, RealizeGuard, Trace};

const CEILING: u32 = 256;
const OPS_ONLY: &str = "[compiler]\nsynth_regions = false\nsynth_anchors = false\n[fuse]\nresidual_add_rmsnorm = false\n";

fn fire_logits(trace: &Trace, container: &Path, prompt: &[u32]) -> Vec<f32> {
    let source = ztensor::Source::open(container).expect("open checkpoint");
    let contract =
        poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda).expect("contract");
    drop(source);
    let knobs = backend_cuda::Knobs {
        chip: Some(backend_cuda::chip::profile(OPS_ONLY)),
        pin: Some((backend_cuda::Graphs::Off, None)),
        ..backend_cuda::Knobs::default()
    };
    let staged = Shell::stage(backend_cuda::Boot {
        knobs,
        ..crate::common::boot(
            trace.clone(),
            &contract,
            container,
            Budget::new(1, CEILING),
            CEILING,
            1,
        )
    })
    .expect("model loads");
    let mut shell = staged.finish().expect("model arms");
    shell.open(0).expect("open slot 0");
    let word = trace.facts.word(&Request::new(prompt.len() as u32, false));
    let mut out = shell
        .fire(&[Lane {
            slot: 0,
            word,
            tokens: prompt,
        }])
        .expect("fire succeeds");
    out.remove(0)
}

#[test]
fn a_declined_unaliased_cover_writes_its_residual_output() {
    if !crate::common::require_device() {
        return;
    }

    let base_trace = poem_compiler::catalog::trace_of(
        "qwen3(layers=2,size=0p6b)",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );
    let scratch = tempfile::tempdir().expect("a scratch directory");
    let dir = scratch.path().to_path_buf();
    let container = dir.join("model.zt");
    crate::common::write_planes(&container, &base_trace);

    // Attach a Dynamic cover with `aliases: []` (forbids aliasing) and an
    // unbound `Binding::Pack` (which always declines to primitive fallback)
    // over every `[ResidualAdd, Rmsnorm]` pair in the trace.
    let mut unaliased_trace = base_trace.clone();
    let mut residual_pairs = Vec::new();
    for i in 0..unaliased_trace.nodes.len().saturating_sub(14) {
        if let Some((x, y, y_out)) = poem_ir::decode_residual_add(&unaliased_trace.nodes[i..i + 4])
            && let Some((
                nlen,
                poem_ir::RmsnormMatch {
                    x: norm_in,
                    weight: poem_ir::NormWeight::Scale(w) | poem_ir::NormWeight::PlusOne(w),
                    y: out,
                    ..
                },
            )) = poem_ir::decode_rmsnorm_ops_prefix(&unaliased_trace.nodes[i + 4..])
            && norm_in == y_out
        {
            residual_pairs.push((y, y_out));
            unaliased_trace.covers.push(Cover {
                span: (i as u32)..((i + 4 + nlen) as u32),
                children: Vec::new(),
                ins: vec![x, y, w],
                outs: vec![y_out, out],
                candidates: vec![Realization {
                    guard: RealizeGuard::Dynamic { batch_dep: false },
                    mode: ExecCapability::CaptureSafe,
                    // Unbound ID forces `try_pack_cover` to return `Ok(false)`
                    // and descend to primitive ops.
                    binding: Binding::Pack(BindingId(u32::MAX - 1)),
                    may_decline: true,
                    scratch: Default::default(),
                    aliases: Vec::new(),
                    layout_reqs: Vec::new(),
                    synth: None,
                    call: None,
                    cost_us: 1.0,
                }],
            });
        }
    }
    assert!(
        !residual_pairs.is_empty(),
        "qwen3(layers=2,size=0p6b) should contain [ResidualAdd, Rmsnorm] pairs"
    );

    // Confirm the compiler really placed `y_out` in a distinct arena slot from `y`.
    let budgets = poem_compiler::Budgets::of(Budget::new(1, CEILING));
    let compiled = poem_compiler::compile_axes(
        &unaliased_trace,
        &budgets,
        &poem_compiler::DeviceProfile::default(),
    )
    .expect("unaliased trace compiles");
    let fire = poem_compiler::arena::FireRows::ceilings(&budgets);
    let unaliased_slots = residual_pairs
        .iter()
        .filter(|&&(y, y_out)| {
            compiled.arena.root(y) != compiled.arena.root(y_out)
                && compiled.arena.window(y, fire).map(|e| e.offset)
                    != compiled.arena.window(y_out, fire).map(|e| e.offset)
        })
        .count();
    assert!(
        unaliased_slots > 0,
        "expected at least one ResidualAdd pair to have distinct arena slots for y and y_out"
    );

    let prompt: Vec<u32> = (0..13u32).map(|t| (t * 5 + 3) % 1000).collect();
    let want = fire_logits(&base_trace, &container, &prompt);
    let got = fire_logits(&unaliased_trace, &container, &prompt);

    let max_diff = testing::worst(&got, &want);
    assert!(
        max_diff == 0.0,
        "declined unaliased ResidualAdd cover diverged from baseline by {max_diff} \
         (y_out was likely left unwritten)"
    );
}
