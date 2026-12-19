//! A bounded replay's decoder layers (DeepSeek-V4.1's Causal Encoder-Decoder)
//! hold each window above a replay floor, which only the fused pool
//! attention reads. A load under generated regions (`compiler.synth_regions`,
//! on for every Ada and Ampere profile) annotated no conditional post-anchor
//! kernel, so a floored attention had no reader and `attn.paged` refused it
//! at the load's first walk. Under the A40's profile, laid out as a load
//! lays it (its joins' branches side by side), every floored attention is
//! now covered by `fused.pool_attention_floored`, and the covers a load
//! chooses for any trace without a floor are the ones it chose before.

use std::collections::BTreeMap;

use poem::Platform;
use poem_compiler::fuse::select::{CompiledCatalog, annotate_specs_where};
use poem_ir::{Attn, KernelStage, Operation, Trace};

/// A dense row, two routed rows without a floor (DeepSeek-V4-Flash's
/// miniature among them), and DeepSeek-V4.1's miniature, whose decoder
/// layers replay.
const UNFLOORED: [&str; 3] = [
    "qwen3(size=0p6b)-bf16-kv-bf16",
    "deepseek4(experts=16,layers=5,size=v4_flash)-bf16-kv-bf16",
    "qwen3_moe(experts=16,layers=4,size=30b_a3b)-bf16-kv-bf16",
];
const FLOORED: &str = "deepseek4(size=v4p1_flash_mini)-bf16-mxfp4-kv-bf16@experts=mxfp4";
const SYMBOL: &str = "fused.pool_attention_floored";

/// How a load annotates: before the fix, unconditional post-anchor
/// kernels alone; now, the sole readers ahead of the branches' layout too.
#[derive(Clone, Copy)]
enum Load {
    Before,
    Now,
}

/// `name`'s trace with its pre-anchor and post-anchor covers as a load
/// under generated regions lays them, its joins' branches side by side
/// where `branches` says.
fn covered(name: &str, catalog: &CompiledCatalog, branches: bool, load: Load) -> Trace {
    let mut trace = poem_compiler::testing::deployment(name).trace(Platform::Cuda);
    poem_compiler::regime::desugar_with_defaults(&mut trace, &[])
        .unwrap_or_else(|why| panic!("{name}: {why}"));
    let none = BTreeMap::new();
    let mut trace = annotate_specs_where(trace, catalog, |s| s.stage == KernelStage::Pre, &none);
    if matches!(load, Load::Now) {
        trace = annotate_specs_where(trace, catalog, backend_cuda::sole_reader, &none);
    }
    if branches {
        trace = poem_compiler::branch::split(trace);
    }
    match load {
        Load::Before => annotate_specs_where(
            trace,
            catalog,
            |s| s.stage == KernelStage::PostAnchor && s.unconditional,
            &none,
        ),
        Load::Now => annotate_specs_where(
            trace,
            catalog,
            |s| backend_cuda::annotates_post_anchor(s, true),
            &none,
        ),
    }
}

/// How many covers of each kernel list `trace` holds.
fn kernels(trace: &Trace) -> BTreeMap<String, usize> {
    let mut held = BTreeMap::new();
    for kernels in covers(trace).into_values() {
        *held.entry(kernels).or_insert(0) += 1;
    }
    held
}

/// Each cover's candidates' kernels, by its span.
fn covers(trace: &Trace) -> BTreeMap<(u32, u32), String> {
    trace
        .covers
        .iter()
        .map(|cover| {
            let kernels: Vec<String> = cover
                .candidates
                .iter()
                .map(|cand| format!("{:?}", cand.call.as_ref().map(|c| c.symbol.as_str())))
                .collect();
            ((cover.span.start, cover.span.end), kernels.join("|"))
        })
        .collect()
}

/// The nodes of `trace` that attend over a floored window.
fn floored(trace: &Trace) -> Vec<u32> {
    (0..trace.nodes.len() as u32)
        .filter(|&at| {
            matches!(
                &trace.nodes[at as usize].op,
                Operation::Attn(Attn::Paged { floor: Some(_), .. })
            )
        })
        .collect()
}

#[test]
fn a_floored_window_is_read_by_its_fused_attention_under_generated_regions() {
    let (chip, _) =
        backend_cuda::chip::resolve("NVIDIA A40", &backend_cuda::chip::facts(8, 6, 84), None);
    let profile = poem_compiler::DeviceProfile::of(&chip, 84, &backend_cuda::EXCLUSIVE, &[]);
    assert!(
        profile.synth_regions && profile.branches,
        "the A40's profile generates its regions and lays its branches side by side"
    );
    let catalog = poem_compiler::fuse::flags::on(&chip, &backend_cuda::catalog());

    for name in UNFLOORED {
        let trace = covered(name, &catalog, profile.branches, Load::Before);
        assert!(floored(&trace).is_empty(), "{name} holds no floor");
        assert_eq!(
            covers(&covered(name, &catalog, profile.branches, Load::Now)),
            covers(&trace),
            "{name}: a trace without a floor is covered as before"
        );
    }

    let was = covered(FLOORED, &catalog, profile.branches, Load::Before);
    let trace = covered(FLOORED, &catalog, profile.branches, Load::Now);
    let nodes = floored(&trace);
    assert!(!nodes.is_empty(), "{FLOORED}'s decoder layers replay");
    for at in &nodes {
        let read = trace.covers.iter().any(|cover| {
            cover.span.contains(at)
                && cover
                    .candidates
                    .iter()
                    .any(|cand| cand.call.as_ref().is_some_and(|c| c.symbol == SYMBOL))
        });
        assert!(
            read,
            "{FLOORED}: the floored attention at node {at} has no `{SYMBOL}`"
        );
    }
    // The covers taken are the floored attentions' alone, and none other
    // is dropped (a floored span's ops ran unfused before).
    let (mut was, mut now) = (kernels(&was), kernels(&trace));
    let taken = now
        .remove(&format!("{:?}", Some(SYMBOL)))
        .unwrap_or_default();
    assert_eq!(
        taken,
        nodes.len(),
        "{FLOORED}: one floored cover a floored attention"
    );
    was.retain(|_, n| *n > 0);
    assert_eq!(
        now, was,
        "{FLOORED}: the covers past its floored spans are as before"
    );
}
