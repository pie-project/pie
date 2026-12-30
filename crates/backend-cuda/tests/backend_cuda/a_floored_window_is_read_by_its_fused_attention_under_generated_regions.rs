//! Only the fused pool attention reads a window above a replay floor
//! (DeepSeek-V4.1's decoder layers), so a load under generated regions
//! covers every floored attention by it, and no other.

use std::collections::BTreeMap;

use poem::Platform;
use poem_compiler::fuse::select::annotate_specs_where;
use poem_ir::{Attn, KernelStage, Operation};

const FLOORED: &str = "deepseek4(size=v4p1_flash_mini)-bf16-mxfp4-kv-bf16@experts=mxfp4";
const SYMBOL: &str = "fused.pool_attention_floored";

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
    let none = BTreeMap::new();

    // Annotated as a load does it, its joins' branches laid side by side.
    let mut trace = poem_compiler::testing::deployment(FLOORED).trace(Platform::Cuda);
    poem_compiler::regime::desugar_with_defaults(&mut trace, &[])
        .unwrap_or_else(|why| panic!("{FLOORED}: {why}"));
    let trace = annotate_specs_where(trace, &catalog, |s| s.stage == KernelStage::Pre, &none);
    let trace = annotate_specs_where(trace, &catalog, backend_cuda::sole_reader, &none);
    let trace = poem_compiler::branch::split(trace);
    let trace = annotate_specs_where(
        trace,
        &catalog,
        |s| backend_cuda::annotates_post_anchor(s, true),
        &none,
    );

    let floored: Vec<u32> = (0..trace.nodes.len() as u32)
        .filter(|&at| {
            matches!(
                &trace.nodes[at as usize].op,
                Operation::Attn(Attn::Paged { floor: Some(_), .. })
            )
        })
        .collect();
    assert!(!floored.is_empty(), "{FLOORED}'s decoder layers replay");
    let readers: Vec<_> = (trace.covers.iter())
        .filter(|cover| {
            let mut symbols = cover.candidates.iter().filter_map(|c| c.call.as_ref());
            symbols.any(|call| call.symbol == SYMBOL)
        })
        .collect();
    for at in &floored {
        assert!(
            readers.iter().any(|cover| cover.span.contains(at)),
            "the floored attention at node {at} has no `{SYMBOL}`"
        );
    }
    assert_eq!(
        readers.len(),
        floored.len(),
        "one reader a floored attention"
    );
}
