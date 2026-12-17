//! Every routed bank this engine streams an expert at a time
//! (`store::streamed::streamed_experts`, which a warm load keeps apart from
//! the mapped weights) is read through a weight-cache shape that holds its
//! codes and every companion a routed arm reads. A bank no shape takes is
//! read whole, in place (`Weights::open_unclaimed`), off the cache: a
//! scalar an expert no arm reads (an NVFP4 bank's input scales) once
//! refused its layer's shape so, and a plane no routed select reads at all
//! (gpt-oss's `down_bias`, added by a route-weighted gather) refused its
//! MXFP4 banks theirs.

use backend_metal::store::streamed::{Shape, streamed_experts};
use poem_compiler::chunk::ChunkProfile;
use poem_compiler::{Budget, Budgets, DeviceProfile};
use poem_ir::Platform;

#[test]
fn every_streamed_bank_is_read_through_a_cache() {
    for name in [
        "inkling(experts=8,layers=7,size=small)-u4g64-kv-bf16",
        "deepseek4(size=v4p1_flash_mini)-bf16-mxfp4-kv-bf16@experts=mxfp4",
        "gpt_oss(experts=16,layers=5,size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
        "gpt_oss(drafter=dflash,size=20b)-u4g64-mxfp4-kv-bf16@table=u4g64,head=u4g64,proj=u4g64,router=u8g64,experts=mxfp4,drafter=u4g64",
    ] {
        let deployment = poem_compiler::testing::deployment(name);
        let trace =
            poem_compiler::catalog::lowered(deployment.trace(Platform::Metal), &deployment.deploy)
                .unwrap_or_else(|why| panic!("`{name}` lowers: {why}"));
        let profile = DeviceProfile {
            chunk: ChunkProfile::ON_DEVICE_METAL,
            ..DeviceProfile::default()
        };
        let recipe = poem_compiler::chunk::plan(&trace, &Budgets::of(Budget::default()), &profile)
            .unwrap_or_else(|why| panic!("`{name}` packs: {why}"));
        let shapes = Shape::of(&trace, &recipe);
        let read: std::collections::BTreeSet<usize> = shapes
            .iter()
            .flat_map(|shape| shape.planes.iter().map(|plane| plane.param))
            .collect();
        let banks = streamed_experts(&trace);
        assert!(!banks.is_empty(), "`{name}` streams its routed banks");
        let apart: Vec<&str> = banks
            .iter()
            .filter(|bank| !read.contains(bank))
            .map(|&bank| trace.params[bank].name.as_str())
            .collect();
        assert!(
            apart.is_empty(),
            "`{name}` keeps these planes apart and no cache shape reads them: {apart:?}"
        );
    }
}
