//! A packed q/k/v row cut into zero-padded heads
//! (`gather.split_qkv_padded`, infix's and MiMo 2's) lowers in every fire of
//! a dry load's warm ladder; their first decode fires were refused before
//! ("this backend has no `gather.split_qkv_padded`").

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Shell};
use poem::Platform;
use poem_compiler::Budget;

const PAGE: u32 = 16;
const CONTEXT: u32 = 512;
const SLOTS: u32 = 4;

fn lays_its_ladder(name: &str) {
    let deployment = poem_compiler::catalog::deployment(name).expect("the deployment is listed");
    let trace = deployment.trace(Platform::Xla);
    let voxels = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 8);
    let paging =
        backend_xla::store::kv::Paging::of(PAGE, CONTEXT, SLOTS, u64::from(SLOTS * CONTEXT / PAGE))
            .expect("the paging lays out");
    let kv_budget = backend_xla::store::pool_demand(&trace, paging).expect("the pools size");
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let rules = engine::StepRules::runtime();
    let mut shell = Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: Budget {
                max_lanes: 8,
                max_tokens: 256,
                buckets: Vec::new(),
                max_adapters: 0,
                readouts_per_lane: poem_compiler::arena::READOUTS_PER_LANE,
                lane_readouts: 0,
            },
            patches: None,
            page_size: PAGE,
            context: CONTEXT,
            slots: SLOTS,
            kv_budget: Some(kv_budget),
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: Some(&rules),
        },
        voxels,
        false,
    )
    .unwrap_or_else(|e| panic!("{name}: the dry shell loads: {e}"));
    shell
        .prewarm()
        .unwrap_or_else(|e| panic!("{name}: every fire of the ladder lowers: {e}"));
}

#[test]
fn infix_s_padded_head_split_lowers() {
    lays_its_ladder("infix(layers=2)-bf16-kv-bf16");
}

#[test]
fn mimo2_s_padded_head_split_lowers() {
    lays_its_ladder("mimo2(layers=2)-bf16-kv-bf16");
}
