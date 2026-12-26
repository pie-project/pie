//! A kv row neither one pool row (512 bytes) or less nor whole pool rows
//! lies padded to whole pool rows (`store::layout::kv_pitch`): MiniLM's
//! (BERT) twelve 32-wide heads, 768 bytes of bf16; ESM C's 960-wide row,
//! 1920 bytes; SmolVLA's five 64-wide kv heads, 640 bytes. Each load was
//! refused ("the pool's row-pair order lays only as whole 512-byte rows");
//! each now lays and lowers every fire of its warm ladder on a dry device.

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
    // The voxels ladder a deployment serving the program declares (none
    // where it reads no voxel rows).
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
fn bert_s_768_byte_kv_row_lays_padded_and_its_ladder_lowers() {
    lays_its_ladder("bert(layers=2)-bf16-kv-bf16");
}

#[test]
fn esm_c_s_1920_byte_kv_row_lays_padded_and_its_ladder_lowers() {
    lays_its_ladder("esm_c(layers=2)-bf16-kv-bf16");
}

#[test]
fn smolvla_s_640_byte_kv_row_lays_padded_and_its_ladder_lowers() {
    lays_its_ladder("smolvla(layers=2)-bf16-kv-bf16");
}
