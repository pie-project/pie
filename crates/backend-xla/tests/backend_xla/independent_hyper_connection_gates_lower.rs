//! Hunyuan 4's hyper-connection gates (the independent form: pre and post
//! logits alone, the combine the identity) lower in every fire of a dry
//! load's warm ladder; its first decode fire was refused before ("the mix
//! row is [2M + M²]").

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Shell};
use poem::Platform;
use poem_compiler::Budget;

const PAGE: u32 = 16;
const CONTEXT: u32 = 512;
const SLOTS: u32 = 4;

#[test]
fn independent_hyper_connection_gates_lower() {
    let name = "hunyuan4(layers=2)-bf16-kv-bf16";
    let deployment = poem_compiler::catalog::deployment(name).expect("the deployment is listed");
    let trace = deployment.trace(Platform::Xla);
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
        None,
        false,
    )
    .unwrap_or_else(|e| panic!("{name}: the dry shell loads: {e}"));
    shell
        .prewarm()
        .unwrap_or_else(|e| panic!("{name}: every fire of the ladder lowers: {e}"));
}
