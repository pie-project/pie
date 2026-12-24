//! A readout program over a cover its slice cuts: Inkling 2's logits read
//! the final rows' residual blend, a `fused.res_blend` cover the slice
//! holds only part of, so the walk does not offer it and the slice's nodes
//! in it run one by one. Two kinds of value inside it the arena seats
//! nowhere: the slice's own readout rows (the cast of the picked rows),
//! and a weight the cover casts to f32, which the forward made and the
//! readout program, running no forward, makes again. The program seats
//! both itself; the load was refused before. (Its warm ladder waits on its
//! windowed attention's relative bias, which no XLA kernel lowers yet.)

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Shell};
use poem::Platform;
use poem_compiler::Budget;

const PAGE: u32 = 16;
const CONTEXT: u32 = 512;
const SLOTS: u32 = 4;

#[test]
fn inkling2_loads_reading_its_logits_again_through_its_cut_blend_cover() {
    let name = "inkling2(layers=8)-bf16-kv-bf16";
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
    Shell::load_dry(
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
    .expect("the dry shell loads, its readout program reading `logits` again");
}
