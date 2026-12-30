//! What the suite's loads share.

pub mod host;

use backend_xla::{Boot, DeviceBoot, Shell};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::Trace;

/// The `[model] device_kv_budget` that buys `pages` full pages of 16 tokens
/// for `trace`'s pools, `slots` state slots beside them: the few sequences a
/// test seats, stated in bytes as a deployment states them.
pub fn kv_budget(trace: &Trace, context: u32, slots: u32, pages: u32) -> Option<u64> {
    let paging = backend_xla::store::kv::Paging::of(16, context, slots, u64::from(pages))
        .expect("pages of 16 tokens");
    Some(backend_xla::store::pool_demand(trace, paging).expect("the pools size"))
}

/// The runtime's own step rules.
pub fn rules() -> &'static engine::StepRules {
    static RULES: std::sync::LazyLock<engine::StepRules> =
        std::sync::LazyLock::new(engine::StepRules::runtime);
    &RULES
}

/// `trace` loaded over a dry device, which stages and lowers its fires and
/// runs none: pages of 16, a context of 512, four slots and no step rules
/// stated, but for what `with` changes.
pub fn dry<'a>(
    trace: Trace,
    budget: Budget,
    voxels: Option<VoxelLadder>,
    with: impl FnOnce(&mut Boot<'a>),
) -> backend_xla::Result<Shell> {
    static CONTRACT: checkpoint::contract::ModelContract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        factors: std::collections::BTreeMap::new(),
    };
    static DEVICE: std::sync::LazyLock<DeviceBoot> = std::sync::LazyLock::new(DeviceBoot::default);
    let mut boot = Boot {
        trace,
        contract: &CONTRACT,
        checkpoint: std::path::Path::new("/dev/null"),
        budget,
        patches: None,
        page_size: 16,
        context: 512,
        slots: 4,
        kv_budget: None,
        allowance: engine::Allowance::WHOLE,
        device: &DEVICE,
        steps: None,
    };
    with(&mut boot);
    Shell::load_dry(boot, voxels, false)
}

/// Deployment `name` loaded so, every fire of its warm ladder lowered.
pub fn ladder(name: &str) -> Shell {
    let deployment = poem_compiler::catalog::deployment(name).expect("the deployment is listed");
    let trace = deployment.trace(poem::Platform::Xla);
    let voxels = VoxelLadder::of(&trace, Some(4096), None, 8);
    let kv_budget = kv_budget(&trace, 512, 4, 4 * 512 / 16);
    let mut shell = dry(trace, Budget::new(8, 256), voxels, |boot| {
        boot.kv_budget = kv_budget;
        boot.steps = Some(rules());
    })
    .unwrap_or_else(|why| panic!("{name}: the dry shell loads: {why}"));
    shell
        .prewarm()
        .unwrap_or_else(|why| panic!("{name}: every fire of the ladder lowers: {why}"));
    shell
}
