//! The Neural Engine's share of this load: which dense MLPs split, how
//! their intermediate channels divide, and the surfaces and plan each
//! split runs over. The kernels and the program are kernels-metal's
//! (`linear::ane`, `ane::ffn`); this is the state between them.

#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
mod banks;
#[cfg(target_vendor = "apple")]
mod private;

pub use banks::Split;
#[cfg(test)]
pub(crate) use banks::{
    is_claimed_by_mlp as banks_is_claimed_by_mlp, mlp_weight_keys as banks_mlp_weight_keys,
};
#[cfg(target_vendor = "apple")]
pub use private::Private as Ane;

#[cfg(target_vendor = "apple")]
use crate::kernels_metal::ane::Allotment;
use crate::kernels_metal::{Bank, Tensor};
/// Without the Neural Engine a plan is never made; its values are nothing.
#[cfg(not(target_vendor = "apple"))]
type Allotment = ();
#[cfg(not(target_vendor = "apple"))]
use crate::kernels_metal::{Ctx, Error};

use crate::device::{Context, Handles};
use crate::error::Result;

/// One split MLP about to run: the GPU's banks, its staging rows, and the
/// two hand-off values the Neural Engine waits on and signals.
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
pub struct Plan {
    pub split: Split,
    pub up_rows: Tensor,
    pub rows: u32,
    layer: u32,
    at: Allotment,
    evaluation: usize,
    /// Encoded for its pipelines alone, in a frame that is dropped.
    dry: bool,
}

/// One projection about to run split by output column: the GPU's view of
/// the leading `keep` rows, and the hand-off values.
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
pub struct Columns {
    pub view: Bank,
    pub keep: u32,
    pub rows: u32,
    site: usize,
    layer: u32,
    at: Allotment,
    evaluation: usize,
    /// Encoded for its pipelines alone, in a frame that is dropped.
    dry: bool,
}

#[cfg(not(target_vendor = "apple"))]
pub enum Ane {}

#[cfg(not(target_vendor = "apple"))]
impl Ane {
    pub fn bytes(&self) -> (u64, u64, u64) {
        match *self {}
    }
    pub fn prefill_rows(&self) -> u32 {
        match *self {}
    }
    pub fn head_rows(&self, _: u32) -> u32 {
        match *self {}
    }
    pub fn with_tail(&self, _: u32) -> Option<u32> {
        match *self {}
    }
    pub fn shares(&self, _: u32) -> bool {
        match *self {}
    }
    pub fn plan(&self, _: poem_ir::ValueId, _: u32, _: bool) -> Option<Plan> {
        match *self {}
    }
    pub fn before(&self, _: &Ctx<'_>, _: &Plan, _: Tensor) -> std::result::Result<(), Error> {
        match *self {}
    }
    pub fn after(&self, _: &Ctx<'_>, _: &Plan, _: Tensor) -> std::result::Result<(), Error> {
        match *self {}
    }
    pub fn plan_columns(&self, _: poem_ir::ValueId, _: u32, _: bool) -> Option<Columns> {
        match *self {}
    }
    pub fn before_columns(
        &self,
        _: &Ctx<'_>,
        _: &Columns,
        _: Tensor,
    ) -> std::result::Result<(), Error> {
        match *self {}
    }
    pub fn after_columns(
        &self,
        _: &Ctx<'_>,
        _: &Columns,
        _: Tensor,
    ) -> std::result::Result<(), Error> {
        match *self {}
    }
    pub fn verdict(&self) -> Option<Box<dyn Fn() -> Option<String> + Send>> {
        match *self {}
    }
    pub fn compiled(&self) -> Option<std::result::Result<(), String>> {
        match *self {}
    }
    pub fn splits(&self) -> u64 {
        match *self {}
    }
}

/// Whether `trace` routes its tokens through experts. Such a model's prompt
/// stays on the GPU, as Splash keeps Qwen3.6-35B-A3B's: the Neural Engine's
/// int8 activations move its greedy answers off the model's, and on a
/// 512-token prompt the split is slower than the GPU alone.
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
fn routes_experts(trace: &poem_ir::Trace) -> bool {
    use poem_ir::Operands as _;
    trace.nodes.iter().any(|node| {
        let name = node.op.name();
        name.starts_with("linear.moe_") || name.starts_with("fused.moe_")
    })
}

/// What the chip's profile hands the Neural Engine of `trace`, over the
/// banks `banks` names by param: the split MLPs and projection groups, or
/// `None` when the profile keeps both on the GPU, the model routes through
/// experts, it has nothing the Neural Engine can take, or the bridge does
/// not load. What a load sets up and what a prepare compiles, both.
#[cfg(target_vendor = "apple")]
struct Wanted<B> {
    mlps: Vec<banks::Mlp<B>>,
    projections: Vec<((u32, u32), Vec<banks::Projection<B>>)>,
    mlp_split: crate::chip::AneMlp,
    projection_split: crate::chip::AneProjections,
    min_rows: u32,
}

#[cfg(target_vendor = "apple")]
fn wanted<B: banks::Quant>(
    trace: &poem_ir::Trace,
    banks: &impl Fn(usize) -> Option<B>,
    chip: &profile::Profile,
) -> Option<Wanted<B>> {
    use crate::chip::{AneMinColumns, AneMinRows, AneMlp, AneProjections};
    let mlp_split = *chip.get::<AneMlp>();
    let projection_split = *chip.get::<AneProjections>();
    let min_rows = chip.get::<AneMinRows>().0;
    let min_columns = chip.get::<AneMinColumns>().0;
    if routes_experts(trace) {
        return None;
    }
    let mlps = match mlp_split {
        AneMlp::Gpu => Vec::new(),
        _ => banks::mlps(trace, banks),
    };
    let projections = match projection_split {
        AneProjections::Gpu => Vec::new(),
        AneProjections::Share { .. } => banks::projections(trace, banks, min_columns, &mlps),
    };
    if (mlps.is_empty() && projections.is_empty())
        || crate::kernels_metal::ane::available().is_err()
    {
        return None;
    }
    Some(Wanted {
        mlps,
        projections,
        mlp_split,
        projection_split,
        min_rows,
    })
}

/// Sets the Neural Engine up for the dense MLPs and the wide projections
/// in `trace` as the chip's profile splits them, or `None` where [`wanted`]
/// hands it nothing.
pub fn load(
    device: &Context,
    handles: &Handles,
    trace: &poem_ir::Trace,
    weights: &crate::weights::Weights,
    chip: &profile::Profile,
    cache: Option<&std::path::Path>,
) -> Result<Option<Ane>> {
    #[cfg(target_vendor = "apple")]
    {
        let Some(wanted) = wanted(trace, &banks::table_banks(weights), chip) else {
            return Ok(None);
        };
        private::load(
            device,
            handles,
            &wanted.mlps,
            &wanted.projections,
            wanted.mlp_split,
            wanted.projection_split,
            wanted.min_rows,
            cache,
        )
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (device, handles, trace, weights, chip, cache);
        Ok(None)
    }
}

/// Compiles the Neural Engine programs a load of `artifact` under `chip`
/// would, into the programs directory under `cache`, without a load: the
/// banks read off the artifact's metadata (`weights::bank_facts`), the
/// sites chosen by [`wanted`], the programs compiled by the load's own jobs.
/// No GPU memory is bound and nothing runs on the GPU. How many programs
/// the load would run, each now compiled; 0 where it hands the Neural
/// Engine nothing.
pub fn prepare(
    trace: &poem_ir::Trace,
    contract: &checkpoint::contract::ModelContract,
    artifact: &std::path::Path,
    chip: &profile::Profile,
    cache: Option<&std::path::Path>,
) -> std::result::Result<usize, String> {
    #[cfg(target_vendor = "apple")]
    {
        let facts =
            crate::weights::bank_facts(trace, contract, artifact).map_err(|why| why.to_string())?;
        let banks = |at: usize| facts.get(at).copied().flatten();
        let Some(wanted) = wanted(trace, &banks, chip) else {
            return Ok(0);
        };
        private::prepare(
            &wanted.mlps,
            &wanted.projections,
            wanted.mlp_split,
            wanted.projection_split,
            cache,
        )
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (trace, contract, artifact, chip, cache);
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use poem_ir::Platform;

    fn routes(name: &str) -> bool {
        let trace = poem_compiler::catalog::deployment(name)
            .unwrap_or_else(|| panic!("the catalog ships {name}"))
            .trace(Platform::Metal);
        super::routes_experts(&trace)
    }

    #[test]
    fn a_routed_model_keeps_its_prompt_on_the_gpu() {
        assert!(
            routes("qwen36-35b-a3b-u4g64-kv-bf16"),
            "Qwen3.6-35B-A3B routes its tokens"
        );
        assert!(!routes("qwen38-27b-u4g64-kv-bf16"), "Qwen3.8-27B is dense");
    }
}
