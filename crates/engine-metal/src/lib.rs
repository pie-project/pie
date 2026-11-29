#![cfg_attr(
    not(target_vendor = "apple"),
    allow(
        clippy::clone_on_copy,
        clippy::unit_arg,
        clippy::let_unit_value,
        clippy::useless_conversion
    )
)]

pub mod adapter;
pub mod ane;
pub mod api;
pub mod arena;
pub(crate) mod beam;
pub mod boot;
pub mod chip;
pub mod chunks;
pub mod device;
pub mod diag;
mod dispatch;
pub mod encode;
mod error;
pub mod experts;
pub mod weight_store;

pub mod decoded;
pub(crate) mod feeds;
pub mod inputs;
mod keepalive;
mod legs;
pub mod mapping;
pub mod mask;
pub mod program;
pub mod rates;
pub mod rs;
pub mod run;
mod scratch;
pub mod serve;
pub mod settle;
pub mod store;
pub mod stored;
pub mod top;
pub mod tune;
pub mod weights;
pub mod window;

/// The fire a served Metal load is asked, `(lanes, tokens)`: the top of its
/// rung lattice ([`rates::lattice_rows`]), the rows its load fires up to.
pub const FIRE: (u32, u32) = (512, 10240);

pub use adapter::{Role as AdapterRole, Site};
pub use api::{ContractFor, DeviceBoot, Metal};
pub use arena::Arena;
pub use boot::open;
pub use device::{Buffer, Context, Handles, Pipelines};
pub use diag::Diagnostics;
pub use encode::{Sink, kernel_profile, reset_kernel_profile};
pub use error::{Fault, Result};
pub use experts::Plan as ResidencyPlan;
pub use inputs::Inputs;
pub use program::{Fired, Launched, Plane as ProgramPlane, Session as ProgramSession};
pub use run::{
    CacheGeometry, CachePool, CacheTable, FireBindings, FireTables, PoolSlabs, Run, SlotTable,
    StructSlot, WeightRow, WeightTable,
};
pub use scratch::Scratch;
pub use serve::{Attached, Boot, Enqueued, Landed, Lane, Prepared, Seated, Shell, StepView, Top};
pub use settle::{Airborne, Arms, Done};
pub use store::Pools;
pub use weights::{AdapterPlane, BankSeat, Weights};
pub use window::{Copies, Gathered, GatheredTable, Window, Windows};

/// The fusions this backend implements: the compiler runs these rules alone.
pub static FUSIONS: std::sync::LazyLock<Vec<poem_compiler::fuse::Rule>> =
    std::sync::LazyLock::new(|| {
        use poem_compiler::fuse::rules;
        vec![
            rules::residual_add_rmsnorm(),
            rules::residual_add(),
            rules::matmul_swiglu_matmul(),
            rules::softcap(),
            rules::mla_latents_rope(),
            rules::mla_latents(),
            rules::hc_mix(),
            rules::hc_inject(),
            rules::clamp(),
            rules::standardize(),
            rules::snake(),
            rules::ple_gate(),
            rules::hc_rmsnorm_f32(),
            rules::hc_gates(),
            rules::hc_collapse(),
            rules::hc_fold(),
            rules::merge_lse(),
            rules::index_layernorm_rope(),
            rules::index_rope(),
            rules::gate_sigmoid_mul(),
            rules::hadamard(),
            rules::relu2(),
            rules::moe_sigmoid_gate_add(),
            rules::modulate(),
            rules::moe_bias_sum(),
            rules::add_bias(),
            rules::gdn_gates(),
            rules::glu(),
            rules::layernorm(),
            rules::rmsnorm_gated(),
            rules::norm_gate(),
            rules::res_blend(),
            rules::rmsnorm(),
        ]
    });

#[cfg(test)]
mod tests {
    /// Every cover symbol this backend's rules form on a catalog deployment is
    /// one its dispatch fires.
    #[test]
    fn every_fused_op_its_rules_form_is_one_dispatch_fires() {
        let mut refused = std::collections::BTreeSet::new();
        let pack = poem_compiler::fuse::cover::compile_pack("metal", super::FUSIONS.iter());
        for row in poem_compiler::catalog::deployments() {
            let Ok(trace) = row.try_trace(poem_ir::Platform::Metal) else {
                continue;
            };
            let covered =
                poem_compiler::fuse::cover::annotate_rules(trace, super::FUSIONS.iter(), &pack);
            for cover in &covered.covers {
                for cand in &cover.candidates {
                    if let poem_ir::Binding::Pack(id) = cand.binding
                        && let Some(binding) = pack.get(id)
                        && crate::dispatch::refuses_symbol(&binding.symbol)
                    {
                        refused.insert(format!("{}: {}", row.name, binding.symbol));
                    }
                }
            }
        }
        assert!(refused.is_empty(), "formed, then refused: {refused:?}");
    }
}
