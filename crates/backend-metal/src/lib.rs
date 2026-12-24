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
pub mod comm_shm;
pub mod device;
pub mod diag;
mod dispatch;
pub mod encode;
mod error;
pub mod experts;
pub mod floor;
#[path = "kernels_metal/lib.rs"]
pub mod kernels_metal;
pub mod weight_store;

pub mod decoded;
pub(crate) mod feeds;
pub mod inputs;
mod keepalive;
pub mod layout_abi;
mod legs;
pub mod mapping;
pub mod mask;
pub mod plugins;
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
pub mod tp;
pub mod tune;
pub(crate) mod voxels;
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

/// Refuses `trace` where a load here would, before a weight is read: what
/// every load runs first, on any host, device or none. It says nothing of
/// memory, of what only the weights' bytes tell, or of an op that reads a
/// cache's pages, whose kernels a fire picks.
///
/// # Errors
///
/// What `trace` asks that this backend does not serve, by name.
pub fn admit(trace: poem_ir::Trace) -> Result<()> {
    dispatch::admit(&poem_exec::metal::a16(trace))
}

/// The built-in kernel specs this backend implements (`kernels/metal/optim.star`).
#[must_use]
pub fn specs() -> &'static [poem_ir::KernelSpec] {
    poem_compiler::kernels::builtin_specs("metal")
}

/// The compiled kernel catalog for Metal (built-ins + `$PIE_HOME/kernels/` overlay).
#[must_use]
pub fn catalog() -> poem_compiler::fuse::select::CompiledCatalog {
    poem_compiler::kernels::load_catalog("metal")
}

#[cfg(test)]
mod tests {
    /// The formats each program is swept at.
    const TARGETS: &[(poem_ir::Dtype, poem_ir::Dtype)] = &[
        (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16),
        (poem_ir::Dtype::U4g64, poem_ir::Dtype::Bf16),
    ];

    /// A part and each kind of drafter, each on a small program that has it. No
    /// split: this backend has one device, and refuses the collectives one names.
    const ROWS: &[&str] = &[
        "qwen35(size=d9b)-vision-u4g64-kv-bf16",
        "qwen35(drafter=mtp,size=d9b)-mtp-u4g64-kv-bf16",
        "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
        "qwen35(drafter=eagle,size=d0p8b)-eagle-u4g64-kv-bf16",
        "qwen35(drafter=dflash2,size=3p6_35b_a3b)-dflash2-u4g64-kv-bf16",
        "qwen35(drafter=dspark,size=3p8_27b)-dspark-u4g64-kv-bf16",
    ];

    /// Every cover symbol this backend's catalog forms on a catalog deployment is
    /// one its dispatch fires.
    #[test]
    fn every_fused_op_its_rules_form_is_one_dispatch_fires() {
        let mut refused = std::collections::BTreeSet::new();
        let catalog = super::catalog();
        for row in
            poem_compiler::testing::targets(TARGETS).chain(poem_compiler::testing::rows(ROWS))
        {
            let Ok(trace) = row.try_trace(poem_ir::Platform::Metal) else {
                continue;
            };
            let covered = poem_compiler::fuse::select::annotate_specs(
                trace,
                &catalog,
                &std::collections::BTreeMap::new(),
            );
            for cover in &covered.covers {
                for cand in &cover.candidates {
                    if let Some(call) = &cand.call
                        && crate::dispatch::refuses_symbol(&call.symbol)
                    {
                        refused.insert(format!("{}: {}", row.name, call.symbol));
                    }
                }
            }
        }
        assert!(refused.is_empty(), "formed, then refused: {refused:?}");
    }

    /// Regression checks for the Metal regressions:
    /// 1. `deepseek4(size=v4p1_flash_mini)-bf16-mxfp4-kv-bf16` must compile cleanly without
    ///    `HeterogeneousCover` across multi-output covers.
    /// 2. `qwen3(size=0p6b)-bf16-kv-bf16` residual stream (`fused.residual_add_rmsnorm`)
    ///    must alias `y_out` in-place onto `y` (0 copies per layer).
    #[test]
    fn metal_mxfp4_compiles_and_qwen3_residual_stream_is_in_place() {
        let catalog = super::catalog();

        let budget = poem_compiler::Budget {
            max_tokens: 64,
            max_lanes: 8,
            ..poem_compiler::Budget::default()
        };
        let profile = poem_compiler::DeviceProfile::default();
        let dsv41 = poem_compiler::testing::deployment(
            "deepseek4(size=v4p1_flash_mini)-bf16-mxfp4-kv-bf16@experts=mxfp4",
        );
        let trace = dsv41.trace(poem_ir::Platform::Metal);
        let covered = poem_compiler::fuse::select::annotate_specs(
            trace,
            &catalog,
            &std::collections::BTreeMap::new(),
        );
        let dsv41_compiled = poem_compiler::compile(&covered, &budget, &profile).expect(
            "deepseek4(size=v4p1_flash_mini)-bf16-mxfp4-kv-bf16 compiles on Metal without HeterogeneousCover",
        );
        // F1 regression: every non-aliased `BoundCall::outs` of `fused.hc_gates`
        // (including dead outputs like `x = v212` or `post`/`comb`) must receive
        // a concrete Arena slot rather than `Placement::Elided`.
        let hc_gates_covers: Vec<_> = covered
            .covers
            .iter()
            .filter(|c| {
                c.candidates.iter().any(|cand| {
                    cand.call
                        .as_ref()
                        .is_some_and(|b| b.symbol == "fused.hc_gates")
                })
            })
            .collect();
        assert!(
            !hc_gates_covers.is_empty(),
            "expected fused.hc_gates covers on deepseek4(size=v4p1_flash_mini)-bf16-mxfp4-kv-bf16"
        );
        for cover in &hc_gates_covers {
            for cand in &cover.candidates {
                if let Some(call) = &cand.call {
                    for &out in call.outs.iter().flatten() {
                        assert!(
                            !matches!(
                                dsv41_compiled.arena.placements[out.0 as usize],
                                poem_compiler::Placement::Elided
                            ),
                            "fused.hc_gates output {out:?} was elided and has no arena slot"
                        );
                    }
                }
            }
        }

        let qwen = poem_compiler::catalog::deployment("qwen3(size=0p6b)-bf16-kv-bf16")
            .expect("qwen3(size=0p6b)-bf16-kv-bf16 is a target");
        let qtrace = qwen.trace(poem_ir::Platform::Metal);
        let qcovered = poem_compiler::fuse::select::annotate_specs(
            qtrace,
            &catalog,
            &std::collections::BTreeMap::new(),
        );
        let qcompiled = poem_compiler::compile(&qcovered, &budget, &profile)
            .expect("qwen3(size=0p6b)-bf16-kv-bf16 compiles on Metal");
        let aliases = poem_ir::cover::effective_aliases(&qcovered, &qcompiled.classes);
        let res_covers: Vec<_> = qcovered
            .covers
            .iter()
            .filter(|c| {
                c.candidates.iter().any(|cand| {
                    cand.call
                        .as_ref()
                        .is_some_and(|b| b.symbol == "fused.residual_add_rmsnorm")
                })
            })
            .collect();
        assert!(
            !res_covers.is_empty(),
            "expected fused.residual_add_rmsnorm covers on qwen3(size=0p6b)"
        );
        let aliased_res = res_covers
            .iter()
            .filter(|c| {
                c.candidates
                    .iter()
                    .any(|cand| cand.aliases.iter().any(|pair| aliases.contains(pair)))
            })
            .count();
        assert_eq!(
            aliased_res,
            res_covers.len(),
            "every fused.residual_add_rmsnorm cover must keep its residual stream in-place"
        );
    }

    /// F3 regression: under non-destructive `Cover`, `ane::banks::mlps` claims
    /// dense SwiGLU `(gate_up, down)` weights and `ane::banks::is_claimed_by_mlp`
    /// excludes them from `ane::banks::projections` so `Key::Projection` never
    /// overwrites `Key::Mlp` in `ane::private::Private::keys`.
    #[test]
    fn ane_mlp_weights_are_found_and_excluded_from_plain_projections() {
        let catalog = super::catalog();
        let row = poem_compiler::catalog::deployment("qwen35(size=d0p8b)-u4g64-kv-bf16")
            .expect("the 0.8B at u4g64");
        let covered = poem_compiler::fuse::select::annotate_specs(
            row.trace(poem_ir::Platform::Metal),
            &catalog,
            &std::collections::BTreeMap::new(),
        );
        let mlp_keys = crate::ane::banks_mlp_weight_keys(&covered);
        assert_eq!(
            mlp_keys.len(),
            24,
            "the 0.8B has 24 dense SwiGLU MLPs eligible for ANE splitting"
        );
        let claimed: Vec<_> = mlp_keys.iter().map(|&(g, d, _)| (g, d)).collect();
        let cover_gate_ups: std::collections::BTreeSet<_> = covered
            .covers
            .iter()
            .flat_map(|c| c.candidates.iter())
            .filter_map(|cand| cand.call.as_ref())
            .filter(|call| call.symbol == "fused.matmul_swiglu_matmul")
            .map(|call| call.req_in(1))
            .collect();
        assert_eq!(
            cover_gate_ups.len(),
            24,
            "all 24 MLPs must be covered by fused.matmul_swiglu_matmul"
        );
        for &(gate_up, down, _) in &mlp_keys {
            assert!(
                cover_gate_ups.contains(&gate_up),
                "MLP gate_up {gate_up:?} must match a fused.matmul_swiglu_matmul cover"
            );
            assert!(
                crate::ane::banks_is_claimed_by_mlp(gate_up, &claimed),
                "MLP gate_up {gate_up:?} must be excluded from plain projections"
            );
            assert!(
                crate::ane::banks_is_claimed_by_mlp(down, &claimed),
                "MLP down {down:?} must be excluded from plain projections"
            );
        }
    }

    #[test]
    fn gemma4_e2b_metal_readout_tail_compiles_with_unsplit_readout_plans() {
        let catalog = super::catalog();
        let row = poem_compiler::catalog::deployment("gemma4(size=e2b)-bf16-kv-bf16")
            .expect("gemma4(size=e2b)-bf16-kv-bf16 in catalog");
        let mut trace = row.trace(poem_ir::Platform::Metal);
        poem_compiler::regime::desugar_with_defaults(&mut trace, &[])
            .expect("gemma4(size=e2b) regime desugar");
        let covered = poem_compiler::fuse::select::annotate_specs(
            trace,
            &catalog,
            &std::collections::BTreeMap::new(),
        );
        let budget = poem_compiler::Budget {
            max_tokens: 256,
            max_lanes: 4,
            ..poem_compiler::Budget::default()
        };
        let profile = poem_compiler::DeviceProfile::default();
        let compiled = poem_compiler::compile(&covered, &budget, &profile)
            .expect("gemma4(size=e2b)-bf16-kv-bf16 compiles on Metal");
        assert!(compiled.arena.bytes > 0);
        // Every readout-tail `fused.rmsnorm` / `fused.softcap` / `fused.residual_add*`
        // cover has a leading `Dim::Readouts` output whose tensor row count is
        // independent of the fire's token count.
        let readout_covers = covered
            .covers
            .iter()
            .filter(|c| {
                c.outs.iter().any(|v| {
                    matches!(
                        &covered.values[v.0 as usize].ty,
                        poem_ir::Ty::Tensor { shape, .. }
                            if shape.first() == Some(&poem_ir::Dim::Readouts)
                    )
                })
            })
            .count();
        assert!(
            readout_covers > 100,
            "expected >100 readout-row covers on gemma4(size=e2b) Metal trace, got {readout_covers}"
        );
    }
}
