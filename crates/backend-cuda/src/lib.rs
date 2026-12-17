#[cfg(all(feature = "cuda", feature = "rocm"))]
compile_error!("`cuda` and `rocm` are each this engine's device runtime; a build carries one");

// The engine names its kernels `kernels_cuda`; on ROCm they are the internalized ROCm runtime.
#[cfg(not(feature = "rocm"))]
#[path = "kernels_cuda/lib.rs"]
pub mod kernels_cuda;
#[cfg(feature = "rocm")]
#[path = "kernels_rocm/lib.rs"]
pub mod kernels_cuda;

pub mod adapter;
pub mod api;
pub mod arena;
pub mod blas;
pub mod blob;
pub mod boot;
pub mod check;
pub mod checkpoint_serving;
pub mod chip;
pub mod comm;
pub mod device;
pub mod disk;
mod dispatch;
pub mod dissect;
pub mod ep;
mod error;
pub mod experts;
pub mod exports;
pub mod floor;
pub mod inputs;
pub mod jit;
pub(crate) mod landing_ring;
pub mod layout_abi;
pub mod mask;
pub mod narrow;
pub mod plugins;
pub mod program;
pub mod rates;
pub mod record;
pub mod replay;
pub mod run;
pub mod runtime;
pub mod scores;
pub mod serve;
pub mod settle;
pub mod sizing;
#[cfg(feature = "rocm")]
pub mod split_arm;
pub mod staged_h2d;
pub mod store;
pub mod stored;
pub mod synth;
pub mod tap;
pub mod top;
pub mod tune;
pub mod voxels;
pub mod weights;
pub mod window;

pub const EXCLUSIVE: [&str; 0] = [];

pub const GROUPED: [&str; 1] = ["fused.lora_shrink_expand"];

/// The post-anchor kernels a load annotates whatever else it generates,
/// and ahead of a join's branches laid side by side: each the only reader
/// of something its span holds, so no region or primitive serves the span
/// without it (a window held above a replay floor, which only the fused
/// pool attention reads).
pub const SOLE_READERS: [&str; 1] = ["fused.pool_attention_floored"];

/// Whether `spec` is one of the [`SOLE_READERS`].
#[must_use]
pub fn sole_reader(spec: &poem_ir::KernelSpec) -> bool {
    spec.stage == poem_ir::KernelStage::PostAnchor && SOLE_READERS.contains(&spec.symbol.as_str())
}

/// Whether a load annotates the post-anchor `spec` after its generated
/// anchors: every unconditional one, and the conditional ones where no
/// generated region takes their spans' ops; the sole readers
/// ([`sole_reader`]) are annotated before.
#[must_use]
pub fn annotates_post_anchor(spec: &poem_ir::KernelSpec, synth_regions: bool) -> bool {
    spec.stage == poem_ir::KernelStage::PostAnchor
        && !sole_reader(spec)
        && (spec.unconditional || !synth_regions)
}

/// Kernel catalog target name for this build (`"cuda"` or `"rocm"`).
#[cfg(not(feature = "rocm"))]
pub const KERNEL_TARGET: &str = "cuda";
#[cfg(feature = "rocm")]
pub const KERNEL_TARGET: &str = "rocm";

/// Built-in [`poem_ir::KernelSpec`]s compiled from `kernels/{cuda,rocm}/optim.star`.
#[must_use]
pub fn specs() -> &'static [poem_ir::KernelSpec] {
    poem_compiler::kernels::builtin_specs(KERNEL_TARGET)
}

/// Loads the compiled kernel catalog for this backend (built-in static specs +
/// optional `$PIE_HOME/kernels/` native overlay).
#[must_use]
pub fn catalog() -> poem_compiler::fuse::select::CompiledCatalog {
    poem_compiler::kernels::load_catalog(KERNEL_TARGET)
}

/// The hand rules CUDA does not hold: every site one forms folds into a
/// generated row kernel or an anchored region instead.
#[cfg(not(feature = "rocm"))]
#[must_use]
pub fn retired_forms() -> &'static [(&'static str, &'static str)] {
    &[
        ("fused.norm_rope", "last"),
        ("fused.norm_rope", "first"),
        ("fused.matmul_glu", ""),
        ("fused.matmul_softcap", ""),
        ("fused.matmul_bias", ""),
        ("fused.norm_rope_last_append", ""),
        ("fused.q_gate_norm_rope_append", "unwritten"),
    ]
}

/// What `op` reads of a seat's rows: the seat table's entry for its name,
/// but a gated unit of routed rows (each times its route's weight) reads
/// routed rows, none of the seat's, a predicted route only the prediction's,
/// an expert product that quantizes its activations its own staging, and a
/// combine that adds a shared row none of the seat's.
fn reads(op: &poem_ir::Operation) -> Reads {
    match op {
        poem_ir::Operation::Linear(
            poem_ir::Linear::MoeRoute {
                score: poem_ir::RouteScore::Predict,
                ..
            }
            | poem_ir::Linear::IndexedMatmul { quant: Some(_), .. }
            | poem_ir::Linear::WeightedSum {
                shared: Some(_), ..
            },
        ) => Reads::Nothing,
        _ => crate::kernels_cuda::seat::reads(poem_ir::Operands::name(op)),
    }
}

#[must_use]
pub fn shifted(op: &poem_ir::Operation) -> bool {
    matches!(reads(op), Reads::Rows | Reads::RowsAndLanes)
}

pub const PLANNED: [&str; 1] = ["attn.plan"];

#[must_use]
pub fn lane_shifted(op: &poem_ir::Operation) -> bool {
    reads(op) == Reads::RowsAndLanes
}

pub use crate::kernels_cuda::{EntryInfo, Reads};
pub use api::{ContractFor, Cuda, DeviceBoot, World};
pub use boot::{open, ordinal_of};
pub use error::{Fault, Result};
pub use mask::{LaneMask, Staged as StagedMask};
pub use program::{Fired, Plane as ProgramPlane, Session as ProgramSession};
pub use record::{
    AxisKey, Bodies as GraphCache, BodyCensus, BodyKey, BodyStats, BodyTally, LastCapture,
};
pub use run::{
    CacheGeometry, CachePlanning, CachePool, CacheTable, FireBindings, FireTables, Planning,
    PoolSlabs, Run, SlotTable, StructSlot, WeightRow, WeightTable,
};
pub use serve::{
    Armed, Boot, Diagnostics, EveryRung, Golden, Graphs, Knobs, Lane, Media, QueueMasks, Recording,
    Seal, Seated, Shell, WeightPin,
};

pub use blob::{
    Adapters, Binding, Site as AdapterSite, Source as AdapterSource, layer_of, role_of, site_of,
};
pub use weights::{AdapterPlane, BankSeat};
pub use window::{Cursor, Window, WindowShape, Windows};

#[cfg(test)]
mod tests {
    // The catalog sweeps here check the compiler's covers for this backend,
    // the same with or without a device runtime: they run in a device build
    // (`cuda` or `rocm`) alone, so the featureless test run does not repeat
    // them.
    use poem_ir::Operation;

    /// The formats each program is swept at.
    #[cfg(feature = "device")]
    const TARGETS: &[(poem_ir::Dtype, poem_ir::Dtype)] = &[
        (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16),
        (poem_ir::Dtype::U4g64, poem_ir::Dtype::Bf16),
    ];

    /// A split, a part and each kind of drafter, each on a small program that
    /// has it.
    #[cfg(feature = "device")]
    const ROWS: &[&str] = &[
        "qwen35(size=d9b)-u4g64-kv-bf16-tp2",
        "qwen35(size=d9b)-vision-u4g64-kv-bf16",
        "qwen35(drafter=mtp,size=d9b)-mtp-u4g64-kv-bf16",
        "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
        "qwen35(drafter=eagle,size=d0p8b)-eagle-u4g64-kv-bf16",
        "qwen36(drafter=dflash2,size=35b_a3b)-dflash2-u4g64-kv-bf16",
        "qwen38(drafter=dspark,size=27b)-dspark-u4g64-kv-bf16",
    ];

    /// Every table this backend keys by op name names an op, and every fusion
    /// rule's cover symbol is handled by custom cover dispatch: an entry under
    /// a name no op carries is never read, and an unhandled cover symbol falls
    /// back without a word.
    #[test]
    fn every_name_keyed_entry_names_an_op() {
        let specs = super::specs();
        let names_known = |name: &&str| {
            Operation::names_an_op(name) || specs.iter().any(|spec| spec.symbol == *name)
        };
        let stale: Vec<&str> = crate::kernels_cuda::seat::ENTRIES
            .iter()
            .map(|entry| entry.name)
            .chain(super::GROUPED)
            .chain(super::PLANNED)
            .chain(super::EXCLUSIVE)
            .filter(|name| !names_known(name))
            .collect();
        assert!(stale.is_empty(), "named by no op: {stale:?}");
        let unhandled: Vec<&str> = specs
            .iter()
            .map(|spec| spec.symbol.as_str())
            .filter(|sym| super::dispatch::refuses_symbol(sym))
            .collect();
        assert!(
            unhandled.is_empty(),
            "unhandled fusion cover: {unhandled:?}"
        );
    }

    /// The hand rules CUDA does not hold, their chains generated row
    /// kernels and their products' epilogues anchored regions: on every
    /// catalog deployment, fused by this backend's rules and folded (the
    /// anchors, then the chains), none of them finds a match left that it
    /// fused, so each such site is a region (`fuse::chain`) or an anchored
    /// one (`fuse::anchor`). A product's rule fused only bf16 rows against a
    /// weight stored bf16 (its dispatch ran the product and its op apart over
    /// any other), so a site over another keeps its ops; so does one whose
    /// product is no whole runs of eight wide (a two-column head), which no
    /// row skeleton carries and the rule ran apart past one row. A retired
    /// rule's op may be another rule's too (`norm_rope`'s two turns), so its
    /// sites are what it forms past the backend's.
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[test]
    fn every_site_a_retired_rule_fused_folds_into_a_region() {
        every_site_a_retired_rule_fused_folds_into_a_region_over(
            poem_compiler::catalog::deployment_sample()
                .chain(poem_compiler::catalog::targets(TARGETS))
                .chain(poem_compiler::catalog::rows(ROWS)),
        );
    }

    /// [`every_site_a_retired_rule_fused_folds_into_a_region`] over every deployment, not a sample of them.
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[test]
    #[ignore = "every row: the nightly sweep"]
    fn every_site_a_retired_rule_fused_folds_into_a_region_every_row() {
        every_site_a_retired_rule_fused_folds_into_a_region_over(
            poem_compiler::catalog::deployments()
                .chain(poem_compiler::catalog::targets(TARGETS))
                .chain(poem_compiler::catalog::rows(ROWS)),
        );
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    fn every_site_a_retired_rule_fused_folds_into_a_region_over(
        rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
    ) {
        use poem_ir::{Def, Dim, Dtype, Linear, Operation, Trace, Ty, ValueId};
        let mut wrong = Vec::new();
        let mut census = std::collections::BTreeMap::<&str, (usize, usize, usize)>::new();
        let bf16 = |t: &Trace, v: ValueId| {
            let decl = &t.values[v.0 as usize];
            match decl.def {
                Def::Weight(p) => t.params[p as usize].dtype == Dtype::Bf16,
                _ => matches!(
                    decl.ty,
                    Ty::Tensor {
                        dtype: Dtype::Bf16,
                        ..
                    }
                ),
            }
        };
        let narrow = |t: &Trace, v: ValueId| {
            matches!(&t.values[v.0 as usize].ty,
                Ty::Tensor { shape, .. } if matches!(shape.last(), Some(Dim::Const(n)) if n % 8 != 0))
        };
        let live_catalog =
            poem_compiler::kernels::builtin_catalog("cuda").for_stage(poem_ir::KernelStage::Pre);
        let retired: Vec<(&str, poem_compiler::fuse::select::CompiledCatalog)> =
            super::retired_forms()
                .iter()
                .map(|&(sym, form)| {
                    (
                        sym,
                        poem_compiler::kernels::catalog_for_forms(&[(sym, form)]),
                    )
                })
                .collect();
        let empty = std::collections::BTreeMap::new();
        let swept =
            poem_compiler::catalog::sweep_over(rows, poem_ir::Platform::Cuda, |row, trace| {
                let mut found = Vec::new();
                let covered =
                    poem_compiler::fuse::select::annotate_specs(trace, &live_catalog, &empty);
                let (anchored, _) = crate::synth::annotate_anchors(covered.clone());
                let (folded, _) = poem_compiler::fuse::cover::annotate_chains(
                    anchored,
                    &crate::synth::serves_region,
                );
                for (kernel, r_cat) in &retired {
                    let count_uncovered = |t: &Trace| {
                        let probe =
                            poem_compiler::fuse::select::annotate_specs(t.clone(), r_cat, &empty);
                        let mut held = (0usize, 0usize);
                        for c in &probe.covers {
                            if !c.candidates.iter().any(|cand| {
                                cand.call
                                    .as_ref()
                                    .is_some_and(|call| call.symbol == *kernel)
                            }) {
                                continue;
                            }
                            let already_synth = t.covers.iter().any(|existing| {
                                existing.span.start <= c.span.start
                                    && c.span.end <= existing.span.end
                            });
                            if already_synth {
                                continue;
                            }
                            let (fused_ok, thin) =
                                match probe.nodes.get(c.span.start as usize).map(|n| &n.op) {
                                    Some(Operation::Linear(Linear::Matmul {
                                        act, w, y, ..
                                    })) if matches!(
                                        *kernel,
                                        "fused.matmul_bias"
                                            | "fused.matmul_softcap"
                                            | "fused.matmul_glu"
                                    ) =>
                                    {
                                        (bf16(&probe, *act) && bf16(&probe, *w), narrow(&probe, *y))
                                    }
                                    _ => (true, false),
                                };
                            if fused_ok {
                                held.0 += 1;
                                held.1 += usize::from(thin);
                            }
                        }
                        held
                    };
                    let (here, _) = count_uncovered(&covered);
                    let (left, thin) = count_uncovered(&folded);
                    found.push((
                        *kernel,
                        here,
                        thin,
                        (left > thin).then(|| {
                            format!(
                                "{}: {} of {here} `{kernel}` sites left",
                                row.name,
                                left - thin
                            )
                        }),
                    ));
                }
                found
            });
        for (kernel, here, thin, left) in swept.into_iter().flatten() {
            let held = census.entry(kernel).or_default();
            held.0 += here;
            held.1 += usize::from(here > 0);
            held.2 += thin;
            wrong.extend(left);
        }
        eprintln!("retired sites (fused, deployments, too narrow to fold): {census:?}");
        assert!(
            census.values().all(|(sites, ..)| *sites > 0),
            "each retired rule fused somewhere: {census:?}"
        );
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A pack cover bound unconditionally (whose interior values the arena
    /// cuts) has a configure variant that takes its call's value dtypes on
    /// every catalog deployment: a variant naming another dtype declines the
    /// call at every fire, and the laminar walk below it would read the cut
    /// values (Z-Image's f32 caption and latents pad clamps against the bf16
    /// `fused.clamp`).
    #[cfg(feature = "device")]
    #[test]
    fn every_unconditional_pack_cover_has_a_variant_for_its_dtypes() {
        every_unconditional_pack_cover_has_a_variant_for_its_dtypes_over(
            poem_compiler::catalog::sample()
                .chain(poem_compiler::catalog::targets(TARGETS))
                .chain(poem_compiler::catalog::rows(ROWS)),
        );
    }

    /// [`every_unconditional_pack_cover_has_a_variant_for_its_dtypes`] over every row and split the catalog builds, not a sample of them.
    #[cfg(feature = "device")]
    #[test]
    #[ignore = "every row: the nightly sweep"]
    fn every_unconditional_pack_cover_has_a_variant_for_its_dtypes_every_row() {
        every_unconditional_pack_cover_has_a_variant_for_its_dtypes_over(
            poem_compiler::catalog::every()
                .chain(poem_compiler::catalog::targets(TARGETS))
                .chain(poem_compiler::catalog::rows(ROWS)),
        );
    }

    #[cfg(feature = "device")]
    fn every_unconditional_pack_cover_has_a_variant_for_its_dtypes_over(
        rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
    ) {
        let catalog = poem_compiler::kernels::builtin_catalog(super::KERNEL_TARGET);
        let empty = std::collections::BTreeMap::new();
        let unfit: Vec<String> =
            poem_compiler::catalog::sweep_over(rows, poem_ir::Platform::Cuda, |row, trace| {
                #[cfg(feature = "rocm")]
                let trace = crate::split_arm::split_into_arms(trace);
                let covered = poem_compiler::fuse::select::annotate_specs(trace, &catalog, &empty);
                let dtype_of = |symbol: &str, call: &poem_ir::BoundCall, slot: &str| {
                    let pat = catalog.patterns.iter().find(|p| p.symbol == symbol)?;
                    let value = pat
                        .ins
                        .iter()
                        .position(|n| n == slot)
                        .and_then(|at| call.ins.get(at))
                        .or_else(|| {
                            pat.outs
                                .iter()
                                .position(|n| n == slot)
                                .and_then(|at| call.outs.get(at))
                        })
                        .copied()
                        .flatten()?;
                    let decl = covered.values.get(value.0 as usize)?;
                    match (&decl.def, &decl.ty) {
                        (
                            poem_ir::Def::Op(_) | poem_ir::Def::Input(_),
                            poem_ir::Ty::Tensor { dtype, .. },
                        ) => Some(*dtype),
                        _ => None,
                    }
                };
                covered
                    .covers
                    .iter()
                    .flat_map(|cover| &cover.candidates)
                    .filter(|cand| {
                        !cand.may_decline
                            && matches!(cand.guard, poem_ir::RealizeGuard::Unconditional)
                    })
                    .filter_map(|cand| {
                        let poem_ir::Binding::Pack(id) = cand.binding else {
                            return None;
                        };
                        let call = cand.call.as_ref()?;
                        let poem_ir::KernelImpl::PoemConfigure(cfg) =
                            &catalog.specs.get(id.0 as usize)?.impl_
                        else {
                            return None;
                        };
                        let takes = cfg.builtin_fallback
                            || cfg.variants.is_empty()
                            || cfg.variants.iter().any(|variant| {
                                variant.when.iter().all(|(key, want)| {
                                    match (key.strip_suffix(".dtype"), want) {
                                        (Some(slot), poem_ir::WhenValue::Dtype(want)) => {
                                            dtype_of(&call.symbol, call, slot)
                                                .is_none_or(|have| have == *want)
                                        }
                                        _ => true,
                                    }
                                })
                            });
                        (!takes).then(|| format!("{}: {}", row.name, call.symbol))
                    })
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect();
        assert!(
            unfit.is_empty(),
            "bound with no variant for its dtypes: {unfit:?}"
        );
    }

    /// Every cover symbol this backend's rules form on a catalog deployment is
    /// one its dispatch fires.
    #[cfg(feature = "device")]
    #[test]
    fn every_fused_op_its_rules_form_is_one_dispatch_fires() {
        every_fused_op_its_rules_form_is_one_dispatch_fires_over(
            poem_compiler::catalog::sample()
                .chain(poem_compiler::catalog::targets(TARGETS))
                .chain(poem_compiler::catalog::rows(ROWS)),
        );
    }

    /// [`every_fused_op_its_rules_form_is_one_dispatch_fires`] over every row and split the catalog builds, not a sample of them.
    #[cfg(feature = "device")]
    #[test]
    #[ignore = "every row: the nightly sweep"]
    fn every_fused_op_its_rules_form_is_one_dispatch_fires_every_row() {
        every_fused_op_its_rules_form_is_one_dispatch_fires_over(
            poem_compiler::catalog::every()
                .chain(poem_compiler::catalog::targets(TARGETS))
                .chain(poem_compiler::catalog::rows(ROWS)),
        );
    }

    #[cfg(feature = "device")]
    fn every_fused_op_its_rules_form_is_one_dispatch_fires_over(
        rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
    ) {
        let catalog = poem_compiler::kernels::builtin_catalog(super::KERNEL_TARGET);
        let empty = std::collections::BTreeMap::new();
        let refused: std::collections::BTreeSet<String> =
            poem_compiler::catalog::sweep_over(rows, poem_ir::Platform::Cuda, |row, trace| {
                #[cfg(feature = "rocm")]
                let trace = crate::split_arm::split_into_arms(trace);
                let covered = poem_compiler::fuse::select::annotate_specs(trace, &catalog, &empty);
                covered
                    .covers
                    .iter()
                    .flat_map(|cover| &cover.candidates)
                    .filter_map(|cand| cand.call.as_ref())
                    .filter(|call| crate::dispatch::refuses_symbol(&call.symbol))
                    .map(|call| format!("{}: {}", row.name, call.symbol))
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect();
        assert!(refused.is_empty(), "formed, then refused: {refused:?}");
    }

    /// Regression test for AMD MI300X P1: Qwen3-0.6B on ROCm must annotate and
    /// configure BOTH `fused.qkv_fused_qknorm_rope_vnorm_write` (stage `pre`)
    /// and `fused.residual_add_rmsnorm` (stage `post_anchor`, `unconditional`)
    /// before `synth_regions` runs, so decode does not fall back to 9 separate
    /// kernels per layer.
    #[cfg(feature = "rocm")]
    #[test]
    fn rocm_qwen3_decode_fusions_annotate_and_configure() {
        let catalog = poem_compiler::kernels::builtin_catalog("rocm");
        let empty = std::collections::BTreeMap::new();
        let row = poem_compiler::catalog::deployment("qwen3(size=0p6b)-bf16-kv-bf16")
            .expect("qwen3(size=0p6b)-bf16-kv-bf16");
        let trace = row.trace(poem_ir::Platform::Cuda);
        let trace = crate::split_arm::split_into_arms(trace);
        // Mirror `serve/load.rs` ROCm annotation order: Pre -> PostAnchor (unconditional)
        let trace = poem_compiler::fuse::select::annotate_specs_where(
            trace,
            &catalog,
            |spec| spec.stage == poem_ir::KernelStage::Pre,
            &empty,
        );
        let trace = poem_compiler::fuse::select::annotate_specs_where(
            trace,
            &catalog,
            |spec| spec.stage == poem_ir::KernelStage::PostAnchor && spec.unconditional,
            &empty,
        );
        let mut qkv_covers = 0usize;
        let mut res_norm_covers = 0usize;
        for cover in &trace.covers {
            for cand in &cover.candidates {
                if let Some(call) = cand.call.as_ref() {
                    if call.symbol == "fused.qkv_fused_qknorm_rope_vnorm_write" {
                        qkv_covers += 1;
                    } else if call.symbol == "fused.residual_add_rmsnorm" {
                        res_norm_covers += 1;
                    }
                }
            }
        }
        assert!(
            qkv_covers >= 28,
            "Qwen3-0.6B on ROCm must annotate >= 28 fused.qkv_fused_qknorm_rope_vnorm_write covers (got {qkv_covers})"
        );
        assert!(
            res_norm_covers >= 28,
            "Qwen3-0.6B on ROCm must annotate >= 28 fused.residual_add_rmsnorm covers (got {res_norm_covers})"
        );

        // Regression for Bug A (no BoundCall input/output elided) and Bug B
        // (`BoundAttr::None` returns default in Starlark `call.attr(name, default)`):
        // verify across Qwen3-0.6B, Qwen3-micro-text, Qwen3.5-tiny, Nemotron3-nano-mini,
        // and MiMo-26-flash-mini that EVERY annotated cover has zero elided BoundCall
        // values and EVERY PoemConfigure cover evaluates cleanly without Starlark errors.
        let mut slots_map: std::collections::HashMap<String, crate::plugins::SlotNames> =
            std::collections::HashMap::new();
        for p in &catalog.patterns {
            slots_map
                .entry(p.symbol.clone())
                .or_insert_with(|| crate::plugins::SlotNames {
                    ins: p.ins.clone(),
                    outs: p.outs.clone(),
                    attrs: p.attrs.clone(),
                });
        }
        let dev = poem::star::pattern::DevSnapshot {
            target: "rocm".to_owned(),
            sm_major: 9,
            sm_minor: 4,
            sm_count: 304,
            max_smem: 65536,
            max_smem_optin: 65536,
            ipc_p2p: false,
            max_storage_buffers: 16,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            ..Default::default()
        };
        let deployments = [
            "qwen3(size=0p6b)-bf16-kv-bf16",
            "qwen35(size=micro)-bf16-kv-bf16",
            "qwen35(size=tiny)-bf16-kv-bf16",
            "nemotron_h(experts=16,layers=6,size=nano)-bf16-kv-bf16",
            "mimo26-flash-mini-bf16-kv-bf16",
        ];
        for name in deployments {
            let Some(dep) = poem_compiler::catalog::deployment(name) else {
                continue;
            };
            let tr = crate::split_arm::split_into_arms(dep.trace(poem_ir::Platform::Cuda));
            let tr = poem_compiler::fuse::select::annotate_specs_where(
                tr,
                &catalog,
                |spec| spec.stage == poem_ir::KernelStage::Pre,
                &empty,
            );
            let tr = poem_compiler::fuse::select::annotate_specs_where(
                tr,
                &catalog,
                |spec| spec.stage == poem_ir::KernelStage::PostAnchor && spec.unconditional,
                &empty,
            );
            let tr = poem_compiler::fuse::select::annotate_specs_where(
                tr,
                &catalog,
                |spec| spec.stage == poem_ir::KernelStage::PostChain,
                &empty,
            );
            let classes = poem_ir::check::classes::resolve_classes(&tr)
                .unwrap_or_else(|e| panic!("{name}: classes: {e:?}"));
            let elided = poem_ir::cover::elided_values(&tr, &classes);
            let mut qkv_configured = 0usize;
            let mut norm_mm_configured = 0usize;
            let mut norm_mlp_configured = 0usize;
            for cover in &tr.covers {
                for cand in &cover.candidates {
                    let Some(call) = cand.call.as_ref() else {
                        continue;
                    };
                    for &vid in call.ins.iter().flatten().chain(call.outs.iter().flatten()) {
                        assert!(
                            !elided[vid.0 as usize],
                            "{name}: BoundCall `{}` references elided ValueId({}) (would panic at run.rs:2236)",
                            call.symbol, vid.0
                        );
                    }
                    let poem_ir::Binding::Pack(bid) = cand.binding else {
                        continue;
                    };
                    let Some(spec) = catalog.specs.get(bid.0 as usize) else {
                        continue;
                    };
                    if let poem_ir::KernelImpl::PoemConfigure(cfg) = &spec.impl_ {
                        let snap = crate::plugins::build_call_snapshot_from_trace(
                            &tr,
                            call,
                            slots_map.get(&call.symbol),
                            1,
                        );
                        let plan = poem::star::pattern::eval_configure_variants(cfg, &snap, &dev)
                            .unwrap_or_else(|e| {
                                panic!("{name}: configure() failed for `{}`: {e}", call.symbol)
                            });
                        if plan.is_some() {
                            match call.symbol.as_str() {
                                "fused.qkv_fused_qknorm_rope_vnorm_write" => qkv_configured += 1,
                                "fused.residual_add_rmsnorm_matmul" => norm_mm_configured += 1,
                                "fused.residual_add_rmsnorm_matmul_swiglu_matmul" => {
                                    norm_mlp_configured += 1;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            if name == "qwen3(size=0p6b)-bf16-kv-bf16" {
                assert!(
                    qkv_configured >= 28,
                    "Qwen3-0.6B on ROCm must configure >= 28 qkv_fused covers (got {qkv_configured})"
                );
                assert!(
                    norm_mm_configured >= 27,
                    "Qwen3-0.6B on ROCm must configure >= 27 fused.residual_add_rmsnorm_matmul covers (got {norm_mm_configured})"
                );
                assert!(
                    norm_mlp_configured >= 28,
                    "Qwen3-0.6B on ROCm must configure >= 28 fused.residual_add_rmsnorm_matmul_swiglu_matmul covers (got {norm_mlp_configured})"
                );
            }
        }
    }

    /// Every RMSNorm site across every catalog deployment is claimed by a CUDA
    /// `fused.*` cover (`fused.rmsnorm` or a larger fused cover such as
    /// `fused.residual_add_rmsnorm`, `fused.norm_rope_pair`, `fused.hc_pre`,
    /// `fused.res_blend_rmsnorm`, etc.) — zero uncovered rmsnorm sites slip
    /// through to primitive ops.
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[test]
    fn every_catalog_rmsnorm_site_is_covered_on_cuda() {
        let platform = poem_ir::Platform::Cuda;
        let catalog = poem_compiler::kernels::builtin_catalog("cuda");
        let empty = std::collections::BTreeMap::new();
        let mut uncovered = Vec::new();
        let mut total_sites = 0usize;
        let mut seen_models = std::collections::BTreeSet::new();
        for row in poem_compiler::catalog::deployments()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS))
        {
            if !seen_models.insert(row.model.id.clone()) {
                continue;
            }
            let Ok(trace) = row.try_trace(platform) else {
                continue;
            };
            let covered = poem_compiler::fuse::select::annotate_specs(trace, &catalog, &empty);
            let mut i = 0usize;
            while i < covered.nodes.len() {
                let matched = poem_ir::decode_rmsnorm_ops_prefix(&covered.nodes[i..])
                    .map(|(len, _)| ("rmsnorm", len))
                    .or_else(|| {
                        poem_ir::decode_rmsnorm_gated_prefix(&covered.nodes[i..])
                            .map(|(len, _)| ("rmsnorm_gated", len))
                    });
                if let Some((kind, len)) = matched {
                    total_sites += 1;
                    let start = i as u32;
                    let end = (i + len) as u32;
                    let has_pack_cover = covered.covers.iter().any(|c| {
                        c.span.start <= start
                            && c.span.end >= end
                            && c.candidates
                                .iter()
                                .any(|cand| matches!(cand.binding, poem_ir::Binding::Pack(_)))
                    });
                    if !has_pack_cover {
                        uncovered.push(format!("{}: {kind} at {start}..{end}", row.name));
                    }
                    i += len;
                } else {
                    i += 1;
                }
            }
        }
        assert!(total_sites > 0, "catalog must contain rmsnorm sites");
        assert!(
            uncovered.is_empty(),
            "uncovered rmsnorm sites ({} of {total_sites}):\n{}",
            uncovered.len(),
            uncovered.join("\n")
        );
        // Every model package must route RMSNorm through `models/lib/norm.poem`.
        let models_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let canonical = models_dir.join("lib/norm.poem");
        let mut stack = vec![models_dir];
        let mut direct_calls = Vec::new();
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("read models dir") {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "poem") && path != canonical {
                    let src = std::fs::read_to_string(&path).expect("read .poem");
                    if src.contains("ops.elemwise.rmsnorm") {
                        direct_calls.push(path.display().to_string());
                    }
                }
            }
        }
        assert!(
            direct_calls.is_empty(),
            "direct ops.elemwise.rmsnorm* calls outside models/lib/norm.poem: {direct_calls:?}"
        );
    }

    /// No `SynthRegion` / `SynthAnchored` / `SynthEpilogue` cover of a catalog
    /// deployment, annotated and planned, lands an output over one of its inputs.
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[test]
    fn no_region_of_a_catalog_deployment_lands_over_its_inputs() {
        no_region_of_a_catalog_deployment_lands_over_its_inputs_over(
            poem_compiler::catalog::deployment_sample()
                .chain(poem_compiler::catalog::targets(TARGETS))
                .chain(poem_compiler::catalog::rows(ROWS)),
        );
    }

    /// [`no_region_of_a_catalog_deployment_lands_over_its_inputs`] over every deployment, not a sample of them.
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[test]
    #[ignore = "every row: the nightly sweep"]
    fn no_region_of_a_catalog_deployment_lands_over_its_inputs_every_row() {
        no_region_of_a_catalog_deployment_lands_over_its_inputs_over(
            poem_compiler::catalog::deployments()
                .chain(poem_compiler::catalog::targets(TARGETS))
                .chain(poem_compiler::catalog::rows(ROWS)),
        );
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    fn no_region_of_a_catalog_deployment_lands_over_its_inputs_over(
        rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
    ) {
        let (mut wrong, mut held, mut planned, mut unplanned) =
            (Vec::new(), 0usize, 0usize, Vec::new());
        let profile = poem_compiler::DeviceProfile::default();
        let catalog = poem_compiler::kernels::builtin_catalog("cuda");
        let empty = std::collections::BTreeMap::new();
        // Each deployment's region reads the arena holds and those it lands
        // over, or its name where it is not planned; none where no region.
        let swept = poem_compiler::catalog::sweep_over(
            rows,
            poem_ir::Platform::Cuda,
            |row, trace| -> Option<Result<(usize, Vec<String>), String>> {
                let (mut held, mut wrong) = (0usize, Vec::new());
                let covered = poem_compiler::fuse::select::annotate_specs(trace, &catalog, &empty);
                let (anchored, _) = crate::synth::annotate_anchors(covered);
                let (folded, _) = poem_compiler::fuse::cover::annotate_chains(
                    anchored,
                    &crate::synth::serves_region,
                );
                let regions: Vec<(Vec<poem_ir::ValueId>, Vec<poem_ir::ValueId>)> = folded
                    .covers
                    .iter()
                    .filter_map(|cover| {
                        let is_synth = cover.candidates.iter().any(|c| {
                            matches!(
                                c.binding,
                                poem_ir::Binding::SynthRegion(_)
                                    | poem_ir::Binding::SynthAnchored(_)
                                    | poem_ir::Binding::SynthEpilogue(_)
                            )
                        });
                        is_synth.then(|| (cover.ins.clone(), cover.outs.clone()))
                    })
                    .collect();
                if regions.is_empty() {
                    return None;
                }
                let load = engine::load::Budgets {
                    max_lanes: 4,
                    max_tokens: 2048,
                    ..engine::load::Budgets::default()
                };
                let mut budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 2048));
                if let Some(ladder) = crate::api::patch_ladder(&folded, &load) {
                    budgets = budgets.with_patches(ladder);
                }
                if let Some(ladder) =
                    poem_compiler::VoxelLadder::of(&folded, Some(4096), None, load.max_lanes)
                {
                    budgets = budgets.with_voxels(ladder);
                }
                let Ok(compiled) = poem_compiler::compile_axes(&folded, &budgets, &profile) else {
                    return Some(Err(row.name.clone()));
                };
                let arena = &compiled.arena;
                let fire = poem_compiler::FireRows::ceilings(&budgets);
                for (ins, outs) in regions {
                    for out in &outs {
                        for input in &ins {
                            let shared = arena.root(*out) == arena.root(*input);
                            let overlap =
                                match (arena.window(*out, fire), arena.window(*input, fire)) {
                                    (Some(a), Some(b)) => {
                                        held += 1;
                                        a.offset < b.offset + b.bytes
                                            && b.offset < a.offset + a.bytes
                                    }
                                    _ => false,
                                };
                            if shared || overlap {
                                wrong.push(format!("{}: {out:?} over {input:?}", row.name));
                            }
                        }
                    }
                }
                Some(Ok((held, wrong)))
            },
        );
        for row in swept.into_iter().flatten() {
            match row {
                Ok((reads, over)) => {
                    planned += 1;
                    held += reads;
                    wrong.extend(over);
                }
                Err(name) => unplanned.push(name),
            }
        }
        eprintln!(
            "{planned} deployments planned, {held} region reads the arena holds, not planned: \
             {unplanned:?}"
        );
        assert!(held > 0, "a region reads a value the arena holds");
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
