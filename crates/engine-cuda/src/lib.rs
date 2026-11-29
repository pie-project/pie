#[cfg(all(feature = "cuda", feature = "rocm"))]
compile_error!("`cuda` and `rocm` are each this engine's device runtime; a build carries one");

// The engine names its kernels `kernels_cuda`; on ROCm they are kernels-rocm's.
#[cfg(feature = "rocm")]
extern crate kernels_rocm as kernels_cuda;

pub mod adapter;
pub mod api;
pub mod arena;
pub mod blob;
pub mod boot;
pub mod check;
pub mod checkpoint_serving;
pub mod chip;
pub mod comm;
pub mod device;
mod dispatch;
pub mod dissect;
pub mod ep;
mod error;
pub mod experts;
pub mod exports;
pub mod group;
pub mod inputs;
pub(crate) mod landing_ring;
pub mod lockstep;
pub mod mask;
pub mod narrow;
pub mod program;
pub mod rates;
pub mod record;
pub mod replay;
pub mod run;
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

pub const GROUPED: [&str; 1] = ["linear.lora_correct"];

/// The fusions this backend implements: the compiler runs these rules alone,
/// so each forms only fused ops this backend's dispatch fires. A rule it does
/// not hold (`matmul_swiglu_matmul`, which Metal splits across engines)
/// leaves its primitives alone here.
#[cfg(not(feature = "rocm"))]
pub static FUSIONS: std::sync::LazyLock<Vec<poem_compiler::fuse::Rule>> =
    std::sync::LazyLock::new(|| {
        use poem_compiler::fuse::rules;
        vec![
            rules::qkv_fused_padded(),
            rules::residual_add_rmsnorm(),
            rules::residual_add(),
            rules::moe_mega(),
            rules::moe_experts(),
            rules::moe_select_glu(),
            rules::matmul_moe_route(),
            rules::matmul_split_rows(),
            rules::norm_rope_last_append_rows(),
            rules::lse_sink(),
            rules::pool_attention(),
            rules::pool_compress(),
            rules::mla_prefill_expanded(),
            rules::norm_rope_pair(),
            rules::index_topk_rope(),
            rules::hc_prenorm_project(),
            rules::hc_gates_norm(),
            rules::res_blend_rmsnorm(),
            rules::hc_fold_pre(),
            rules::hc_pre(),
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
#[cfg(feature = "rocm")]
pub static FUSIONS: std::sync::LazyLock<Vec<poem_compiler::fuse::Rule>> =
    std::sync::LazyLock::new(|| {
        use poem_compiler::fuse::rules::{self, Intermediates, Rotated};
        use poem_ir::GluAct;
        vec![
            rules::qkv_fused_qknorm_rope_vnorm_write(),
            rules::rmsnorm_residual_add(),
            rules::residual_add_rmsnorm_matmul(),
            rules::residual_add_rmsnorm_matmul_swiglu_matmul(),
            rules::residual_add_rmsnorm(),
            rules::residual_add(),
            rules::matmul_glu(&[GluAct::GegluTanh]),
            rules::matmul_softcap(),
            rules::softcap(),
            rules::mla_latents_rope(),
            rules::mla_latents(),
            rules::hc_mix(),
            rules::hc_inject(),
            rules::clamp(),
            rules::standardize(),
            rules::ple_gate(),
            rules::hc_rmsnorm_f32(),
            rules::hc_gates(),
            rules::hc_collapse(),
            rules::hc_fold(),
            rules::merge_lse(),
            rules::index_layernorm_rope(),
            rules::index_rope(),
            rules::gate_sigmoid_mul(),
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
            rules::matmul_bias(),
            rules::matmul_swiglu_matmul(),
            rules::moe_experts(),
            rules::norm_rope(Rotated::First),
            rules::hc_norm_project(),
            rules::gdn_step(),
            rules::q_gate_norm_rope_append(Intermediates::Written),
            rules::rmsnorm(),
        ]
    });

/// The hand rules CUDA does not hold: every site one forms folds into a
/// generated row kernel or an anchored region instead.
#[cfg(not(feature = "rocm"))]
#[must_use]
pub fn retired() -> Vec<poem_compiler::fuse::Rule> {
    use poem_compiler::fuse::rules;
    vec![
        rules::norm_rope(rules::Rotated::Last),
        rules::norm_rope(rules::Rotated::First),
        rules::matmul_glu(&[poem_ir::GluAct::GegluTanh, poem_ir::GluAct::Swiglu]),
        rules::matmul_softcap(),
        rules::matmul_bias(),
        rules::qkv_fused_qknorm_rope_vnorm_write(),
        rules::norm_rope_last_append(),
        rules::q_gate_norm_rope_append(rules::Intermediates::Unwritten),
    ]
}

#[cfg(not(feature = "rocm"))]
const RESIDUAL_NORM: &str = "fused.residual_add_rmsnorm";

#[cfg(not(feature = "rocm"))]
#[must_use]
pub fn fusions(chip: &profile::Profile) -> Vec<&'static poem_compiler::fuse::Rule> {
    poem_compiler::fuse::flags::on(chip, &FUSIONS)
        .into_iter()
        .filter(|rule| rule.kernel() != RESIDUAL_NORM)
        .collect()
}

#[cfg(not(feature = "rocm"))]
#[must_use]
pub fn residual_norms(
    chip: &profile::Profile,
    synth_regions: bool,
) -> Vec<&'static poem_compiler::fuse::Rule> {
    poem_compiler::fuse::flags::on(chip, &FUSIONS)
        .into_iter()
        .filter(|rule| !synth_regions && rule.kernel() == RESIDUAL_NORM)
        .collect()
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
            | poem_ir::Linear::MoeSelect { quant: Some(_), .. }
            | poem_ir::Linear::MoeCombine {
                shared: Some(_), ..
            },
        ) => Reads::Nothing,
        _ => kernels_cuda::seat::reads(poem_ir::Operands::name(op)),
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

pub use api::{ContractFor, Cuda, DeviceBoot, World};
pub use boot::{open, ordinal_of};
pub use error::{Fault, Result};
pub use group::{Group, open_group};
pub use kernels_cuda::{EntryInfo, Reads};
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
    use poem_ir::Operation;

    /// Every table this backend keys by op name names an op, and every fusion
    /// rule's cover symbol is handled by custom cover dispatch: an entry under
    /// a name no op carries is never read, and an unhandled cover symbol falls
    /// back without a word.
    #[test]
    fn every_name_keyed_entry_names_an_op() {
        let stale: Vec<&str> = kernels_cuda::seat::ENTRIES
            .iter()
            .map(|entry| entry.name)
            .chain(super::GROUPED)
            .chain(super::PLANNED)
            .chain(super::EXCLUSIVE)
            .filter(|name| !Operation::names_an_op(name))
            .collect();
        assert!(stale.is_empty(), "named by no op: {stale:?}");
        let unhandled: Vec<&str> = super::FUSIONS
            .iter()
            .map(poem_compiler::fuse::Rule::kernel)
            .filter(|sym| super::dispatch::refuses_symbol(sym))
            .collect();
        assert!(unhandled.is_empty(), "unhandled fusion cover: {unhandled:?}");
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
    #[cfg(not(feature = "rocm"))]
    #[test]
    fn every_site_a_retired_rule_fused_folds_into_a_region() {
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
        let retired = super::retired();
        let live_pack = poem_compiler::fuse::cover::compile_pack("cuda", super::FUSIONS.iter());
        for row in poem_compiler::catalog::deployments() {
            let Ok(trace) = row.try_trace(poem_ir::Platform::Cuda) else {
                continue;
            };
            let covered =
                poem_compiler::fuse::cover::annotate_rules(trace, super::FUSIONS.iter(), &live_pack);
            let (anchored, _) = crate::synth::annotate_anchors(covered.clone());
            let (folded, _) =
                poem_compiler::fuse::cover::annotate_chains(anchored, &crate::synth::serves_region);
            for rule in &retired {
                let kernel = rule.kernel();
                let r_pack = poem_compiler::fuse::cover::compile_pack("cuda", [rule]);
                let Some(rb) = r_pack.by_symbol(kernel) else {
                    continue;
                };
                // Count uncovered sites matched by `rule` (excluding sites already covered by
                // live covers or synthesized regions/anchors).
                let count_uncovered = |t: &Trace| {
                    let probe = poem_compiler::fuse::cover::annotate_rules(t.clone(), [rule], &r_pack);
                    let mut held = (0usize, 0usize);
                    for c in &probe.covers {
                        if !c
                            .candidates
                            .iter()
                            .any(|cand| cand.binding == poem_ir::Binding::Pack(rb.id))
                        {
                            continue;
                        }
                        // Check if any existing synth/live cover already covers this span.
                        let already_synth = t.covers.iter().any(|existing| {
                            existing.span.start <= c.span.start && c.span.end <= existing.span.end
                        });
                        if already_synth {
                            continue;
                        }
                        let (fused_ok, thin) = match probe.nodes.get(c.span.start as usize).map(|n| &n.op) {
                            Some(Operation::Linear(Linear::Matmul { act, w, y, .. }))
                                if matches!(
                                    kernel,
                                    "fused.matmul_bias" | "fused.matmul_softcap" | "fused.matmul_glu"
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
                let held = census.entry(kernel).or_default();
                held.0 += here;
                held.1 += usize::from(here > 0);
                held.2 += thin;
                if left > thin {
                    wrong.push(format!(
                        "{}: {} of {here} `{kernel}` sites left",
                        row.name,
                        left - thin
                    ));
                }
            }
        }
        eprintln!("retired sites (fused, deployments, too narrow to fold): {census:?}");
        assert!(
            census.values().all(|(sites, ..)| *sites > 0),
            "each retired rule fused somewhere: {census:?}"
        );
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Every cover symbol this backend's rules form on a catalog deployment is
    /// one its dispatch fires.
    #[test]
    fn every_fused_op_its_rules_form_is_one_dispatch_fires() {
        let mut refused = std::collections::BTreeSet::new();
        let platform = poem_ir::Platform::Cuda;
        #[cfg(not(feature = "rocm"))]
        let target = "cuda";
        #[cfg(feature = "rocm")]
        let target = "rocm";
        let pack = poem_compiler::fuse::cover::compile_pack(target, super::FUSIONS.iter());
        let whole = poem_compiler::catalog::deployments()
            .filter_map(|row| Some((row.name.clone(), row.try_trace(platform).ok()?)));
        let split = poem_compiler::catalog::traced_splits(platform).map(|(row, t)| (row.name, t));
        for (name, trace) in whole.chain(split) {
            #[cfg(feature = "rocm")]
            let trace = crate::split_arm::split_into_arms(trace);
            let covered =
                poem_compiler::fuse::cover::annotate_rules(trace, super::FUSIONS.iter(), &pack);
            for cover in &covered.covers {
                for cand in &cover.candidates {
                    if let poem_ir::Binding::Pack(id) = cand.binding
                        && let Some(binding) = pack.get(id)
                        && crate::dispatch::refuses_symbol(&binding.symbol)
                    {
                        refused.insert(format!("{name}: {}", binding.symbol));
                    }
                }
            }
        }
        assert!(refused.is_empty(), "formed, then refused: {refused:?}");
    }

    /// Every RMSNorm site across every catalog deployment is claimed by a CUDA
    /// `fused.*` cover (`fused.rmsnorm` or a larger fused cover such as
    /// `fused.residual_add_rmsnorm`, `fused.norm_rope_pair`, `fused.hc_pre`,
    /// `fused.res_blend_rmsnorm`, etc.) — zero uncovered rmsnorm sites slip
    /// through to primitive ops.
    #[cfg(not(feature = "rocm"))]
    #[test]
    fn every_catalog_rmsnorm_site_is_covered_on_cuda() {
        let platform = poem_ir::Platform::Cuda;
        let pack = poem_compiler::fuse::cover::compile_pack("cuda", super::FUSIONS.iter());
        let mut uncovered = Vec::new();
        let mut total_sites = 0usize;
        let mut seen_models = std::collections::BTreeSet::new();
        for row in poem_compiler::catalog::deployments() {
            if !seen_models.insert(row.model.id.clone()) {
                continue;
            }
            let Ok(trace) = row.try_trace(platform) else {
                continue;
            };
            let covered =
                poem_compiler::fuse::cover::annotate_rules(trace, super::FUSIONS.iter(), &pack);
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
    #[cfg(not(feature = "rocm"))]
    #[test]
    fn no_region_of_a_catalog_deployment_lands_over_its_inputs() {
        let (mut wrong, mut held, mut planned, mut unplanned) =
            (Vec::new(), 0usize, 0usize, Vec::new());
        let profile = poem_compiler::DeviceProfile::default();
        let pack = poem_compiler::fuse::cover::compile_pack("cuda", super::FUSIONS.iter());
        for row in poem_compiler::catalog::deployments() {
            let Ok(trace) = row.try_trace(poem_ir::Platform::Cuda) else {
                continue;
            };
            let covered =
                poem_compiler::fuse::cover::annotate_rules(trace, super::FUSIONS.iter(), &pack);
            let (anchored, _) = crate::synth::annotate_anchors(covered);
            let (folded, _) =
                poem_compiler::fuse::cover::annotate_chains(anchored, &crate::synth::serves_region);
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
                continue;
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
                unplanned.push(row.name.clone());
                continue;
            };
            planned += 1;
            let arena = &compiled.arena;
            let fire = poem_compiler::FireRows::ceilings(&budgets);
            for (ins, outs) in regions {
                for out in &outs {
                    for input in &ins {
                        let shared = arena.root(*out) == arena.root(*input);
                        let overlap = match (arena.window(*out, fire), arena.window(*input, fire)) {
                            (Some(a), Some(b)) => {
                                held += 1;
                                a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes
                            }
                            _ => false,
                        };
                        if shared || overlap {
                            wrong.push(format!("{}: {out:?} over {input:?}", row.name));
                        }
                    }
                }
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
