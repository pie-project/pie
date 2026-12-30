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

/// Whether `spec` is a post-anchor kernel a load annotates whatever else it
/// generates, and ahead of a join's branches laid side by side: one its
/// manifest declares the only reader of something its span holds
/// ([`poem_ir::KernelSpec::sole_reader`]), so no region or primitive serves
/// the span without it.
#[must_use]
pub fn sole_reader(spec: &poem_ir::KernelSpec) -> bool {
    spec.stage == poem_ir::KernelStage::PostAnchor && spec.sole_reader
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

/// The stored formats this build's kernels read only widened, though CUDA's
/// platform, which it lowers for, reads them as stored: ROCm has no PTQ1_0
/// ternary products and no dense MXFP4 one (its routed ones it has), and its
/// FP8 matrix core takes a row of block FP8 whole blocks at a time. A deployment for this engine holds such a weight at
/// the model's own precision.
#[cfg(not(feature = "rocm"))]
pub const UNREAD_STORED: &[poem_ir::Unread] = &[];
#[cfg(feature = "rocm")]
pub const UNREAD_STORED: &[poem_ir::Unread] = &[
    poem_ir::Unread {
        dtype: poem_ir::Dtype::Ptq1_0,
        step: None,
        dense: false,
    },
    poem_ir::Unread {
        dtype: poem_ir::Dtype::Mxfp4,
        step: None,
        dense: true,
    },
    poem_ir::Unread {
        dtype: poem_ir::Dtype::E4m3tile128,
        step: Some(128),
        dense: false,
    },
];

/// The built-in [`poem_ir::KernelSpec`]s, from `kernels/{cuda,rocm}`.
#[must_use]
pub fn specs() -> &'static [poem_ir::KernelSpec] {
    poem_compiler::kernels::builtin_specs(KERNEL_TARGET)
}

/// Loads the compiled kernel catalog for this backend (built-in static specs +
/// optional `<kernels_dir>/` native overlay).
#[must_use]
pub fn catalog() -> poem_compiler::fuse::select::CompiledCatalog {
    poem_compiler::kernels::load_catalog(KERNEL_TARGET)
}

/// The rules a load under `chip` plans with: this backend's whose `fuse.*`
/// flags are on, an attention residual's from as many blocks as its one
/// kernel leads generated regions at (`compiler.res_blend_from`).
#[must_use]
pub fn rules(chip: &profile::Profile) -> poem_compiler::fuse::select::CompiledCatalog {
    let on = poem_compiler::fuse::flags::on(chip, &catalog());
    #[cfg(feature = "rocm")]
    return on;
    #[cfg(not(feature = "rocm"))]
    {
        let from = chip.get::<crate::chip::ResBlendFrom>().0;
        on.with_alts(|spec, alt| {
            spec.symbol != "fused.res_blend"
                || alt.consts.iter().any(|(name, held)| {
                    name == "blocks"
                        && matches!(held, poem_ir::BoundAttr::U32(k) if from > 0 && *k >= from)
                })
        })
    }
}

/// What `op` reads of a seat's rows: the seat table's entry for its name,
/// but a gated unit of routed rows (each times its route's weight) reads
/// routed rows, none of the seat's, an expert product that quantizes its activations its own staging, and a
/// combine that adds a shared row none of the seat's.
fn reads(op: &poem_ir::Operation) -> Reads {
    match op {
        poem_ir::Operation::Linear(
            poem_ir::Linear::IndexedMatmul { quant: Some(_), .. }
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
    /// has it; and DeepSeek V4.1, whose window keys (no head-normed query
    /// beside them, and its DSpark stages' alone) a program's default size
    /// does not trace.
    #[cfg(feature = "device")]
    const ROWS: &[&str] = &[
        "deepseek4(size=v4p1_flash)-bf16-kv-bf16",
        "qwen35(size=d9b)-u4g64-kv-bf16-tp2",
        "qwen35(size=d9b)-vision-u4g64-kv-bf16",
        "qwen35(drafter=mtp,size=d9b)-mtp-u4g64-kv-bf16",
        "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
        "qwen35(drafter=eagle,size=d0p8b)-eagle-u4g64-kv-bf16",
        "qwen35(drafter=dflash2,size=3p6_35b_a3b)-dflash2-u4g64-kv-bf16",
        "qwen35(drafter=dspark,size=3p8_27b)-dspark-u4g64-kv-bf16",
    ];

    /// Every table this backend keys by op name names an op or a cover symbol:
    /// an entry under a name none carries is never read.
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
    }

    /// The covers this backend's rules form on every catalog deployment, each
    /// traced and covered once: a pack bound unconditionally has a variant
    /// for its call's dtypes ([`unfit`]), a pack launches by each float
    /// operand's dtype ([`blind`]), and on CUDA a norm is always a pack's
    /// ([`uncovered_norms`]) and a generated region never lands over its
    /// inputs ([`regions_over_their_inputs`]).
    #[cfg(feature = "device")]
    #[test]
    fn every_catalog_cover_keeps_its_rules() {
        let catalog = poem_compiler::kernels::builtin_catalog(super::KERNEL_TARGET);
        let empty = std::collections::BTreeMap::new();
        let rows =
            poem_compiler::testing::targets(TARGETS).chain(poem_compiler::testing::rows(ROWS));
        let swept = poem_compiler::testing::sweep_over(
            rows,
            poem_ir::Platform::Cuda,
            |row, trace| -> (usize, Vec<String>) {
                #[cfg(feature = "rocm")]
                let trace = {
                    let mut trace = trace;
                    poem_compiler::regime::desugar_with_defaults(&mut trace, &[])
                        .expect("a catalog deployment desugars");
                    crate::split_arm::clone_shared_into_arms(trace)
                };
                let covered = poem_compiler::fuse::select::annotate_specs(trace, &catalog, &empty);
                let mut wrong = unfit(&catalog, &covered);
                wrong.extend(blind(&catalog, &covered));
                #[cfg(not(feature = "rocm"))]
                let held = {
                    wrong.extend(uncovered_norms(&covered));
                    let (held, over) = regions_over_their_inputs(covered);
                    wrong.extend(over);
                    held
                };
                #[cfg(feature = "rocm")]
                let held = 0;
                (
                    held,
                    (wrong.into_iter())
                        .map(|why| format!("{}: {why}", row.name))
                        .collect(),
                )
            },
        );
        let held: usize = swept.iter().map(|(held, _)| held).sum();
        let wrong: Vec<String> = swept.into_iter().flat_map(|(_, wrong)| wrong).collect();
        assert!(
            wrong.is_empty(),
            "{} wrong:\n{}",
            wrong.len(),
            wrong.join("\n")
        );
        assert!(
            cfg!(feature = "rocm") || held > 0,
            "a region reads a value the arena holds"
        );
    }

    /// The packs bound unconditionally (whose interior values the arena cuts)
    /// with no configure variant that takes their call's value dtypes: one
    /// declines the call at every fire, and the laminar walk below it would
    /// read the cut values.
    #[cfg(feature = "device")]
    fn unfit(
        catalog: &poem_compiler::fuse::select::CompiledCatalog,
        covered: &poem_ir::Trace,
    ) -> Vec<String> {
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
                !cand.may_decline && matches!(cand.guard, poem_ir::RealizeGuard::Unconditional)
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
                let takes = cfg.variants.is_empty()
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
                (!takes).then(|| format!("{} is bound with no variant for its dtypes", call.symbol))
            })
            .collect()
    }

    /// The packs that launch the same call alike with an operand at another
    /// float dtype, which misreads one of them.
    #[cfg(feature = "device")]
    fn blind(
        catalog: &poem_compiler::fuse::select::CompiledCatalog,
        covered: &poem_ir::Trace,
    ) -> Vec<String> {
        let dev = poem::star::pattern::DevSnapshot {
            target: super::KERNEL_TARGET.to_owned(),
            sm_major: 9,
            sm_minor: 0,
            sm_count: 132,
            max_smem: 232_448,
            max_smem_optin: 232_448,
            rows_vec: true,
            max_cluster: 1,
            ..Default::default()
        };
        let mut blind = Vec::new();
        for cand in covered.covers.iter().flat_map(|cover| &cover.candidates) {
            let (poem_ir::Binding::Pack(id), Some(call)) = (cand.binding, cand.call.as_ref())
            else {
                continue;
            };
            let (Some(poem_ir::KernelImpl::PoemConfigure(cfg)), Some(pat)) = (
                catalog.specs.get(id.0 as usize).map(|spec| &spec.impl_),
                catalog.patterns.iter().find(|p| p.symbol == call.symbol),
            ) else {
                continue;
            };
            let Some(alt) = pat.alts.get(usize::from(call.alt)) else {
                continue;
            };
            let slots = crate::plugins::SlotNames {
                ins: pat.ins.clone(),
                outs: pat.outs.clone(),
                attrs: pat.attrs.clone(),
            };
            let snap =
                crate::plugins::build_call_snapshot_from_trace(covered, call, Some(&slots), 16);
            blind.extend(
                blind_operands(cfg, &snap, &dev, alt)
                    .into_iter()
                    .map(|at| format!("{}#{} launches {at} alike", call.symbol, call.alt)),
            );
        }
        blind.sort();
        blind.dedup();
        blind
    }

    /// The operands of `snap` its configure launches alike at another float
    /// dtype. The template's holes stated at one float dtype bind one float
    /// dtype together, and the values it writes stated at it follow them
    /// (the matcher's renaming), while each weight binds its own: each such
    /// class is read at each other float dtype.
    #[cfg(feature = "device")]
    fn blind_operands(
        cfg: &poem_ir::PoemConfigureSpec,
        snap: &poem::star::pattern::CallSnapshot,
        dev: &poem::star::pattern::DevSnapshot,
        alt: &poem_ir::PatternAlt,
    ) -> Vec<String> {
        use poem::star::pattern::eval_configure_variants;
        use poem_ir::Dtype;
        let floats = [Dtype::Bf16, Dtype::F32, Dtype::F16];
        let Ok(Some(plan)) = eval_configure_variants(cfg, snap, dev) else {
            return Vec::new();
        };
        // each slot's stated dtype, whether it is a weight, and whether it is
        // a hole (read) or a value the match writes
        let stated = |slot: &str| {
            let &(_, v) = alt.names.iter().find(|(name, _)| name == slot)?;
            let decl = alt.trace.values.get(v.0 as usize)?;
            let poem_ir::Ty::Tensor { dtype, .. } = &decl.ty else {
                return None;
            };
            let weight = matches!(decl.def, poem_ir::Def::Weight(_));
            Some((*dtype, weight, !alt.exports.contains(&v)))
        };
        let mut named: Vec<&String> = snap.dtypes.keys().collect();
        named.sort();
        let mut classes: Vec<Vec<&String>> = (named.iter())
            .filter(|slot| stated(slot).is_some_and(|(_, weight, _)| weight))
            .map(|slot| vec![*slot])
            .collect();
        for class in floats {
            let slots: Vec<&String> = (named.iter().copied())
                .filter(|slot| {
                    stated(slot).is_some_and(|(dtype, weight, _)| dtype == class && !weight)
                })
                .collect();
            // (a class of written values alone binds its stated dtype)
            if slots
                .iter()
                .any(|slot| stated(slot).is_some_and(|(.., read)| read))
            {
                classes.push(slots);
            }
        }
        let mut blind = Vec::new();
        for slots in classes {
            let have = snap.dtypes[slots[0]];
            if !floats.contains(&have) {
                continue;
            }
            if slots.iter().any(|slot| snap.dtypes[*slot] != have) {
                blind.push(format!("{slots:?} bound at more than one dtype"));
                continue;
            }
            for other in floats.into_iter().filter(|other| *other != have) {
                let mut flipped = snap.clone();
                for slot in &slots {
                    flipped.dtypes.insert((*slot).clone(), other);
                }
                if eval_configure_variants(cfg, &flipped, dev)
                    .is_ok_and(|p| p == Some(plan.clone()))
                {
                    blind.push(format!("{slots:?} {have:?} read as {other:?}"));
                }
            }
        }
        blind
    }

    /// The RMSNorm sites no pack covers, left to their primitive ops.
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    fn uncovered_norms(covered: &poem_ir::Trace) -> Vec<String> {
        let mut uncovered = Vec::new();
        let mut i = 0usize;
        while i < covered.nodes.len() {
            let Some(len) = poem_ir::decode_rmsnorm_ops_prefix(&covered.nodes[i..])
                .map(|(len, _)| len)
                .or_else(|| {
                    poem_ir::decode_rmsnorm_gated_prefix(&covered.nodes[i..]).map(|(len, _)| len)
                })
            else {
                i += 1;
                continue;
            };
            let (start, end) = (i as u32, (i + len) as u32);
            let packed = covered.covers.iter().any(|c| {
                c.span.start <= start
                    && c.span.end >= end
                    && (c.candidates.iter())
                        .any(|cand| matches!(cand.binding, poem_ir::Binding::Pack(_)))
            });
            if !packed {
                uncovered.push(format!("the rmsnorm at {start}..{end} has no pack"));
            }
            i += len;
        }
        uncovered
    }

    /// The generated regions that land an output over one of their inputs once
    /// planned, and the count of region reads the arena holds. A deployment
    /// these budgets plan no arena for is asked nothing.
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    fn regions_over_their_inputs(covered: poem_ir::Trace) -> (usize, Vec<String>) {
        let (mut held, mut wrong) = (0usize, Vec::new());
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
            return (held, wrong);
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
        let Ok(compiled) = poem_compiler::compile_axes(
            &folded,
            &budgets,
            &poem_compiler::DeviceProfile::default(),
        ) else {
            return (held, wrong);
        };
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
                        wrong.push(format!("a region lands {out:?} over {input:?}"));
                    }
                }
            }
        }
        (held, wrong)
    }
}
