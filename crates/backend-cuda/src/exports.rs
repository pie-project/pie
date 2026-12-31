use poem_compiler::CompiledModel;
use poem_ir::{Operands, Trace, ValueId};

use crate::error::{Fault, Result};
use poem_exec::feeds::classes_running;

use poem_exec::feeds::ClassOutput;

/// The outputs a load's classes write.
#[derive(Debug, Clone)]
pub(crate) struct Exports {
    pub(crate) outputs: Vec<ClassOutput>,
}

impl Exports {
    pub(crate) fn of(
        trace: &Trace,
        compiled: &CompiledModel,
        context: u32,
        page_size: u32,
    ) -> Result<Exports> {
        let outputs = poem_exec::feeds::class_outputs(trace, compiled, context, page_size)
            .map_err(Fault::Recipe)?;
        let has_pp_send = trace.nodes.iter().any(|n| {
            matches!(
                n.op,
                poem_ir::Operation::Collective(poem_ir::Collective::Send { .. })
            )
        });
        if outputs.is_empty() && !has_pp_send {
            return Err(Fault::Unbound {
                what: "no output, so a fire would compute nothing a reader can take".to_string(),
            });
        }
        Ok(Exports { outputs })
    }

    /// The outputs class `class` writes.
    pub(crate) fn of_class(&self, class: usize) -> impl Iterator<Item = &ClassOutput> {
        self.outputs
            .iter()
            .filter(move |out| out.classes.contains(class))
    }

    /// What a lane of `class` is read back through on the host: the last
    /// float row or voxel output it writes.
    #[must_use]
    pub(crate) fn readback(&self, class: usize) -> Option<&ClassOutput> {
        self.of_class(class)
            .filter(|out| {
                out.decl.axis != poem_ir::InputAxis::Lane
                    && matches!(out.decl.dtype, poem_ir::Dtype::Bf16 | poem_ir::Dtype::F32)
            })
            .last()
    }

    /// Whether a lane of `class` is read at its own rows
    /// ([`poem_ir::rows_lie_in_place`]).
    #[must_use]
    pub(crate) fn rows_in_place(&self, class: usize) -> bool {
        poem_exec::feeds::rows_in_place(&self.outputs, class)
    }

    /// Whether some output of the load is read out at the readout rows.
    #[must_use]
    pub(crate) fn reads_readout_rows(&self) -> bool {
        self.outputs.iter().any(|out| out.decl.readout)
    }
}

/// The attention `op` is, where it reads the fire's masks (a fused sink's
/// attention included).
fn mask_reader(op: &poem_ir::Operation) -> Option<&poem_ir::Attn> {
    let poem_ir::Operation::Attn(attn) = op else {
        return None;
    };
    matches!(attn, poem_ir::Attn::Paged { mask: Some(_), .. }).then_some(attn)
}

/// Whether this backend's kernel for `attn` (which reads the masks) applies
/// each lane's: a selection's and a relative bias's arms read none.
fn applies_mask(attn: &poem_ir::Attn) -> bool {
    matches!(
        attn,
        poem_ir::Attn::Paged {
            selection: None,
            bias: None,
            ..
        }
    )
}

/// The classes whose fires stage every lane's mask entry, a mask or the
/// word stating none: an attention of theirs applies the fire's masks.
#[must_use]
pub(crate) fn mask_reading_classes(trace: &Trace, compiled: &CompiledModel) -> poem_ir::ClassSet {
    classes_running(trace, compiled, |op| {
        mask_reader(op).is_some_and(applies_mask)
    })
}

/// The classes a lane may state a mask on: some attention of theirs applies
/// the fire's masks and none that reads them passes a lane's by (a
/// selection's arm, a biased one, or a kernel here that reads no mask).
#[must_use]
pub(crate) fn masked_classes(trace: &Trace, compiled: &CompiledModel) -> poem_ir::ClassSet {
    let reading = mask_reading_classes(trace, compiled);
    let passing = classes_running(trace, compiled, |op| {
        mask_reader(op).is_some_and(|attn| !applies_mask(attn))
    });
    poem_ir::ClassSet::of(reading.iter().filter(|&class| !passing.contains(class)))
}

/// The classes a lane's stated mask reaches over its group's rows: a
/// ragged attention the model states one on (`RaggedMask::Stated`) reads a
/// lane's mask as its group's (the custom arm). There a mask is the lane's
/// to state or not (stating none, a row attends every row of its group); an
/// attention the model states none on reads none, and costs no mask's room.
///
/// Only a kv-less lane states a group mask, so a class that writes or reads
/// a cache (a language model's prefill beside its vision tower's ragged
/// attention) takes none: arming records a masked twin of each body over
/// these classes, and the rest arm once.
/// The ragged attentions' packings (`Feeds::ragged`, in their order) that
/// an attention the model states a mask on reads: the ones a fire stages a
/// lane's group mask for, a stretch of the inputs slab each. A packing only
/// attentions stating none read takes no stretch.
#[must_use]
pub(crate) fn stated_feeds(
    trace: &Trace,
    ragged: &[(poem_ir::Selection, poem_ir::Selection)],
) -> Vec<(poem_ir::Selection, poem_ir::Selection)> {
    use poem_ir::{Def, GeomKind, RuntimeInput};
    let packing = |id: ValueId| match trace.values.get(id.0 as usize).map(|decl| &decl.def) {
        Some(Def::Input(RuntimeInput::Geometry {
            kind: GeomKind::GroupIndptr { select },
            ..
        })) => Some(*select),
        _ => None,
    };
    let stated: Vec<(poem_ir::Selection, poem_ir::Selection)> = trace
        .nodes
        .iter()
        .filter_map(|node| match &node.op {
            poem_ir::Operation::Attn(poem_ir::Attn::Ragged {
                q_indptr,
                kv_indptr,
                mask: poem_ir::RaggedMask::Stated,
                ..
            }) => packing(*q_indptr).zip(packing(*kv_indptr)),
            _ => None,
        })
        .collect();
    ragged
        .iter()
        .copied()
        .filter(|feed| stated.contains(feed))
        .collect()
}

#[must_use]
pub(crate) fn group_masked_classes(trace: &Trace, compiled: &CompiledModel) -> poem_ir::ClassSet {
    let ragged = classes_running(trace, compiled, |op| {
        matches!(
            op,
            poem_ir::Operation::Attn(poem_ir::Attn::Ragged {
                mask: poem_ir::RaggedMask::Stated,
                ..
            })
        )
    });
    let cached = classes_running(trace, compiled, |op| {
        matches!(
            op,
            poem_ir::Operation::Attn(
                poem_ir::Attn::Paged { .. }
                    | poem_ir::Attn::KvAppend { .. }
                    | poem_ir::Attn::MlaKvAppend { .. }
                    | poem_ir::Attn::MlaPaged { .. }
            )
        )
    });
    poem_ir::ClassSet::of(ragged.iter().filter(|&class| !cached.contains(class)))
}

/// The classes whose lanes a pass joins with lanes of other classes in one
/// attention group: each class a group's attention (`RaggedMask::GroupBlockDiagonal`
/// over a selection's group bounds) holds, where that selection holds more
/// than one class (a diffusion transformer's caption and latents lanes,
/// attending as one sequence). A fire of two or more of them splits its
/// rows between their windows however its groups do, and a recorded body
/// holds each class window's grid at the split it recorded: no armed body
/// replays such a fire, which runs stated eager
/// (`serve::prepare::is_stated_eager_group`).
#[must_use]
pub(crate) fn grouped_classes(trace: &Trace, compiled: &CompiledModel) -> poem_ir::ClassSet {
    let table = &compiled.classes;
    let mut grouped = poem_ir::ClassSet::default();
    for node in &trace.nodes {
        let poem_ir::Operation::Attn(poem_ir::Attn::Ragged {
            q_indptr,
            mask: poem_ir::RaggedMask::GroupBlockDiagonal,
            ..
        }) = &node.op
        else {
            continue;
        };
        let Some(poem_ir::Def::Input(poem_ir::RuntimeInput::Geometry {
            kind:
                poem_ir::GeomKind::GroupIndptr { select }
                | poem_ir::GeomKind::GroupIndptrAt { select, .. },
        })) = trace.values.get(q_indptr.0 as usize).map(|decl| &decl.def)
        else {
            continue;
        };
        let held: Vec<usize> = (0..table.classes.len())
            .filter(|&class| {
                table.classes[class]
                    .words
                    .iter()
                    .any(|&word| select.holds(word))
            })
            .collect();
        if held.len() > 1 {
            for class in held {
                grouped.insert(class);
            }
        }
    }
    grouped
}

#[must_use]
pub(crate) fn wide_classes(trace: &Trace, compiled: &CompiledModel) -> poem_ir::ClassSet {
    classes_running(trace, compiled, |op| {
        matches!(
            op,
            poem_ir::Operation::Attn(poem_ir::Attn::Paged { causal: false, .. })
        )
    })
}

/// Mask bits are staged once per lane with causality baked in, unclipped in a wide
/// class: a causal masked prefill there would see future keys.
pub(crate) fn one_direction_per_mask(trace: &Trace, compiled: &CompiledModel) -> Result<()> {
    let causal_masked = classes_running(trace, compiled, |op| {
        matches!(
            op,
            poem_ir::Operation::Attn(poem_ir::Attn::Paged {
                mask: Some(_),
                causal: true,
                ..
            })
        )
    });
    match wide_classes(trace, compiled)
        .iter()
        .find(|&class| causal_masked.contains(class))
    {
        Some(class) => Err(Fault::Recipe(format!(
            "class {class} attends both ways under one mask"
        ))),
        None => Ok(()),
    }
}

#[must_use]
pub(crate) fn corrected_classes(trace: &Trace, compiled: &CompiledModel) -> poem_ir::ClassSet {
    use poem_ir::{BankKind, Def, Operands, RuntimeInput};
    classes_running(trace, compiled, |op| {
        let mut ins = Vec::new();
        op.inputs(&mut ins);
        ins.iter()
            .any(|v| match trace.values.get(v.0 as usize).map(|d| &d.def) {
                Some(Def::Input(RuntimeInput::AdapterRoutes)) => true,
                Some(Def::Bank(b)) => trace
                    .banks
                    .get(*b as usize)
                    .is_some_and(|bank| bank.kind == BankKind::Adapter),
                _ => false,
            })
    })
}

#[must_use]
pub(crate) fn media_classes(trace: &Trace, compiled: &CompiledModel) -> poem_ir::ClassSet {
    classes_running(trace, compiled, |op| {
        matches!(
            op,
            poem_ir::Operation::Gather(poem_ir::Gather::ScatterLiveRows { .. })
        )
    })
}

/// Each class's requests, the plainest first.
#[must_use]
pub(crate) fn landing_requests(
    facts: &poem_ir::Facts,
    classes: &poem_ir::ClassTable,
) -> Vec<Vec<poem_ir::Request>> {
    let mut landing = vec![Vec::new(); classes.classes.len()];
    for request in facts.requests() {
        let word = facts.word(&request) & classes.mask;
        if let Some(class) = classes.class_of(word) {
            landing[class].push(request);
        }
    }
    landing
}

/// The classes the lattice keys and arms: those a plain request lands in,
/// and, on a model with a drafter (an output only drafting classes write,
/// MTP's `mtp.drafts`), those writing it that a request plain but for
/// reading its pass's drafts lands in (the drafter's verify), and each of
/// `media` ([`media_classes`]) whatever switch its pictures stand behind. A
/// class only an adapted request lands in is not keyed: its fires are stated
/// eager ([`adapted_of`]).
#[must_use]
pub(crate) fn plain_of(
    landing: &[Vec<poem_ir::Request>],
    outputs: &[poem_exec::feeds::ClassOutput],
    media: &poem_ir::ClassSet,
) -> poem_ir::ClassSet {
    let plain = |class: usize| landing[class].iter().any(poem_ir::Request::plain);
    // An output's name no plain class writes: the drafter's (a name written
    // by several value sets is one output a set).
    let plain_names: std::collections::HashSet<&str> = outputs
        .iter()
        .filter(|out| (0..landing.len()).any(|c| plain(c) && out.classes.contains(c)))
        .map(|out| out.decl.name.as_str())
        .collect();
    let drafter = |class: usize| {
        outputs
            .iter()
            .any(|out| out.classes.contains(class) && !plain_names.contains(out.decl.name.as_str()))
    };
    engine::load::armed::lattice_classes(landing, drafter, |class| media.contains(class))
}

/// The classes only adapted requests land in: their lanes run the
/// correction, no body is recorded for them, and their fires are stated
/// eager.
#[must_use]
pub(crate) fn adapted_of(landing: &[Vec<poem_ir::Request>]) -> poem_ir::ClassSet {
    poem_ir::ClassSet::of((0..landing.len()).filter(|&class| {
        !landing[class].is_empty() && landing[class].iter().all(poem_ir::Request::has_adapter)
    }))
}

#[must_use]
pub(crate) fn decoding_of(landing: &[Vec<poem_ir::Request>]) -> poem_ir::ClassSet {
    poem_ir::ClassSet::of(
        landing
            .iter()
            .enumerate()
            .filter(|(_, requests)| {
                !requests.is_empty() && requests.iter().all(|request| request.query_len() == 1)
            })
            .map(|(class, _)| class),
    )
}

#[must_use]
pub(crate) fn regions_shifting(
    trace: &Trace,
    compiled: &CompiledModel,
    told: &[String],
) -> Vec<bool> {
    // Nodes unconditionally covered by a `SynthRegion` (row_skeleton /
    // universal_row_skeleton) or an unconditional `Spec` cover (hand-written
    // staged elementwise/norm/glu kernels) always read `ctx.stage()` at
    // dispatch time, even when their underlying primitive nodes include
    // `elemwise.cast`/`fill`/`unary`/`reduce` whose standalone kernels do not.
    let mut covered_shifting = vec![false; trace.nodes.len()];
    for cover in &trace.covers {
        let shifts = cover.candidates.iter().any(|cand| {
            matches!(cand.binding, poem_ir::Binding::SynthRegion(_))
                || (matches!(cand.binding, poem_ir::Binding::Pack(_))
                    && !cand.may_decline
                    && cand.mode != poem_ir::ExecCapability::EagerOnly)
        });
        if shifts {
            for ni in cover.span.clone() {
                if let Some(slot) = covered_shifting.get_mut(ni as usize) {
                    *slot = true;
                }
            }
        }
    }
    // A graph's pointers are fixed, and a clip's rows lie by the shapes of the
    // clips before it, which no key of a recording holds: token rows that
    // read voxels are recorded only where no class's lie before them.
    let voxels = |node: u32| {
        let mut read = Vec::new();
        if let Some(node) = trace.nodes.get(node as usize) {
            node.op.inputs(&mut read);
        }
        read.iter().any(|id| {
            matches!(
                trace.values.get(id.0 as usize).map(|decl| &decl.ty),
                Some(poem_ir::Ty::Tensor { shape, .. })
                    if shape.first().and_then(|dim| dim.axis()) == Some(poem_ir::RowAxis::Voxels)
            )
        })
    };
    // A product of f32 rows by a dense weight, which no table entry can name
    // by its op: its own kernels, `hc_project`'s and `lane_gemm`, find theirs.
    let anchored = |at: u32| {
        trace.covers.iter().any(|cover| {
            cover.span.contains(&at)
                && cover.candidates.iter().any(|cand| {
                    matches!(
                        cand.binding,
                        poem_ir::Binding::SynthAnchored(_) | poem_ir::Binding::SynthEpilogue(_)
                    )
                })
        })
    };
    let f32_product = |at: u32, node: &poem_ir::Node| {
        let dtype = |id: ValueId| match trace.values.get(id.0 as usize).map(|decl| &decl.ty) {
            Some(poem_ir::Ty::Tensor { dtype, .. }) => Some(*dtype),
            _ => None,
        };
        let dense = |id| matches!(dtype(id), Some(poem_ir::Dtype::F32 | poem_ir::Dtype::Bf16));
        matches!(
            &node.op,
            poem_ir::Operation::Linear(poem_ir::Linear::Matmul { act, w, quant: None, .. })
                if dtype(*act) == Some(poem_ir::Dtype::F32) && dense(*w)
        ) && !anchored(at)
    };
    compiled
        .template()
        .iter()
        .map(|region| {
            region.nodes.clone().all(|node| !voxels(node))
                && region.nodes.clone().all(|node| {
                    covered_shifting
                        .get(node as usize)
                        .copied()
                        .unwrap_or(false)
                        || trace.nodes.get(node as usize).is_some_and(|held| {
                            let name = poem_ir::Operands::name(&held.op);
                            crate::shifted(&held.op)
                                || f32_product(node, held)
                                || crate::PLANNED.contains(&name)
                                || told.iter().any(|op| op == name)
                        })
                })
        })
        .collect()
}

/// Regions holding DeepSeek's attention over quantized rows: at prefill width they
/// stage bf16 planes sized by the fire's page tables, so a graph replaying them
/// against a later fire's tables would read past what it staged.
#[must_use]
pub(crate) fn regions_staging(trace: &Trace, compiled: &CompiledModel) -> Vec<bool> {
    let quantized = |attn: &poem_ir::Attn| match attn {
        poem_ir::Attn::Paged {
            cache,
            mask: None,
            selection: None,
            bias: None,
            lse: Some(_),
            ..
        } => matches!(
            trace.values.get(cache.0 as usize).map(|decl| &decl.def),
            Some(poem_ir::Def::Cache(row)) if matches!(
                trace.caches.get(*row as usize),
                Some(poem_ir::CacheRow::Kv { dtype: poem_ir::Dtype::U8, .. })
            )
        ),
        _ => false,
    };
    compiled
        .template()
        .iter()
        .map(|region| {
            region.nodes.clone().any(|node| {
                trace
                    .nodes
                    .get(node as usize)
                    .is_some_and(|node| match &node.op {
                        poem_ir::Operation::Attn(window) => quantized(window),
                        _ => false,
                    })
            })
        })
        .collect()
}

/// Classifies a collective region's execution capability:
/// - Device-transport collectives (`CudaIpc`, `HipIpc`, `Nccl`, `Rccl`) are
///   [`poem_ir::ExecCapability::CaptureSafe`] and capture directly inside CUDA/HIP graphs.
/// - Host-staged collectives routed over [`comm::HostBridge`] are
///   [`poem_ir::ExecCapability::EagerOnly`] and run as `Admit::Island` stretches.
#[must_use]
pub(crate) fn collective_exec_capability(host_staged: bool) -> poem_ir::ExecCapability {
    if host_staged {
        poem_ir::ExecCapability::EagerOnly
    } else {
        poem_ir::ExecCapability::CaptureSafe
    }
}

/// Regions containing host-bridged `comm` collectives (`Send`/`Recv` or
/// `AllReduce`/`AllGather`/`ReduceScatter` routed over [`comm::HostBridge`]).
/// Classified as [`poem_ir::ExecCapability::EagerOnly`] and admitted as
/// [`crate::window::Admit::Island`] so surrounding compute layers capture and
/// replay as graphs while host-side network/SHM I/O executes in place between
/// captured graph stretches.
#[must_use]
pub(crate) fn regions_host_comm(
    trace: &Trace,
    compiled: &CompiledModel,
    host_comm: Option<&comm::HostBridge>,
) -> Vec<bool> {
    let Some(hc) = host_comm else {
        return Vec::new();
    };
    let flags: Vec<bool> = compiled
        .template()
        .iter()
        .map(|region| {
            let host_staged = region.nodes.clone().any(|node| {
                trace
                    .nodes
                    .get(node as usize)
                    .is_some_and(|node| match &node.op {
                        poem_ir::Operation::Collective(
                            poem_ir::Collective::Send { comm, .. }
                            | poem_ir::Collective::Recv { comm, .. }
                            | poem_ir::Collective::AllReduce { comm, .. }
                            | poem_ir::Collective::AllGather { comm, .. }
                            | poem_ir::Collective::ReduceScatter { comm, .. },
                        ) => hc.has_channel(*comm),
                        _ => false,
                    })
            });
            collective_exec_capability(host_staged) == poem_ir::ExecCapability::EagerOnly
        })
        .collect();
    if flags.contains(&true) {
        flags
    } else {
        Vec::new()
    }
}

/// Whether `trace` holds an attention over the rows a lane reads out (a draft
/// head's) that no body is laid for yet: one over latents, or of heads a width
/// no unit is stamped at. A load of one launches its steps one by one, which
/// every kernel of it is right in.
#[must_use]
pub(crate) fn head_unrecorded(trace: &Trace) -> bool {
    use poem_ir::{Attn, Dim, Operation, Ty};
    let rowed = poem_ir::readout_rowed(trace);
    let read_out = |v: ValueId| {
        let at = v.0 as usize;
        rowed[at]
            || matches!(&trace.values[at].ty, Ty::Tensor { shape, .. }
                if shape.first() == Some(&Dim::Readouts))
    };
    trace.nodes.iter().any(|node| match &node.op {
        Operation::Attn(Attn::MlaPaged { q, .. }) => read_out(*q),
        Operation::Attn(Attn::Paged { q, head_dim, .. }) => {
            read_out(*q) && !crate::kernels_cuda::attn::plan::head_dim_instantiated(*head_dim)
        }
        _ => false,
    })
}

/// The regions that read a clip's voxels or its extent and run on another
/// axis (a picture's patches laid on token rows). Their kernels take how many
/// clips there are, and where each one's rows start, as numbers of the fire
/// they launch for, which a graph would keep.
#[must_use]
pub(crate) fn regions_reading_voxels(trace: &Trace, compiled: &CompiledModel) -> Vec<bool> {
    use poem_ir::RowAxis::Voxels;
    (compiled.template().iter().enumerate())
        .map(|(at, region)| {
            compiled.axis_of(at) != Voxels
                && poem_exec::fire::fallback::reads_axis(trace, region.nodes.clone(), Voxels)
        })
        .collect()
}

#[must_use]
pub(crate) fn regions_lane_shifting(trace: &Trace, compiled: &CompiledModel) -> Vec<bool> {
    compiled
        .template()
        .iter()
        .map(|region| {
            region
                .nodes
                .clone()
                .all(|node| lane_shifting_node(trace, node))
        })
        .collect()
}

fn lane_shifting_node(trace: &Trace, node: u32) -> bool {
    let Some(node) = trace.nodes.get(node as usize) else {
        return false;
    };
    let name = Operands::name(&node.op);
    if crate::lane_shifted(&node.op) || crate::PLANNED.contains(&name) {
        return true;
    }
    let mut operands: Vec<ValueId> = Vec::new();
    node.op.inputs(&mut operands);
    node.op.outputs(&mut operands);
    operands.iter().all(|id| {
        let Some(decl) = trace.values.get(id.0 as usize) else {
            return false;
        };
        if matches!(&decl.def, poem_ir::Def::Cache(_)) {
            return false;
        }
        let poem_ir::Ty::Tensor { shape, .. } = &decl.ty else {
            return true;
        };
        !matches!(
            shape.first(),
            Some(
                poem_ir::Dim::Lanes
                    | poem_ir::Dim::LanesPlus(_)
                    | poem_ir::Dim::Images
                    | poem_ir::Dim::ImagesPlus(_)
            )
        )
    })
}

pub(crate) use poem_exec::feeds::Feeds;

/// For each value, whether it is a schedule read only in regions every class
/// of which is `decoding` (one query row a lane): a grouped decode read
/// through the prefill kernel, whose fires carry at most a row a lane.
#[must_use]
pub(crate) fn read_only_by_decoders(
    trace: &Trace,
    compiled: &CompiledModel,
    decoding: &poem_ir::ClassSet,
) -> Vec<bool> {
    // None: unread; Some(true): every reading region decodes.
    let mut read: Vec<Option<bool>> = vec![None; trace.values.len()];
    let mut inputs: Vec<ValueId> = Vec::new();
    for region in compiled.template() {
        let decodes = !region.mask.is_empty() && region.mask.iter().all(|c| decoding.contains(c));
        for node in region.nodes.clone() {
            let Some(node) = trace.nodes.get(node as usize) else {
                continue;
            };
            inputs.clear();
            node.op.inputs(&mut inputs);
            for id in &inputs {
                let at = id.0 as usize;
                if !trace
                    .values
                    .get(at)
                    .is_some_and(|decl| matches!(decl.ty, poem_ir::Ty::Struct(_)))
                {
                    continue;
                }
                let seen = read[at].get_or_insert(true);
                *seen &= decodes;
            }
        }
    }
    read.into_iter().map(|seen| seen == Some(true)).collect()
}

#[must_use]
pub(crate) fn schedule_streams(trace: &Trace, compiled: &CompiledModel) -> Vec<Option<u32>> {
    let mut streams: Vec<Option<Vec<u32>>> = vec![None; trace.values.len()];
    let mut inputs: Vec<ValueId> = Vec::new();
    for region in compiled.template() {
        for node in region.nodes.clone() {
            let Some(node) = trace.nodes.get(node as usize) else {
                continue;
            };
            inputs.clear();
            node.op.inputs(&mut inputs);
            for id in &inputs {
                let at = id.0 as usize;
                if !trace
                    .values
                    .get(at)
                    .is_some_and(|decl| matches!(decl.ty, poem_ir::Ty::Struct(_)))
                {
                    continue;
                }
                let readers = streams[at].get_or_insert_with(Vec::new);
                if !readers.contains(&region.stream) {
                    readers.push(region.stream);
                }
            }
        }
    }
    streams
        .into_iter()
        .map(|readers| match readers.as_deref() {
            Some([stream]) => Some(*stream),
            _ => None,
        })
        .collect()
}

#[must_use]
pub(crate) fn regions_launching_schedules(
    trace: &Trace,
    compiled: &CompiledModel,
) -> Vec<Option<u32>> {
    let mut out: Vec<Option<u32>> = vec![None; trace.values.len()];
    let mut claimed: Vec<bool> = vec![false; trace.values.len()];
    let mut inputs: Vec<ValueId> = Vec::new();
    for (at, region) in compiled.template().iter().enumerate() {
        let here = u32::try_from(at).unwrap_or(u32::MAX);
        for node in region.nodes.clone() {
            let Some(node) = trace.nodes.get(node as usize) else {
                continue;
            };
            inputs.clear();
            node.op.inputs(&mut inputs);
            for id in &inputs {
                let at = id.0 as usize;
                if !trace
                    .values
                    .get(at)
                    .is_some_and(|decl| matches!(decl.ty, poem_ir::Ty::Struct(_)))
                {
                    continue;
                }
                let Some(slot) = out.get_mut(at) else {
                    continue;
                };
                if !claimed[at] {
                    claimed[at] = true;
                    *slot = Some(here);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure adapted classes (`adapter_only`) are keyed in `plain_of` for CUDA
    /// graph capture, while compound adapted classes (e.g., adapted + media or
    /// adapted + scores) stay out of `plain_of` and remain stated eager.
    #[test]
    fn a_class_only_adapted_requests_land_in_is_eager_and_not_keyed() {
        let landing = vec![
            vec![poem_ir::Request::new(1, false)],
            vec![poem_ir::Request::new(1, false).adapted(true)],
            vec![poem_ir::Request::new(4, false)],
            vec![poem_ir::Request::new(4, false).adapted(true)],
            vec![
                poem_ir::Request::new(4, false)
                    .adapted(true)
                    .with_media(true),
            ],
            Vec::new(),
        ];
        let keyed = plain_of(&landing, &[], &poem_ir::ClassSet::of([4usize]));
        assert!(keyed.contains(0) && keyed.contains(2));
        assert!(keyed.contains(1) && keyed.contains(3));
        assert!(!keyed.contains(4));
        assert_eq!(
            adapted_of(&landing).iter().collect::<Vec<_>>(),
            vec![1, 3, 4]
        );
    }

    /// Text on one stream, a picture's rows on another, which only keep keys.
    const PICTURE_STREAM: &str = r#"
PICTURE = fact.switch("stream", "picture")

def forward(s, inputs):
    switch("stream", ["text", "picture"])
    seen, text = inputs.on(PICTURE), inputs.on(~PICTURE)
    pixels = ops.gather.pixels(seen.pixels(48), [0.5] * 3, [0.5] * 3, "chw", 1)
    pictured = PICTURE & fact.media
    rows = s.embed(seen.tokens()).on(pictured).place(s.patch(pixels).on(pictured)).everywhere()
    s.kv.append(rows.on(PICTURE), rows.on(PICTURE))
    x = s.embed(text.tokens())
    k, v = s.kv.append(x, x)
    output("logits", ops.linear.lm_head(ops.attention(x, k, v, 16, 0.25).read(), s.head))

def model():
    s = struct(
        embed = embed(64, 16),
        patch = linear(48, 16),
        kv = state([tokens, 2, 1, 16]),
        head = linear(16, 64),
    )
    image = media.image(patch = 4, block = 1, mrope = False, mean = [0.5] * 3, std = [0.5] * 3)
    return program(s, forward, parts = {"vision": "patch"}, media = {"vision": image})
"#;

    /// Its first picture was refused: no target held its class, so no walk
    /// compiled what it runs.
    #[test]
    fn a_class_that_takes_pictures_behind_a_switch_is_keyed() {
        let source = poem::star::Source::files([("pictures.poem", PICTURE_STREAM)]).unwrap();
        let trace = poem::star::Program::open(&source, "pictures.poem")
            .and_then(|p| {
                p.trace(
                    "pictures",
                    poem::Platform::Cuda,
                    &poem::star::Knobs::default(),
                )
            })
            .unwrap_or_else(|e| panic!("{e:#}"));
        let budgets = poem_compiler::Budgets {
            tokens: poem_compiler::Budget::new(4, 256),
            patches: Some(poem_compiler::PatchLadder::new(256, 4)),
            voxels: None,
        };
        let profile = poem_compiler::DeviceProfile::default();
        let compiled = poem_compiler::compile_axes(&trace, &budgets, &profile).unwrap();
        let landing = landing_requests(&trace.facts, &compiled.classes);
        let media = media_classes(&trace, &compiled);
        assert!(!media.is_empty(), "a picture has a class");
        let keyed = plain_of(&landing, &[], &media);
        for class in media.iter() {
            assert!(!landing[class].iter().any(poem_ir::Request::plain));
            assert!(keyed.contains(class), "class {class} takes a picture");
        }
    }

    #[test]
    fn a_class_attending_both_ways_under_one_mask_is_refused() {
        let mut trace = poem_compiler::catalog::deployment(
            "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
        )
        .expect("the catalog ships the drafter row")
        .trace(poem::Platform::Cuda);
        let compile = |trace: &Trace| {
            poem_compiler::compile_axes(
                trace,
                &poem_compiler::Budgets {
                    tokens: poem_compiler::Budget::new(4, 256),
                    patches: None,
                    voxels: None,
                },
                &poem_compiler::DeviceProfile::default(),
            )
            .expect("the plan bakes")
        };
        one_direction_per_mask(&trace, &compile(&trace)).expect("the row loads");
        let causal = trace
            .nodes
            .iter_mut()
            .find_map(|node| match &mut node.op {
                poem_ir::Operation::Attn(poem_ir::Attn::Paged {
                    mask: Some(_),
                    causal,
                    ..
                }) if *causal => Some(causal),
                _ => None,
            })
            .expect("the trunk runs a causal masked prefill");
        *causal = false;
        let refusal = one_direction_per_mask(&trace, &compile(&trace))
            .expect_err("one class now attends both ways under one mask");
        assert!(
            refusal
                .to_string()
                .ends_with("attends both ways under one mask"),
            "{refusal}"
        );
    }

    #[test]
    fn every_switch_a_request_carries_lands_in_its_class() {
        let mut facts = poem_ir::Facts::default();
        facts.declare("mode", &["plain", "wide"]).unwrap();
        for builtin in [
            poem_ir::Builtin::Drafts,
            poem_ir::Builtin::Scores,
            poem_ir::Builtin::Encode,
        ] {
            let _ = facts.builtin(builtin);
        }
        let _ = facts.switch("mode", "wide");
        let bits = facts.table.len();
        let classes = poem_ir::ClassTable {
            classes: (0..bits)
                .map(|bit| poem_ir::Class {
                    words: vec![1 << bit],
                    live: Vec::new(),
                })
                .collect(),
            node_mask: Vec::new(),
            merges: Vec::new(),
            merge_arm: Vec::new(),
            mask: (1 << bits) - 1,
            dead: Vec::new(),
        };
        let landing = landing_requests(&facts, &classes);
        for (class, requests) in landing.iter().enumerate() {
            assert!(
                requests
                    .iter()
                    .any(|request| facts.word(request) == 1 << class),
                "no request lands in class {class}"
            );
        }
    }
}
