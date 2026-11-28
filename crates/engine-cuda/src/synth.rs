//! The generated row kernels a load fires: one for each `fused.region`
//! region (kernels-ir's, as the compiler folded it) and width its trace
//! holds (`compiler.synth_regions`), each held to the row skeleton's contract
//! ([`kernels_cuda::synth::supports`]), printed by kernels-cuda and loaded
//! with the model, so that no fire compiles one or loads its module.
//!
//! And the contraction skeletons' epilogues a load fires: one for each
//! `fused.anchored` anchored region (`compiler.synth_anchors`), formed only
//! where kernels-cuda serves it ([`kernels_cuda::linear::skeleton::serves`])
//! and its every kernel loaded with the model.
//!
//! The fold forms only regions the skeleton takes; one it does not is the
//! compiler's bug, and the load fails naming it (`Fault::Region`) rather
//! than running something else in its place.

use std::collections::BTreeMap;

use kernels_ir::{Anchored, Region};
use poem_ir::{Def, Dtype, Ty, ValueDecl};
use poem_ir::{Fused, Operation, RegionRead, Trace, ValueId};

use crate::error::{Fault, Result};

#[cfg(not(feature = "rocm"))]
use kernels_cuda::linear::skeleton::Epilogue;
use kernels_cuda::synth::{In, Out, Synthesized};

type Variants = Vec<(Vec<In>, Synthesized)>;

/// Each generated kernel of a load, by body hash and width, and by how
/// its parameters are stored.
#[derive(Debug, Default)]
pub struct Regions {
    kernels: BTreeMap<(u64, u32), Variants>,
    /// Each anchored region's epilogue, by the region's key.
    #[cfg(not(feature = "rocm"))]
    anchors: BTreeMap<u64, &'static Epilogue>,
}

/// A load's regions where its trace holds none.
pub(crate) static NONE: Regions = Regions {
    kernels: BTreeMap::new(),
    #[cfg(not(feature = "rocm"))]
    anchors: BTreeMap::new(),
};

/// `trace` with each matmul and the pointwise ops over its product folded
/// into one `fused.anchored` op where the contraction skeletons serve it
/// (`compiler.synth_anchors`), and the anchored regions by key.
#[cfg(not(feature = "rocm"))]
#[must_use]
pub fn fold_anchors(trace: Trace) -> (Trace, BTreeMap<u64, Anchored>) {
    fold_anchors_with(trace, true)
}

/// [`fold_anchors`], keeping plain dense rounded epilogues for [`chain::fold`]
/// where `skinny` is `false` (no skinny contraction skeleton is active, and
/// `compiler.synth_regions` will fuse a trailing residual add with its norm).
#[cfg(not(feature = "rocm"))]
#[must_use]
pub fn fold_anchors_with(trace: Trace, skinny: bool) -> (Trace, BTreeMap<u64, Anchored>) {
    poem_compiler::fuse::anchor::fold(trace, &|anchored, ins, outs| {
        let worth = skinny
            || !anchored.paged.is_empty()
            || !anchored.windows.is_empty()
            || anchored.contraction.layout != kernels_ir::Layout::Dense
            || anchored.contraction.acc.is_none();
        worth && kernels_cuda::linear::skeleton::serves(anchored, ins, outs).is_ok()
    })
}

/// Non-destructive `Cover` companion to [`fold_anchors_with`]: attaches
/// `Binding::SynthAnchored` / `Binding::SynthEpilogue` covers while leaving
/// every primitive matmul and epilogue op intact in `trace.nodes`.
#[cfg(not(feature = "rocm"))]
#[must_use]
pub fn annotate_anchors_with(trace: Trace, skinny: bool) -> (Trace, BTreeMap<u64, Anchored>) {
    poem_compiler::fuse::cover::annotate_anchors(trace, &|anchored, ins, outs| {
        let worth = skinny
            || !anchored.paged.is_empty()
            || !anchored.windows.is_empty()
            || anchored.contraction.layout != kernels_ir::Layout::Dense
            || anchored.contraction.acc.is_none();
        worth && kernels_cuda::linear::skeleton::serves(anchored, ins, outs).is_ok()
    })
}

/// Whether this backend's row kernels serve `region` over a chain's planes
/// as it stores them (`chain::fold`'s `serves`): the row skeleton's own
/// contract ([`kernels_cuda::synth::supports`]).
#[must_use]
pub fn serves_region(
    region: &Region,
    ins: &[poem_compiler::fuse::chain::In],
    outs: &[poem_compiler::fuse::chain::Out],
) -> bool {
    {
        let forms: Vec<In> = ins
            .iter()
            .map(|input| {
                if input.by.is_some() {
                    In::Gathered(input.dtype)
                } else if input.one {
                    In::One(input.dtype)
                } else if input.shared {
                    In::Shared(input.dtype)
                } else if input.each {
                    In::Each(input.dtype)
                } else {
                    In::Rows(input.dtype)
                }
            })
            .collect();
        let results: Vec<Out> = outs.iter().map(|out| Out::Rows(out.dtype)).collect();
        kernels_cuda::synth::supports(region, &forms, &results).is_ok()
    }
}

/// Every `fused.anchored` / `fused.epilogue` (or non-destructive `Cover` with
/// `Binding::SynthAnchored` / `Binding::SynthEpilogue`) of `trace`: its node,
/// key, epilogue inputs, outputs, and whether its product landed apart (`true`).
fn anchored(trace: &Trace) -> Vec<(u32, u64, &[ValueId], &[ValueId], bool)> {
    let mut sites = Vec::new();
    for (node, n) in (0u32..).zip(&trace.nodes) {
        match &n.op {
            Operation::Fused(Fused::Anchored { ins, key, outs, .. }) => {
                sites.push((node, *key, ins.as_slice(), outs.as_slice(), false));
            }
            Operation::Fused(Fused::Epilogue { ins, key, outs, .. }) => {
                sites.push((node, *key, ins.as_slice(), outs.as_slice(), true));
            }
            _ => {}
        }
    }
    for cover in &trace.covers {
        for cand in &cover.candidates {
            match cand.binding {
                poem_ir::Binding::SynthAnchored(key) if cover.ins.len() >= 2 => {
                    sites.push((
                        cover.span.start,
                        key,
                        &cover.ins[2..],
                        cover.outs.as_slice(),
                        false,
                    ));
                }
                poem_ir::Binding::SynthEpilogue(key) if !cover.ins.is_empty() => {
                    sites.push((
                        cover.span.start,
                        key,
                        &cover.ins[1..],
                        cover.outs.as_slice(),
                        true,
                    ));
                }
                _ => {}
            }
        }
    }
    sites
}

/// One `fused.region` (or `Binding::SynthRegion` cover) of a trace: its node,
/// parameters (and how each is read), width, region key and results.
struct Site<'t> {
    node: u32,
    ins: &'t [ValueId],
    reads: &'t [RegionRead],
    width: u32,
    body: u64,
    outs: &'t [ValueId],
}

/// Every `fused.region` or `Binding::SynthRegion` cover of `trace`.
fn regions(trace: &Trace) -> Vec<Site<'_>> {
    let mut sites = Vec::new();
    for (node, n) in (0u32..).zip(&trace.nodes) {
        if let Operation::Fused(Fused::Region {
            ins,
            reads,
            width,
            key,
            outs,
        }) = &n.op
        {
            sites.push(Site {
                node,
                ins,
                reads,
                width: *width,
                body: *key,
                outs,
            });
        }
    }
    for cover in &trace.covers {
        for cand in &cover.candidates {
            if let poem_ir::Binding::SynthRegion(key) = cand.binding {
                let (reads, width) = cand
                    .synth
                    .as_ref()
                    .map_or((&[][..], 0u32), |s| (s.reads.as_slice(), s.width));
                sites.push(Site {
                    node: cover.span.start,
                    ins: cover.ins.as_slice(),
                    reads,
                    width,
                    body: key,
                    outs: cover.outs.as_slice(),
                });
            }
        }
    }
    sites
}

impl Regions {
    /// The kernels `trace`'s regions fire, compiled (or read from the disk
    /// cache) and loaded on the current device, `regions` the compiler's.
    /// ROCm generates row kernels but holds no contraction skeleton yet: a
    /// trace with an anchored region is not served there.
    pub(crate) fn load(
        trace: &Trace,
        regions_of: &BTreeMap<u64, Region>,
        anchored_of: &BTreeMap<u64, Anchored>,
        tuning: &kernels_cuda::tuning::Tuning,
    ) -> Result<Regions> {
        #[cfg(feature = "rocm")]
        {
            let _ = (anchored_of, tuning);
            if let Some((node, ..)) = anchored(trace).into_iter().next() {
                return Err(Fault::Unsupported(format!(
                    "the `fused.anchored` at node {node}: this backend has no contraction \
                     skeletons; serve it with `compiler.synth_anchors` off"
                )));
            }
        }
        #[cfg(not(feature = "rocm"))]
        let mut anchors = BTreeMap::new();
        #[cfg(not(feature = "rocm"))]
        let mut batch_kernels: Vec<&'static kernels_cuda::jit::Kernel> = Vec::new();
        #[cfg(not(feature = "rocm"))]
        for (node, key, ins, outs, landed) in anchored(trace) {
            let broken = |why: String| Fault::Region {
                node,
                body: key,
                why,
            };
            if anchors.contains_key(&key) {
                continue;
            }
            let held = anchored_of.get(&key).ok_or_else(|| {
                broken("the compiled model holds no anchored region by its key".into())
            })?;
            if let Some(why) = aliased(ins, outs) {
                return Err(broken(why));
            }
            let stored = |vs: &[ValueId]| {
                vs.iter()
                    .map(|&v| {
                        dtype_of(trace, v)
                            .ok_or_else(|| broken(format!("value {} is a struct", v.0)))
                    })
                    .collect::<Result<Vec<Dtype>>>()
            };
            let read = stored(ins)?;
            kernels_cuda::linear::skeleton::serves(held, &read, &stored(outs)?)
                .map_err(|why| broken(why.to_string()))?;
            let epi = Epilogue::interned_stored(held, &read)?;
            let c = &held.contraction;
            if landed {
                // its product its own op's: the row skeleton's leg alone
                epi.collect_leg(c.n, &mut batch_kernels)?;
            } else {
                epi.collect_every(c.n, c.k, tuning, &mut batch_kernels)?;
            }
            anchors.insert(key, epi);
        }
        let mut kernels = BTreeMap::new();
        for Site {
            node,
            ins,
            reads,
            width,
            body,
            outs,
        } in regions(trace)
        {
            let broken = |why: String| Fault::Region { node, body, why };
            let region = regions_of
                .get(&body)
                .ok_or_else(|| broken("the compiled model holds no region by its key".into()))?;
            if let Some(why) = aliased(ins, outs) {
                return Err(broken(why));
            }
            let stored = |v: ValueId| {
                dtype_of(trace, v).ok_or_else(|| broken(format!("value {} is a struct", v.0)))
            };
            let forms = forms(&trace.values, ins, reads, |v| dtype_of(trace, v)).map_err(broken)?;
            let results = outs
                .iter()
                .map(|&v| stored(v).map(Out::Rows))
                .collect::<Result<Vec<Out>>>()?;
            kernels_cuda::synth::supports(region, &forms, &results)
                .map_err(|why| broken(why.to_string()))?;
            if region.width != width {
                return Err(broken(format!(
                    "the op states rows {width} wide and its region's are not"
                )));
            }
            let held: &mut Variants = kernels.entry((body, width)).or_default();
            if !held.iter().any(|(stored, _)| *stored == forms) {
                let kernel = kernels_cuda::synth::synth_typed(region, &forms, &results)?;
                #[cfg(not(feature = "rocm"))]
                kernel.push_kernels(&mut batch_kernels);
                #[cfg(feature = "rocm")]
                kernel.load()?;
                held.push((forms, kernel));
            }
        }
        #[cfg(not(feature = "rocm"))]
        kernels_cuda::jit::load_batch(&batch_kernels)?;
        Ok(Regions {
            kernels,
            #[cfg(not(feature = "rocm"))]
            anchors,
        })
    }

    /// How many kernels the load generated: one a region, width and
    /// storage, and one epilogue an anchored region.
    #[must_use]
    pub fn len(&self) -> usize {
        let kernels = self.kernels.values().map(Vec::len).sum::<usize>();
        #[cfg(not(feature = "rocm"))]
        let kernels = kernels + self.anchors.len();
        kernels
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The epilogue of the anchored region of key `key`.
    #[cfg(not(feature = "rocm"))]
    pub(crate) fn anchor(&self, key: u64) -> Option<&'static Epilogue> {
        self.anchors.get(&key).copied()
    }

    /// The kernel of the region of key `body` over rows `width` wide, its
    /// parameters stored as `forms` says.
    pub(crate) fn get(&self, body: u64, width: u32, forms: &[In]) -> Option<Synthesized> {
        self.kernels
            .get(&(body, width))?
            .iter()
            .find(|(stored, _)| stored.as_slice() == forms)
            .map(|(_, kernel)| *kernel)
    }
}

/// How each of a region's parameters `ins` is stored: a weight of one
/// element, one row of a weight every row reads, rows picked by id (as
/// `reads` says), one element a row (a position: a value one element a
/// row), or each row its own; in the dtype its plane holds.
pub(crate) fn forms(
    values: &[ValueDecl],
    ins: &[ValueId],
    reads: &[RegionRead],
    dtype: impl Fn(ValueId) -> Option<Dtype>,
) -> std::result::Result<Vec<In>, String> {
    (0..ins.len())
        .map(|k| {
            let v = ins[k];
            let dtype = dtype(v).ok_or_else(|| format!("value {} is a struct", v.0))?;
            let decl = &values[v.0 as usize];
            let read = reads.get(k).copied().unwrap_or_default();
            Ok(if read.by.is_some() {
                In::Gathered(dtype)
            } else if one(decl) {
                In::One(dtype)
            } else if shared(decl) {
                In::Shared(dtype)
            } else if each(decl) {
                In::Each(dtype)
            } else {
                In::Rows(dtype)
            })
        })
        .collect()
}

/// Whether `decl` is one element a row, its own: a value of rows one
/// element wide (a position).
fn each(decl: &ValueDecl) -> bool {
    !matches!(decl.def, Def::Weight(_))
        && matches!(
            &decl.ty,
            Ty::Tensor { shape, .. }
                if matches!(shape.as_slice(), [d] | [d, poem_ir::Dim::Const(1)] if !matches!(d, poem_ir::Dim::Const(_)))
        )
}

/// Why a region's planes are not its own: a result twice, or over one of
/// its parameters. The skeleton's blocks read their rows whole before writing,
/// but a block's row is not another block's.
fn aliased(ins: &[ValueId], outs: &[ValueId]) -> Option<String> {
    outs.iter().enumerate().find_map(|(k, out)| {
        if outs[..k].contains(out) {
            Some(format!("result {k} is an earlier result's value"))
        } else {
            ins.iter()
                .position(|v| v == out)
                .map(|p| format!("result {k} is parameter {p}'s value"))
        }
    })
}

/// Whether `decl` is one row every row reads: a weight of rank 1.
pub(crate) fn shared(decl: &ValueDecl) -> bool {
    matches!(decl.def, Def::Weight(_))
        && matches!(&decl.ty, Ty::Tensor { shape, .. } if shape.len() == 1)
}

/// Whether `decl` is one element every row reads: a weight of one element
/// (a layer's scale).
pub(crate) fn one(decl: &ValueDecl) -> bool {
    matches!(decl.def, Def::Weight(_))
        && matches!(&decl.ty, Ty::Tensor { shape, .. } if shape.as_slice() == [poem_ir::Dim::Const(1)])
}

/// How `v` is stored, a weight as its parameter states; `None` for a
/// struct.
fn dtype_of(trace: &Trace, v: ValueId) -> Option<Dtype> {
    let decl = &trace.values[v.0 as usize];
    match (&decl.def, &decl.ty) {
        (Def::Weight(w), _) => Some(trace.params[*w as usize].dtype),
        (_, Ty::Tensor { dtype, .. }) => Some(*dtype),
        (_, Ty::Struct(_)) => None,
    }
}
