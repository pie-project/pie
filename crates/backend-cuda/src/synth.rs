//! The generated row kernels a load fires: one for each `fused.region`
//! region (poem-loop's, as the compiler folded it) and width its trace
//! holds (`compiler.synth_regions`), each held to the row skeleton's contract
//! ([`crate::kernels_cuda::synth::supports`]), printed by kernels-cuda and loaded
//! with the model, so that no fire compiles one or loads its module.
//!
//! And the contraction skeletons' epilogues a load fires: one for each
//! `fused.anchored` anchored region (`compiler.synth_anchors`), formed only
//! where kernels-cuda serves it ([`crate::kernels_cuda::linear::skeleton::serves`])
//! and its every kernel loaded with the model.
//!
//! The fold forms only regions the skeleton takes; one it does not is the
//! compiler's bug, and the load fails naming it (`Fault::Region`) rather
//! than running something else in its place.

use std::collections::BTreeMap;

use poem_ir::{Def, Dtype, Ty, ValueDecl};
use poem_ir::{RegionRead, Trace, ValueId};
use poem_loop::{Anchored, Region};

use crate::error::{Fault, Result};

#[cfg(not(feature = "rocm"))]
use crate::kernels_cuda::linear::skeleton::Epilogue;
use crate::kernels_cuda::synth::{In, Out, Synthesized};

/// A region's kernels at one width, by how its parameters are read and
/// how its results are stored: two sites of one region whose results land
/// in different dtypes (an f32 blend, and the same blend landing bf16) are
/// two kernels, never one writing the other's dtype.
type Variants = Vec<(Forms, Synthesized)>;

/// How a site's parameters are read and its results stored.
type Forms = (Vec<In>, Vec<Out>);

/// Each generated kernel of a load, by body hash and width, and by how
/// its parameters and results are stored.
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

/// Non-destructive `Cover` anchor annotation (`skinny = true`): attaches
/// `Binding::SynthAnchored` / `Binding::SynthEpilogue` covers while leaving
/// every primitive matmul and epilogue op intact in `trace.nodes`.
#[cfg(not(feature = "rocm"))]
#[must_use]
pub fn annotate_anchors(trace: Trace) -> (Trace, BTreeMap<u64, Anchored>) {
    annotate_anchors_with(trace, true)
}

/// Non-destructive `Cover` anchor annotation: attaches
/// `Binding::SynthAnchored` / `Binding::SynthEpilogue` covers while leaving
/// every primitive matmul and epilogue op intact in `trace.nodes`.
#[cfg(not(feature = "rocm"))]
#[must_use]
pub fn annotate_anchors_with(trace: Trace, skinny: bool) -> (Trace, BTreeMap<u64, Anchored>) {
    poem_compiler::fuse::cover::annotate_anchors(trace, &|anchored, ins, outs| {
        let worth = skinny
            || !anchored.paged.is_empty()
            || !anchored.windows.is_empty()
            || anchored.contraction.layout != poem_loop::Layout::Dense
            || anchored.contraction.acc.is_none();
        worth && crate::kernels_cuda::linear::skeleton::serves(anchored, ins, outs).is_ok()
    })
}

/// Whether this backend's vectorized row skeleton (`width <= MAX_WIDTH` and
/// whole vectors of 8) serves `region`: preferred over `PostChain` hand leaf
/// kernels because it fuses multi-op chains at full vectorized bandwidth,
/// while letting wide standalone ops (e.g. `13824`-wide `SwiGLU` or
/// `262144`-wide `Softcap`) fall through to their vectorized `PostChain`
/// hand kernels rather than the scalar Universal Loop Floor.
#[must_use]
pub fn serves_region_fast(
    region: &Region,
    ins: &[poem_compiler::fuse::chain::In],
    outs: &[poem_compiler::fuse::chain::Out],
) -> bool {
    region.width > 0
        && region.width <= crate::kernels_cuda::synth::MAX_WIDTH
        && region.width.is_multiple_of(8)
        && serves_region(region, ins, outs)
}

/// Whether this backend's row kernels serve `region` over a chain's planes
/// as it stores them (`chain::fold`'s `serves`): the row skeleton's own
/// contract ([`crate::kernels_cuda::synth::supports`]).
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
                let is_by = ins.iter().any(|other| other.by == Some(input.value));
                if input.by.is_some() {
                    In::Gathered(input.dtype)
                } else if input.one {
                    In::One(input.dtype)
                } else if input.shared {
                    In::Shared(input.dtype)
                } else if input.each || is_by {
                    In::Each(input.dtype)
                } else {
                    In::Rows(input.dtype)
                }
            })
            .collect();
        let results: Vec<Out> = outs.iter().map(|out| Out::Rows(out.dtype)).collect();
        crate::kernels_cuda::synth::supports(region, &forms, &results).is_ok()
    }
}

type AnchoredSite<'t> = (u32, u64, &'t [ValueId], &'t [ValueId], bool);

/// Every `fused.anchored` / `fused.epilogue` (or non-destructive `Cover` with
/// `Binding::SynthAnchored` / `Binding::SynthEpilogue`) of `trace`: its node,
/// key, epilogue inputs, outputs, and whether its product landed apart (`true`).
fn anchored(trace: &Trace) -> Vec<AnchoredSite<'_>> {
    let mut sites = Vec::new();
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

/// One `Binding::SynthRegion` cover of a trace: its node,
/// parameters (and how each is read), width, region key and results.
struct Site<'t> {
    node: u32,
    ins: &'t [ValueId],
    reads: &'t [RegionRead],
    width: u32,
    body: u64,
    outs: &'t [ValueId],
}

/// Every `Binding::SynthRegion` cover of `trace`.
fn regions(trace: &Trace) -> Vec<Site<'_>> {
    let mut sites = Vec::new();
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

/// One kernel a load generates for its regions: a region at a width, its
/// parameters read and its results stored as `forms` says, and the first
/// node that fires it.
struct Variant<'r> {
    node: u32,
    body: u64,
    width: u32,
    region: &'r Region,
    forms: Forms,
}

/// The kernels `trace`'s regions fire, one a region, width and storage of
/// its parameters and results, each held to the row skeleton's contract;
/// `regions_of` the compiler's.
fn variants<'r>(trace: &Trace, regions_of: &'r BTreeMap<u64, Region>) -> Result<Vec<Variant<'r>>> {
    let mut held: Vec<Variant<'r>> = Vec::new();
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
        let read = forms(&trace.values, ins, reads, |v| dtype_of(trace, v)).map_err(broken)?;
        let results = outs
            .iter()
            .map(|&v| stored(v).map(Out::Rows))
            .collect::<Result<Vec<Out>>>()?;
        crate::kernels_cuda::synth::supports(region, &read, &results)
            .map_err(|why| broken(why.to_string()))?;
        if region.width != width {
            return Err(broken(format!(
                "the op states rows {width} wide and its region's are not"
            )));
        }
        let forms = (read, results);
        if !held
            .iter()
            .any(|v| v.body == body && v.width == width && v.forms == forms)
        {
            held.push(Variant {
                node,
                body,
                width,
                region,
                forms,
            });
        }
    }
    Ok(held)
}

impl Regions {
    /// The kernels `trace`'s regions fire, compiled (or read from the disk
    /// cache) and loaded on the current device, `regions` the compiler's.
    /// ROCm generates row kernels but holds no contraction skeleton yet: a
    /// trace with an anchored region is not served there.
    pub fn load(
        trace: &Trace,
        regions_of: &BTreeMap<u64, Region>,
        anchored_of: &BTreeMap<u64, Anchored>,
        tuning: &crate::kernels_cuda::tuning::Tuning,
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
        let mut batch_kernels: Vec<&'static crate::kernels_cuda::jit::Kernel> = Vec::new();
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
            crate::kernels_cuda::linear::skeleton::serves(held, &read, &stored(outs)?)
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
        let mut kernels: BTreeMap<(u64, u32), Variants> = BTreeMap::new();
        for Variant {
            node,
            body,
            width,
            region,
            forms,
        } in variants(trace, regions_of)?
        {
            let held = kernels.entry((body, width)).or_default();
            let kernel = crate::kernels_cuda::synth::synth_typed(region, &forms.0, &forms.1)?;
            #[cfg(not(feature = "rocm"))]
            {
                let _ = node;
                kernel.push_kernels(&mut batch_kernels);
                held.push((forms, kernel));
            }
            #[cfg(feature = "rocm")]
            {
                let mut kernel = kernel;
                match kernel.load() {
                    Ok(()) => held.push((forms, kernel)),
                    Err(err) if err.to_string().contains("scratch") => {
                        // Non-destructive `Binding::SynthRegion` cover: if a
                        // body still spills to HIP scratch even on its
                        // narrowest tile, omit it so dispatch declines the
                        // cover and runs its primitive ops cleanly.
                        tracing::warn!(
                            node,
                            body,
                            width,
                            "declining ROCm synth region due to HIP scratch spill: {err}"
                        );
                    }
                    Err(err) => return Err(err.into()),
                }
            }
        }
        #[cfg(not(feature = "rocm"))]
        crate::kernels_cuda::jit::load_batch(&batch_kernels)?;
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

    /// Deterministic content fingerprint of the loaded synthesized row kernels
    /// and anchored epilogues, used by step-boundary hot-swap (`ReloadPiepack`)
    /// to detect schedule changes even when `.piepack` is unchanged.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&mut h, &(self.kernels.len() as u64).to_le_bytes());
        for (&(body, width), variants) in &self.kernels {
            mix(&mut h, &body.to_le_bytes());
            mix(&mut h, &width.to_le_bytes());
            mix(&mut h, &(variants.len() as u64).to_le_bytes());
        }
        #[cfg(not(feature = "rocm"))]
        {
            mix(&mut h, &(self.anchors.len() as u64).to_le_bytes());
            for &key in self.anchors.keys() {
                mix(&mut h, &key.to_le_bytes());
            }
        }
        h
    }

    /// The epilogue of the anchored region of key `key`.
    #[cfg(not(feature = "rocm"))]
    pub(crate) fn anchor(&self, key: u64) -> Option<&'static Epilogue> {
        self.anchors.get(&key).copied()
    }

    /// The kernel of the region of key `body` over rows `width` wide, its
    /// parameters read as `ins` says and its results stored as `outs`.
    pub(crate) fn get(
        &self,
        body: u64,
        width: u32,
        ins: &[In],
        outs: &[Out],
    ) -> Option<Synthesized> {
        self.kernels
            .get(&(body, width))?
            .iter()
            .find(|((i, o), _)| i.as_slice() == ins && o.as_slice() == outs)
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
            let is_by = reads.iter().any(|r| r.by == Some(k as u32));
            Ok(if read.by.is_some() {
                In::Gathered(dtype)
            } else if one(decl) {
                In::One(dtype)
            } else if shared(decl) {
                In::Shared(dtype)
            } else if each(decl) || is_by {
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

/// Whether `decl` is one row every row reads: a 1D `[W]` or `[1, W]` weight
/// or constant-shape 1D intermediate (e.g. `weight.cast(dtype.f32)` in
/// `layernorm` / `rmsnorm_gated`).
pub(crate) fn shared(decl: &ValueDecl) -> bool {
    matches!(
        &decl.ty,
        Ty::Tensor { shape, .. }
            if matches!(
                shape.as_slice(),
                [poem_ir::Dim::Const(_)] | [poem_ir::Dim::Const(1), poem_ir::Dim::Const(_)]
            )
    )
}

/// Whether `decl` is one element every row reads: a `[1]` weight or
/// constant-shape 1-element intermediate.
pub(crate) fn one(decl: &ValueDecl) -> bool {
    matches!(
        &decl.ty,
        Ty::Tensor { shape, .. } if shape.as_slice() == [poem_ir::Dim::Const(1)]
    )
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

#[cfg(test)]
mod tests {
    use poem_ir::{
        Binding, Cover, Def, Dim, ExecCapability, Platform, Realization, RealizeGuard, SynthSite,
        Trace, Ty, ValueDecl, ValueId,
    };
    use poem_loop::{Binary, Op, Region, Shape};

    use super::*;

    const WIDTH: u32 = 64;
    const KEY: u64 = 0x5eed;

    fn row(dtype: Dtype) -> ValueDecl {
        ValueDecl {
            def: Def::Op(0),
            ty: Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(u64::from(WIDTH))],
                dtype,
            },
        }
    }

    /// One site of the region `KEY`, reading `x` and landing `y`.
    fn site(at: u32, x: u32, y: u32) -> Cover {
        Cover {
            span: at..at + 1,
            children: Vec::new(),
            ins: vec![ValueId(x)],
            outs: vec![ValueId(y)],
            candidates: vec![Realization {
                guard: RealizeGuard::Dynamic { batch_dep: false },
                mode: ExecCapability::CaptureSafe,
                binding: Binding::SynthRegion(KEY),
                may_decline: false,
                scratch: Default::default(),
                aliases: Vec::new(),
                layout_reqs: Vec::new(),
                synth: Some(SynthSite {
                    reads: Vec::new(),
                    width: WIDTH,
                    cache: None,
                }),
                call: None,
                cost_us: 1.0,
            }],
        }
    }

    /// One region (`x * x`) at two sites over f32 rows, the first landing
    /// f32 and the second bf16: Inkling 2's attention blend, f32 where a
    /// gate reads it on and bf16 where it lands as a norm's input.
    #[test]
    fn a_region_landing_two_dtypes_is_two_kernels() {
        let trace = Trace {
            name: "two_landings".into(),
            platform: Platform::Cuda,
            params: vec![],
            caches: vec![],
            values: vec![
                row(Dtype::F32),
                row(Dtype::F32),
                row(Dtype::F32),
                row(Dtype::Bf16),
            ],
            nodes: vec![],
            outputs: vec![],
            drafter: None,
            facts: Default::default(),
            inputs: vec![],
            covers: vec![site(0, 0, 2), site(1, 1, 3)],
            cover_hints: vec![],
            banks: vec![],
            ragged_axes: vec![],
        };
        let regions = BTreeMap::from([(
            KEY,
            Region {
                width: WIDTH,
                params: vec![Shape::Row],
                ops: vec![Op::Binary(Binary::Mul, 0, 0)],
                results: vec![1],
                rounds: vec![],
            },
        )]);
        let held = variants(&trace, &regions).expect("the skeleton takes both sites");
        let results: Vec<&[Out]> = held.iter().map(|v| v.forms.1.as_slice()).collect();
        assert_eq!(
            results,
            [[Out::Rows(Dtype::F32)], [Out::Rows(Dtype::Bf16)]],
            "a site landing bf16 must not share the f32 site's kernel, which writes f32 rows \
             twice the bf16 plane's bytes"
        );
    }

    #[test]
    fn one_d_op_intermediate_classifies_as_shared_input() {
        let weight_cast = ValueDecl {
            def: Def::Op(0),
            ty: Ty::Tensor {
                shape: vec![Dim::Const(u64::from(WIDTH))],
                dtype: Dtype::F32,
            },
        };
        let trace = Trace {
            name: "shared_intermediate".into(),
            platform: Platform::Cuda,
            params: vec![],
            caches: vec![],
            values: vec![row(Dtype::F32), weight_cast, row(Dtype::F32)],
            nodes: vec![],
            outputs: vec![],
            drafter: None,
            facts: Default::default(),
            inputs: vec![],
            covers: vec![Cover {
                span: 0..1,
                children: Vec::new(),
                ins: vec![ValueId(0), ValueId(1)],
                outs: vec![ValueId(2)],
                candidates: vec![Realization {
                    guard: RealizeGuard::Unconditional,
                    mode: ExecCapability::CaptureSafe,
                    binding: Binding::SynthRegion(KEY),
                    may_decline: false,
                    scratch: Default::default(),
                    aliases: Vec::new(),
                    layout_reqs: Vec::new(),
                    synth: Some(SynthSite {
                        reads: Vec::new(),
                        width: WIDTH,
                        cache: None,
                    }),
                    call: None,
                    cost_us: 1.0,
                }],
            }],
            cover_hints: vec![],
            banks: vec![],
            ragged_axes: vec![],
        };
        let regions = BTreeMap::from([(
            KEY,
            Region {
                width: WIDTH,
                params: vec![Shape::Row, Shape::Row],
                ops: vec![Op::Binary(Binary::Mul, 0, 1)],
                results: vec![2],
                rounds: vec![],
            },
        )]);
        let held = variants(&trace, &regions).expect("1D f32 op intermediate is a valid Shared input");
        assert_eq!(
            held[0].forms.0,
            vec![In::Rows(Dtype::F32), In::Shared(Dtype::F32)]
        );
    }
}
