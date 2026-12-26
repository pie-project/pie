//! The weight cache's routed experts (SPEC "Weight cache"): every routed
//! bank streams an expert at a time through read-only weight slots of the
//! chunk pool, as the runtime names them.
//!
//! The recipe lays the banks one MoE layer's selects read (gate/up and
//! down, each one's scales and zero points, the expert biases) in one
//! weight shape: an atom is one expert of one layer, its plane of every
//! bank back to back (each plane from a whole word), a slot one atom. The
//! banks themselves stay on the host (the artifact, mapped): the runtime
//! names which atoms are resident and in which slot
//! ([`ExpertCaches::residency`]); the engine fills a newly named slot from
//! the host and points the atom's entry at it. Every routed kernel reads an
//! expert through its atom's entry
//! ([`crate::kernels_slang::linear::moe::select::ExpertTable`]) on every arm.
//!
//! **An expert no slot holds is staged.** Before the first select of a
//! layer whose experts are not all resident reads them, the frame so far
//! lands, the routes are read back, and each routed expert that no slot
//! holds is copied from the host into a seat of a host-visible stage the
//! kernels bind (Vulkan: host-visible memory read in place; wgpu: written
//! through the queue). The stage is a copy of the experts one layer of one
//! fire reads, never the bank: the host copy is the mapped artifact. A fire
//! with every expert resident flushes and stages nothing, and the stage is
//! given back.
//!
//! A staged fire records like any other (where the API records): each flush of a kept frame
//! ends a segment of the recording, and the stage's host step ([`Cut`]: the
//! routes it read, the layer it staged) is kept beside it, so a replay
//! submits a segment, waits, stages that layer's misses again and goes on.
//! The stage and its table are buffers that stand across fires; a recording
//! stands while the layers with an expert in no slot do.
//!
//! **Experts past the pool** ([`ExpertCaches::spread`]). The kernels index the
//! state pool in 32 bits, so on a large device it takes a part of the memory
//! alone. Where the pool cannot hold every expert, whole layers lie in
//! buffers of their own in the memory it cannot reach, bound in the pool's
//! place by the ops of that layer: no kernel reads more buffers for it. The
//! layers left to the pool keep, where the device reads mapped host memory,
//! a copy a layer there, which an op binds as its stage: an expert no slot
//! holds is read where the copy has it, nothing is read back or staged, and a
//! recording runs uncut whatever the residency. That copy is pinned memory,
//! so it is laid within a bound (`[engine.memory] pinned_experts`); past it,
//! and on wgpu, which binds no mapped memory to a kernel, a miss is staged.
//!
//! Each route counts a use of its expert (at the layer's first bank), which
//! [`ExpertCaches::uses`] reports.

use std::collections::BTreeMap;

use crate::kernels_slang::Tensor;
use crate::kernels_slang::linear::moe::select::ExpertTable;
use engine::chunk::{ShapeId, WeightAtom, WeightHeld, WeightKind, WeightResidency, WeightShape};
use poem_compiler::chunk::{ChunkRecipe, WeightKind as RecipeKind};
use poem_ir::{Def, Dtype, Linear, Operands, Operation, Trace};

use crate::backend::{Buffer as _, Context as _, Frame as _, GpuApi};
use crate::error::{Fault, Result};
use crate::experts::{HostPlane, HostTier};
use crate::handles::{Binding, Handles};
use crate::store::Pools;
use crate::store::rows::{NOT_HELD, Uses};

/// Bytes one fill moves through its host-visible upload at most.
const UPLOAD: u64 = 64 << 20;

/// The host threads that lay experts out of the mapped file.
fn lay_threads() -> usize {
    if cfg!(target_arch = "wasm32") {
        1
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
    }
}

/// The routed planes of `trace` the cache streams: every plane of the
/// checkpoint the residency census reads an expert at a time, where every
/// op that reads it is a routed select (its bank or its expert bias) or a
/// routed bias sum, the ops whose kernels read an expert table. A bank's
/// companions (scales, zero points) stream with it.
#[must_use]
pub fn streamed(trace: &Trace) -> Vec<usize> {
    use poem_ir::residency::{Residency, leads, residency};
    let classes = residency(trace);
    let lead = leads(trace);
    let weight = |v: poem_ir::ValueId| match trace.values.get(v.0 as usize).map(|d| &d.def) {
        Some(Def::Weight(w)) => Some(*w as usize),
        _ => None,
    };
    let mut leads_read = vec![false; trace.params.len()];
    let mut refused = vec![false; trace.params.len()];
    let mut inputs = Vec::new();
    for node in &trace.nodes {
        inputs.clear();
        node.op.inputs(&mut inputs);
        let tabled: Vec<poem_ir::ValueId> = match &node.op {
            Operation::Linear(Linear::IndexedMatmul {
                bank,
                bias,
                quant: None,
                ..
            }) => std::iter::once(*bank).chain(*bias).collect(),
            Operation::Gather(poem_ir::Gather::Embed {
                ids,
                weights: Some(_),
                table: bias,
                scales: None,
                concat: false,
                ..
            }) if matches!(
                trace.values.get(ids.0 as usize).map(|d| &d.def),
                Some(Def::Op(n))
                    if matches!(
                        trace.nodes.get(*n as usize).map(|n| &n.op),
                        Some(Operation::Linear(Linear::MoeRoute { .. }))
                    )
            ) =>
            {
                vec![*bias]
            }
            _ => Vec::new(),
        };
        for v in &inputs {
            let Some(at) = weight(*v) else {
                continue;
            };
            if tabled.contains(v) {
                leads_read[at] = true;
            } else {
                refused[at] = true;
            }
        }
    }
    (0..trace.params.len())
        .filter(|&at| {
            let p = lead[at];
            matches!(classes[at], Residency::Expert(_))
                && true
                && trace.params[at].shape.len() >= 2
                && leads_read[p]
                && !refused[p]
        })
        .collect()
}

/// One plane of a layer's atom: its param, where it lies in the atom and
/// the bytes an expert of it takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    pub param: usize,
    pub origin: u64,
    pub bytes: u64,
    pub name: String,
}

/// One MoE layer's banks in a shape: their planes, its first atom and its
/// experts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layer {
    pub planes: Vec<Plane>,
    pub first: u32,
    pub experts: u32,
}

impl Layer {
    /// The bytes an expert takes past its last plane: a slot may be longer,
    /// where the chunk leaves it more.
    fn atom_bytes(&self) -> u64 {
        let end = self.planes.iter().map(|p| p.origin + p.bytes).max();
        end.unwrap_or(0).next_multiple_of(4)
    }
}

/// The layers whose experts are alike, streamed an expert a slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertShape {
    pub id: ShapeId,
    pub layers: Vec<Layer>,
    pub slot_bytes: u64,
    pub per_chunk: u32,
    pub count: u32,
    pub floor: u32,
    /// The routes a fire of the load's most tokens names.
    pub pairs: u32,
    /// The seats of a layer's stage: the experts its widest fire names, or
    /// what one binding holds of them ([`Part`]).
    pub seats: u32,
    pub name: String,
}

impl ExpertShape {
    /// The recipe's expert slots of one piece whose planes are all
    /// `streamed`, a shape each, ids from `first`.
    pub fn of(
        trace: &Trace,
        recipe: &ChunkRecipe,
        streamed: &[usize],
        first: u32,
        max_tokens: u32,
        binding: u64,
    ) -> Result<Vec<ExpertShape>> {
        use poem_ir::residency::{Residency, residency};
        let classes = residency(trace);
        let bytes = crate::weights::plane_bytes(trace)?;
        let mut shapes = Vec::new();
        for slot in &recipe.weights {
            if slot.kind != RecipeKind::Expert
                || slot.pieces != 1
                || slot.banks.is_empty()
                || !slot.banks.iter().all(|bank| {
                    !bank.params.is_empty()
                        && bank
                            .params
                            .iter()
                            .all(|&p| streamed.contains(&(p as usize)))
                })
            {
                continue;
            }
            let mut layers = Vec::with_capacity(slot.banks.len());
            let mut atoms = 0u32;
            let mut top_k = 1u32;
            for bank in &slot.banks {
                let experts = u32::try_from(bank.atoms).unwrap_or(u32::MAX);
                let mut origin = 0u64;
                let mut planes = Vec::with_capacity(bank.params.len());
                for &p in &bank.params {
                    let p = p as usize;
                    let held = trace.params[p].shape.first().copied().unwrap_or(1).max(1);
                    if held != u64::from(experts) || !bytes[p].is_multiple_of(held) {
                        return Err(Fault::Unbound {
                            what: format!(
                                "routed plane `{}`, whose {} bytes are not {experts} experts",
                                trace.params[p].name, bytes[p]
                            ),
                        });
                    }
                    if let Residency::Expert(atom) = classes[p] {
                        top_k = top_k.max(atom.top_k);
                    }
                    let per = bytes[p] / held;
                    planes.push(Plane {
                        param: p,
                        origin,
                        bytes: per,
                        name: trace.params[p].name.clone(),
                    });
                    origin = (origin + per).next_multiple_of(4);
                }
                if origin > slot.bytes {
                    return Err(Fault::Unbound {
                        what: format!(
                            "an expert atom of {origin} bytes laid a plane from a word, where \
                             the recipe's slot holds {}",
                            slot.bytes
                        ),
                    });
                }
                layers.push(Layer {
                    planes,
                    first: atoms,
                    experts,
                });
                atoms = atoms.saturating_add(experts);
            }
            let widest = layers.iter().map(|l| l.experts).max().unwrap_or(0);
            let pairs = max_tokens.max(1).saturating_mul(top_k);
            let bound = u32::try_from(binding / slot.bytes.max(1)).unwrap_or(u32::MAX);
            let seats = widest.min(pairs).min(bound).max(1);
            let id = ShapeId(first + u32::try_from(shapes.len()).unwrap_or(u32::MAX));
            shapes.push(ExpertShape {
                id,
                name: trace.params[layers[0].planes[0].param].name.clone(),
                layers,
                slot_bytes: slot.bytes,
                per_chunk: u32::try_from(slot.per_chunk(recipe.chunk_bytes)).unwrap_or(u32::MAX),
                count: atoms,
                floor: u32::try_from(slot.floor).unwrap_or(u32::MAX),
                pairs,
                seats,
            });
        }
        Ok(shapes)
    }

    #[must_use]
    pub fn facts(&self) -> WeightShape {
        WeightShape {
            id: self.id,
            kind: WeightKind::Expert,
            slot_bytes: self.slot_bytes,
            slots_per_chunk: self.per_chunk,
            count: self.count,
            floor_slots: self.floor,
            name: self.name.clone(),
            // The runtime places every expert; the load seats none.
            seated: None,
            lendable: 0,
            reclaimable: false,
        }
    }

    /// Every param of this shape.
    pub fn params(&self) -> impl Iterator<Item = usize> + '_ {
        self.layers
            .iter()
            .flat_map(|l| l.planes.iter().map(|p| p.param))
    }
}

/// Where a layer's experts lie outside the pool's slots.
#[derive(Debug)]
enum Apart<B: GpuApi> {
    /// Nowhere: a slot holds an expert, or a fire stages it.
    None,
    /// Every one on the device, `per` a buffer, for the load's life.
    Device { bufs: Vec<B::Buffer>, per: u32 },
    /// Every one in host memory the device reads, beside the slots.
    Host(B::Buffer),
}

/// One expert shape's cache: which slot each atom lies in, the device's
/// view of that, the uses counted and the experts staged a fire.
#[derive(Debug)]
struct Cache<B: GpuApi> {
    shape: ExpertShape,
    /// Each atom's slot ref, [`NOT_HELD`] where none.
    slots: Vec<u32>,
    /// Each atom's pool unit as kernels read it.
    units: B::Buffer,
    /// A use a route read, an atom each.
    hits: B::Buffer,
    /// Each atom's seat of the stage this fire, where staged.
    staged: B::Buffer,
    /// The experts staged for the layer a fire reads now; none while every
    /// atom is resident.
    stage: Option<B::Buffer>,
    /// A pass's routes ([`Part`]), where some fire names more experts than
    /// the stage seats.
    masked: Option<B::Buffer>,
    /// The set is the load's for life.
    held: bool,
    /// The bytes a pool unit of this shape counts: `gcd(chunk, slot)`.
    unit: u64,
    /// Each layer's experts outside the pool.
    apart: Vec<Apart<B>>,
    /// The atoms the runtime places: those of the layers before the first
    /// on the device apart (the shape's last layers).
    pooled: u32,
    /// Experts lie past the pool ([`ExpertCaches::spread`]): the runtime
    /// lends the layers left their slots and takes them back for state.
    spread: bool,
    /// Each layer that has only the slots stages at every fire, whatever
    /// they hold: a recording's cuts stand as they come and go.
    cuts_stand: bool,
}

impl<B: GpuApi> Cache<B> {
    fn resident(&self) -> u32 {
        u32::try_from(self.slots.iter().filter(|&&s| s != NOT_HELD).count()).unwrap_or(u32::MAX)
    }

    fn stage_bytes(&self) -> u64 {
        u64::from(self.shape.seats) * self.shape.slot_bytes
    }

    /// Whether a fire of layer `l` may read an expert only staging brings.
    fn stages(&self, l: usize) -> bool {
        let layer = &self.shape.layers[l];
        let first = layer.first as usize;
        matches!(self.apart[l], Apart::None)
            && (self.cuts_stand
                || self.slots[first..first + layer.experts as usize].contains(&NOT_HELD))
    }

    /// Lays the stage where some layer stages, and gives it back where none
    /// does.
    fn lay_stage(&mut self, device: &B::Context) -> Result<()> {
        if !(0..self.shape.layers.len()).any(|l| self.stages(l)) {
            self.stage = None;
        } else if self.stage.is_none() {
            self.stage = Some(B::Buffer::host(
                device,
                self.stage_bytes().max(4),
                crate::books::owners::WEIGHT_CACHE,
            )?);
        }
        Ok(())
    }

    /// The shape as the runtime counts it: the atoms it places. `None`
    /// where it places none.
    fn facts(&self) -> Option<WeightShape> {
        (self.pooled > 0).then(|| WeightShape {
            count: self.pooled,
            reclaimable: self.spread,
            ..self.shape.facts()
        })
    }
}

/// The routes a fire's layer read back and staged: `(routes handle, rows,
/// width, cache, layer, region, run)`, and the op's first plane and the pass
/// where it staged in parts.
pub type StageKey = (u32, u32, u32, usize, usize, u32, u32, Option<(usize, u32)>);

/// How an op stages experts its layer's stage does not hold at once: its own
/// planes of them alone, the layer's other ops theirs, in passes of what the
/// stage seats. Each pass runs the op over routes that name its experts and
/// no others, so every route's row is written by one of them.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Part {
    /// The op's planes, by their place among the layer's.
    planes: Vec<usize>,
    /// Where they start in an atom, and the bytes to their end. A seat holds
    /// those bytes, the first this far into the stage, so that a plane lies
    /// as far past a seat's start as past an atom's.
    from: u64,
    bytes: u64,
    seats: u32,
    /// The experts the fire's routes may name.
    named: u32,
}

impl Part {
    fn passes(&self) -> u32 {
        self.named.div_ceil(self.seats.max(1)).max(1)
    }
}

/// A walk's expert stages: the layer staged last (once a layer of a fire),
/// and, in order, each stage's host step, which a recorded fire's replay
/// repeats between the segments its flushes cut.
#[derive(Default)]
pub struct Staged<B: GpuApi> {
    pub last: Option<StageKey>,
    pub cuts: Vec<Cut<B>>,
}

/// One stage's host step: the routes of layer `layer` of cache `cache`,
/// `bytes` of them where `routes` lies.
#[derive(Clone)]
pub struct Cut<B: GpuApi> {
    cache: usize,
    layer: usize,
    routes: Binding<B>,
    bytes: u64,
    part: Option<(Part, u32)>,
}

/// The load's routed experts.
#[derive(Debug)]
pub struct ExpertCaches<B: GpuApi> {
    caches: Vec<Cache<B>>,
    /// Each streamed plane's cache, layer and place among the layer's.
    by_param: BTreeMap<usize, (usize, usize, usize)>,
    /// What a binding with nothing to read binds.
    spare: B::Buffer,
}

impl<B: GpuApi> ExpertCaches<B> {
    /// The caches of `shapes`, nothing resident.
    pub fn new(device: &B::Context, shapes: Vec<ExpertShape>, chunk_bytes: u64) -> Result<Self> {
        let mut caches = Vec::with_capacity(shapes.len());
        let mut by_param = BTreeMap::new();
        for shape in shapes {
            let atoms = shape.count.max(1);
            for (l, layer) in shape.layers.iter().enumerate() {
                for (k, plane) in layer.planes.iter().enumerate() {
                    by_param.insert(plane.param, (caches.len(), l, k));
                }
            }
            let mut units = B::Buffer::host(
                device,
                u64::from(atoms) * 4,
                crate::books::owners::WEIGHT_CACHE,
            )?;
            units.write(0, &vec![0xffu8; atoms as usize * 4])?;
            let mut staged = B::Buffer::host(
                device,
                u64::from(atoms) * 4,
                crate::books::owners::WEIGHT_CACHE,
            )?;
            staged.write(0, &vec![0xffu8; atoms as usize * 4])?;
            let mut cache = Cache {
                slots: vec![NOT_HELD; shape.count as usize],
                units,
                hits: B::Buffer::host(
                    device,
                    u64::from(atoms) * 4,
                    crate::books::owners::WEIGHT_CACHE,
                )?,
                staged,
                stage: None,
                masked: (shape.seats < shape.pairs
                    && shape.layers.iter().any(|l| l.experts > shape.seats))
                .then(|| {
                    B::Buffer::host(
                        device,
                        u64::from(shape.pairs) * 4,
                        crate::books::owners::WEIGHT_CACHE,
                    )
                })
                .transpose()?,
                held: false,
                unit: crate::store::layout::gcd(chunk_bytes, shape.slot_bytes),
                apart: shape.layers.iter().map(|_| Apart::None).collect(),
                pooled: shape.count,
                spread: false,
                cuts_stand: false,
                shape,
            };
            cache.stage = Some(B::Buffer::host(
                device,
                cache.stage_bytes().max(4),
                crate::books::owners::WEIGHT_CACHE,
            )?);
            caches.push(cache);
        }
        Ok(ExpertCaches {
            caches,
            by_param,
            spare: B::Buffer::host(device, 16, crate::books::owners::WEIGHT_CACHE)?,
        })
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.caches.is_empty()
    }

    /// The weight shapes the runtime counts.
    #[must_use]
    pub fn facts(&self) -> Vec<WeightShape> {
        self.caches.iter().filter_map(Cache::facts).collect()
    }

    /// Lays experts outside a pool that cannot hold them all: whole layers,
    /// the last first, in at most `device_room` bytes of device memory (each
    /// in as many bindings as the pool is bound in), then a copy of every
    /// layer left, where `host_room` bytes of host memory the device reads
    /// hold them all, each in a binding. A layer in neither stays with the
    /// pool's slots and the stage; where fires are recorded (`records`) it
    /// stages at each, so no recording is lost as its slots go to state and
    /// come back. The layers and bytes laid on the device, then on the host.
    pub fn spread(
        &mut self,
        device: &B::Context,
        host: &HostTier<B>,
        planes: &BTreeMap<usize, &HostPlane>,
        mut device_room: u64,
        host_room: u64,
        records: bool,
    ) -> Result<[(u32, u64); 2]> {
        let binding = device.max_buffer();
        let mut laid = [(0u32, 0u64); 2];
        for cache in &mut self.caches {
            for l in (0..cache.shape.layers.len()).rev() {
                let experts = cache.shape.layers[l].experts;
                let atom = cache.shape.layers[l].atom_bytes().max(1);
                let bytes = u64::from(experts) * atom;
                let per = u32::try_from(binding / atom)
                    .unwrap_or(u32::MAX)
                    .min(experts);
                if per == 0 || bytes > device_room || experts.div_ceil(per) > device.pool_segments()
                {
                    break;
                }
                let bufs = (0..experts.div_ceil(per))
                    .map(|at| {
                        let held = u64::from(per.min(experts - at * per)) * atom;
                        B::Buffer::zeroed(device, held, crate::books::owners::WEIGHT_CACHE)
                    })
                    .collect::<Result<Vec<_>>>();
                let bufs = match bufs {
                    Ok(bufs) => bufs,
                    Err(why) => {
                        tracing::warn!(%why, "the device lays no more experts beside its pool");
                        device_room = 0;
                        break;
                    }
                };
                Self::land(device, host, planes, &cache.shape, l, &bufs, per)?;
                cache.apart[l] = Apart::Device { bufs, per };
                cache.pooled = cache.shape.layers[l].first;
                device_room -= bytes;
                laid[0] = (laid[0].0 + 1, laid[0].1 + bytes);
            }
        }
        // A copy of every layer left, or of none: a load reads its misses one
        // way.
        let left = |cache: &Cache<B>| {
            let layers = cache.shape.layers.iter();
            let left: Vec<u64> = layers
                .take_while(|layer| layer.first < cache.pooled)
                .map(|layer| u64::from(layer.experts) * layer.atom_bytes())
                .collect();
            left
        };
        let each: Vec<Vec<u64>> = self.caches.iter().map(left).collect();
        let mut copied = each.iter().flatten().sum::<u64>() <= host_room
            && each.iter().flatten().all(|&bytes| bytes <= binding);
        for (cache, each) in self.caches.iter_mut().zip(each) {
            for (l, bytes) in each.into_iter().enumerate().filter(|_| copied) {
                let copy = match B::Buffer::host(device, bytes, crate::books::owners::WEIGHT_CACHE)
                {
                    Ok(copy) => copy,
                    Err(why) => {
                        tracing::warn!(%why, "the host pins no more copies of experts");
                        copied = false;
                        break;
                    }
                };
                let layer = &cache.shape.layers[l];
                Self::lay(host, planes, &cache.shape, l, 0..layer.experts, &copy)?;
                let seats: Vec<u8> = (0..layer.experts).flat_map(u32::to_le_bytes).collect();
                cache.staged.write(u64::from(layer.first) * 4, &seats)?;
                cache.apart[l] = Apart::Host(copy);
                laid[1] = (laid[1].0 + 1, laid[1].1 + bytes);
            }
            (cache.spread, cache.cuts_stand) = (true, records);
            cache.lay_stage(device)?;
        }
        host.map().release();
        Ok(laid)
    }

    /// Lays experts `experts` of layer `l` in `into`, a seat each from its
    /// start, each block of the file checked at its first read.
    fn lay(
        host: &HostTier<B>,
        planes: &BTreeMap<usize, &HostPlane>,
        shape: &ExpertShape,
        l: usize,
        experts: std::ops::Range<u32>,
        into: &B::Buffer,
    ) -> Result<()> {
        let layer = &shape.layers[l];
        let mut pieces = Vec::new();
        for plane in layer.planes.iter().filter_map(|p| planes.get(&p.param)) {
            plane.locate(
                u64::from(experts.start)..u64::from(experts.end),
                &mut pieces,
            )?;
        }
        let seats: Vec<(u32, u32)> = experts.clone().zip(0..).collect();
        let of: Vec<&Plane> = layer.planes.iter().collect();
        let atom = |e: u32, put: &mut dyn FnMut(u64, &[u8]) -> Result<()>| {
            Self::pieces(&of, 0, u64::from(e), host, planes, put)
        };
        host.map().first_read(&pieces, || {
            Self::copy_seats(atom, 0, layer.atom_bytes(), &seats, into, lay_threads())
        })
    }

    /// Lays each `(expert, seat)` of `seats`, whose pieces `atom` hands out,
    /// at its seat of `bytes` bytes from `at` of `into`, over `threads` host
    /// threads.
    fn copy_seats(
        atom: impl Fn(u32, &mut dyn FnMut(u64, &[u8]) -> Result<()>) -> Result<()> + Sync,
        at: u64,
        bytes: u64,
        seats: &[(u32, u32)],
        into: &B::Buffer,
        threads: usize,
    ) -> Result<()> {
        let copy = |part: &[(u32, u32)]| -> Result<()> {
            // A queue's write takes an expert whole. A mapped buffer takes
            // each piece straight from the file's pages: a buffer between
            // them is pages faulted in anew, dearer than the bytes.
            let mut held = Vec::new();
            for &(e, seat) in part {
                let seat = at + u64::from(seat) * bytes;
                if B::MAPS_HOST {
                    atom(e, &mut |rel, piece| into.write_shared(seat + rel, piece))?;
                    continue;
                }
                held.resize(usize::try_from(bytes).unwrap_or(0), 0u8);
                atom(e, &mut |rel, piece| {
                    let rel = usize::try_from(rel).unwrap_or(usize::MAX);
                    held[rel..rel + piece.len()].copy_from_slice(piece);
                    Ok(())
                })?;
                into.write_shared(seat, &held)?;
            }
            Ok(())
        };
        // A tab spawns no thread.
        #[cfg(target_arch = "wasm32")]
        {
            let _ = threads;
            copy(seats)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let part = seats.len().div_ceil(threads.max(1)).max(1);
            if seats.len() <= part {
                return copy(seats);
            }
            std::thread::scope(|scope| {
                let workers: Vec<_> = seats
                    .chunks(part)
                    .map(|part| scope.spawn(|| copy(part)))
                    .collect();
                workers
                    .into_iter()
                    .try_for_each(|w| w.join().expect("a copying worker does not panic"))
            })
        }
    }

    /// Fills `bufs`, `per` experts each, with layer `l` of `shape`, in
    /// uploads of [`UPLOAD`] bytes at most.
    fn land(
        device: &B::Context,
        host: &HostTier<B>,
        planes: &BTreeMap<usize, &HostPlane>,
        shape: &ExpertShape,
        l: usize,
        bufs: &[B::Buffer],
        per: u32,
    ) -> Result<()> {
        let experts = shape.layers[l].experts;
        let slot = shape.layers[l].atom_bytes();
        let step = u32::try_from(UPLOAD / slot.max(1))
            .unwrap_or(u32::MAX)
            .clamp(1, per);
        let upload = B::Buffer::host(
            device,
            u64::from(step) * slot,
            crate::books::owners::WEIGHT_CACHE,
        )?;
        let mut at = 0;
        while at < experts {
            // No upload lands across two buffers.
            let end = (at + step).min(experts).min((at / per + 1) * per);
            Self::lay(host, planes, shape, l, at..end, &upload)?;
            let mut frame = device.frame()?;
            frame.copy(
                &upload,
                0,
                &bufs[(at / per) as usize],
                u64::from(at % per) * slot,
                u64::from(end - at) * slot,
            )?;
            frame.commit()?;
            at = end;
        }
        Ok(())
    }

    /// Each layer of each shape with an expert no slot holds: a fire stages
    /// at those, a recording cut a segment at each.
    #[must_use]
    pub fn staged_layers(&self) -> Vec<bool> {
        self.caches
            .iter()
            .flat_map(|c| (0..c.shape.layers.len()).map(|l| c.stages(l)))
            .collect()
    }

    #[must_use]
    pub fn streams(&self, param: usize) -> bool {
        self.by_param.contains_key(&param)
    }

    /// Whether any slot of these caches lies in logical chunks `chunks` (a
    /// seat run an engine's own fire writes).
    #[must_use]
    pub fn holds_in(&self, chunks: std::ops::Range<u32>) -> bool {
        self.caches.iter().any(|c| {
            c.slots
                .iter()
                .any(|&s| s != NOT_HELD && chunks.contains(&(s / c.shape.per_chunk.max(1))))
        })
    }

    /// The planes a routed op reads, by param: `bank`'s codes (or its
    /// dense plane), scales and zero points, and the expert bias `bias`;
    /// `None` where `bank` (else `bias`) is not streamed.
    #[must_use]
    pub fn planes_of(
        &self,
        bank: Option<usize>,
        bias: Option<usize>,
    ) -> Option<[Option<usize>; 4]> {
        let lead = bank.or(bias)?;
        let &(c, l, _) = self.by_param.get(&lead)?;
        let layer = &self.caches[c].shape.layers[l];
        let companion = |suffix: &str| {
            let bank = bank?;
            let name = format!(
                "{}{suffix}",
                layer.planes.iter().find(|p| p.param == bank)?.name
            );
            layer
                .planes
                .iter()
                .find(|p| p.name == name)
                .map(|p| p.param)
        };
        Some([
            bank,
            companion(poem_ir::SCALES),
            companion(poem_ir::BIASES),
            bias,
        ])
    }

    /// The host bytes a fire's staging holds now.
    #[must_use]
    pub fn stage_bytes(&self) -> u64 {
        self.caches
            .iter()
            .filter_map(|c| c.stage.as_ref())
            .map(B::Buffer::bytes)
            .sum()
    }

    /// Takes `residency` as the whole set (its atoms of these shapes): fills
    /// each slot newly named from the host (`host`, the planes by param in
    /// `planes`), rewrites the atoms' entries, and gives the stage back once
    /// every atom is resident. The caller has drained every fire. The slots
    /// it filled.
    pub fn residency(
        &mut self,
        device: &B::Context,
        pools: &Pools<B>,
        host: &HostTier<B>,
        planes: &BTreeMap<usize, &HostPlane>,
        residency: &WeightResidency,
    ) -> Result<usize> {
        let mut named: Vec<Vec<u32>> = self
            .caches
            .iter()
            .map(|c| vec![NOT_HELD; c.shape.count as usize])
            .collect();
        for resident in &residency.resident {
            let Some(at) = self
                .caches
                .iter()
                .position(|c| c.shape.id == resident.atom.shape)
            else {
                continue;
            };
            let cache = &self.caches[at];
            let atom = resident.atom.atom as usize;
            if resident.atom.atom >= cache.pooled {
                return Err(Fault::Ceiling {
                    what: "atoms of an expert shape",
                    need: u64::from(resident.atom.atom) + 1,
                    have: u64::from(cache.pooled),
                });
            }
            pools.weight_slot(cache.shape.per_chunk, cache.shape.slot_bytes, resident.slot)?;
            named[at][atom] = resident.slot;
        }
        for (cache, named) in self.caches.iter().zip(&named) {
            if cache.held
                && (!residency.held || named.iter().zip(&cache.slots).any(|(n, s)| n != s))
            {
                return Err(Fault::Unbound {
                    what: format!(
                        "a weight residency that moves the experts of `{}`, held for the \
                         load's life",
                        cache.shape.name
                    ),
                });
            }
        }
        let mut fills: Vec<(u64, usize, u32)> = Vec::new();
        for (at, (cache, named)) in self.caches.iter().zip(&named).enumerate() {
            for (atom, (&want, &have)) in named.iter().zip(&cache.slots).enumerate() {
                if want != NOT_HELD && want != have {
                    let to =
                        pools.weight_slot(cache.shape.per_chunk, cache.shape.slot_bytes, want)?;
                    fills.push((to, at, u32::try_from(atom).unwrap_or(u32::MAX)));
                }
            }
        }
        let filled = fills.len();
        // An expert the host copy holds crosses from it, the rest from the
        // mapped file.
        let (copied, mut fills): (Vec<_>, Vec<_>) =
            fills.into_iter().partition(|&(_, cache, atom)| {
                let cache = &self.caches[cache];
                let l = cache.shape.layers.partition_point(|l| l.first <= atom) - 1;
                matches!(cache.apart[l], Apart::Host(_))
            });
        self.fill_copied(device, pools, copied)?;
        let mut pieces = Vec::new();
        for &(_, cache, atom) in &fills {
            let shape = &self.caches[cache].shape;
            let layer = shape.layers.iter().rfind(|l| l.first <= atom);
            for (layer, plane) in layer
                .iter()
                .flat_map(|l| l.planes.iter().map(move |p| (l, p)))
            {
                if let Some(plane) = planes.get(&plane.param) {
                    let expert = u64::from(atom - layer.first);
                    plane.locate(expert..expert + 1, &mut pieces)?;
                }
            }
        }
        host.map().first_read(&pieces, || {
            self.fill(device, pools, host, planes, &mut fills)
        })?;
        for (cache, named) in self.caches.iter_mut().zip(named) {
            cache.slots = named;
            cache.held = residency.held;
            cache.lay_stage(device)?;
        }
        self.restage(pools)?;
        Ok(filled)
    }

    /// Expert `expert` of a layer's planes `of`, each piece the file holds
    /// whole handed to `put` with its place past byte `from` of the atom.
    fn pieces(
        of: &[&Plane],
        from: u64,
        expert: u64,
        host: &HostTier<B>,
        planes: &BTreeMap<usize, &HostPlane>,
        put: &mut dyn FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        for plane in of {
            let host_plane = planes.get(&plane.param).ok_or_else(|| Fault::Unbound {
                what: format!(
                    "routed plane param {}, which the host tier does not hold",
                    plane.param
                ),
            })?;
            let at = plane.origin - from;
            host_plane.row(host.map(), expert, |rel, bytes| put(at + rel, bytes))?;
        }
        Ok(())
    }

    /// Fills the slots `fills` names (virtual byte, cache, atom) from the
    /// host copies of their layers, in one frame.
    fn fill_copied(
        &self,
        device: &B::Context,
        pools: &Pools<B>,
        mut fills: Vec<(u64, usize, u32)>,
    ) -> Result<()> {
        if fills.is_empty() {
            return Ok(());
        }
        fills.sort_unstable_by_key(|&(to, cache, atom)| (cache, atom, to));
        let mut frame = device.frame()?;
        for (to, cache, atom) in fills {
            let cache = &self.caches[cache];
            let l = cache.shape.layers.partition_point(|l| l.first <= atom) - 1;
            let Apart::Host(copy) = &cache.apart[l] else {
                continue;
            };
            let seat = u64::from(atom - cache.shape.layers[l].first);
            let (into, local) = pools.locate(to)?;
            let slot = cache.shape.layers[l].atom_bytes();
            frame.copy_regions(copy, into, &[(seat * slot, local, slot)])?;
        }
        frame.commit()
    }

    /// Fills the slots `fills` names (virtual byte, cache, atom) with their
    /// experts from the host, in uploads of [`UPLOAD`] bytes at most.
    fn fill(
        &self,
        device: &B::Context,
        pools: &Pools<B>,
        host: &HostTier<B>,
        planes: &BTreeMap<usize, &HostPlane>,
        fills: &mut [(u64, usize, u32)],
    ) -> Result<()> {
        fills.sort_unstable();
        let mut start = 0usize;
        while start < fills.len() {
            let mut bytes = 0u64;
            let mut end = start;
            while end < fills.len() {
                let slot = self.caches[fills[end].1].shape.slot_bytes;
                if bytes > 0 && bytes + slot > UPLOAD {
                    break;
                }
                bytes += slot;
                end += 1;
            }
            let mut upload =
                B::Buffer::host(device, bytes.max(4), crate::books::owners::WEIGHT_CACHE)?;
            let mut at = 0u64;
            let mut image = Vec::new();
            for &(_, cache, atom) in &fills[start..end] {
                let shape = &self.caches[cache].shape;
                image.clear();
                image.resize(usize::try_from(shape.slot_bytes).unwrap_or(0), 0);
                let l = shape.layers.partition_point(|l| l.first <= atom) - 1;
                let layer = &shape.layers[l];
                let of: Vec<&Plane> = layer.planes.iter().collect();
                let expert = u64::from(atom - layer.first);
                Self::pieces(&of, 0, expert, host, planes, &mut |rel, piece| {
                    let rel = usize::try_from(rel).unwrap_or(usize::MAX);
                    image[rel..rel + piece.len()].copy_from_slice(piece);
                    Ok(())
                })?;
                upload.write(at, &image)?;
                at += shape.slot_bytes;
            }
            // One copy of many regions a segment, slots side by side merged.
            let mut frame = device.frame()?;
            let mut at = 0u64;
            let mut regions: Vec<(u64, u64, u64)> = Vec::new();
            let mut into: Option<(&B::Buffer, u64)> = None;
            for &(to, cache, _) in &fills[start..end] {
                let slot = self.caches[cache].shape.slot_bytes;
                let (buffer, local) = pools.locate(to)?;
                let segment = to - local;
                if into.is_some_and(|(_, held)| held != segment) {
                    let (buffer, _) = into.take().expect("checked");
                    frame.copy_regions(&upload, buffer, &regions)?;
                    regions.clear();
                }
                into = Some((buffer, segment));
                match regions.last_mut() {
                    Some(last) if last.0 + last.2 == at && last.1 + last.2 == local => {
                        last.2 += slot;
                    }
                    _ => regions.push((at, local, slot)),
                }
                at += slot;
            }
            if let Some((buffer, _)) = into {
                frame.copy_regions(&upload, buffer, &regions)?;
            }
            frame.commit()?;
            start = end;
        }
        Ok(())
    }

    /// Rewrites every atom's entry from its slot ref through the pool's
    /// chunk table: after a residency, and after an evacuation moves a
    /// chunk. The caller has drained every fire that reads the entries.
    pub fn restage(&mut self, pools: &Pools<B>) -> Result<()> {
        let entries = self.entries(pools)?;
        self.write_entries(&entries)
    }

    /// Every cache's entries as `pools`' chunk table places them, each
    /// cache's in one run of bytes, nothing written: what an evacuation
    /// resolves against its moved table before it commits a copy.
    pub fn entries(&self, pools: &Pools<B>) -> Result<Vec<Vec<u8>>> {
        let mut entries = Vec::with_capacity(self.caches.len());
        for cache in &self.caches {
            let mut units = Vec::with_capacity(cache.slots.len() * 4);
            // An expert on the device apart is named by its seat in its
            // layer's buffers, a unit an atom ([`Self::table`]).
            let seats = (cache.shape.layers.iter().zip(&cache.apart)).flat_map(|(layer, apart)| {
                let apart = matches!(apart, Apart::Device { .. });
                (0..layer.experts).map(move |e| apart.then_some(e))
            });
            for (&slot, seat) in cache.slots.iter().zip(seats) {
                let unit = if let Some(seat) = seat {
                    seat
                } else if slot == NOT_HELD {
                    NOT_HELD
                } else {
                    let at =
                        pools.weight_slot(cache.shape.per_chunk, cache.shape.slot_bytes, slot)?;
                    u32::try_from(at / cache.unit).map_err(|_| Fault::Ceiling {
                        what: "pool units an expert table's entry names",
                        need: at / cache.unit,
                        have: u64::from(u32::MAX),
                    })?
                };
                units.extend_from_slice(&unit.to_le_bytes());
            }
            entries.push(units);
        }
        Ok(entries)
    }

    /// Writes `entries` ([`Self::entries`]) into the caches' tables. The
    /// caller has drained every fire that reads them.
    pub fn write_entries(&mut self, entries: &[Vec<u8>]) -> Result<()> {
        for (cache, units) in self.caches.iter_mut().zip(entries) {
            cache.units.write(0, units)?;
        }
        Ok(())
    }

    /// The uses counted since the last call, and where each shape's atoms
    /// lie; the counts start over. The caller has drained every fire.
    pub fn uses(&mut self) -> Result<Uses> {
        let mut uses = Vec::new();
        let mut held = Vec::with_capacity(self.caches.len());
        for cache in &mut self.caches {
            let atoms = cache.shape.count as usize;
            let mut raw = vec![0u8; atoms * 4];
            cache.hits.read(0, &mut raw)?;
            for (atom, word) in raw.as_chunks::<4>().0.iter().enumerate() {
                let n = u32::from_le_bytes(*word);
                if n > 0 && atom < cache.pooled as usize {
                    uses.push((
                        WeightAtom {
                            shape: cache.shape.id,
                            atom: u32::try_from(atom).unwrap_or(u32::MAX),
                        },
                        n,
                    ));
                }
            }
            cache.hits.zero_span(0, raw.len() as u64)?;
            let resident = cache.resident() + (cache.shape.count - cache.pooled);
            held.push(WeightHeld {
                shape: cache.shape.id,
                resident,
                host: cache.shape.count - resident,
            });
        }
        Ok((uses, held))
    }

    /// How an op reading `planes` stages for a fire of `pairs` routes, where
    /// the stage may not seat every expert they name.
    fn part(&self, planes: [Option<usize>; 4], pairs: u32) -> Option<Part> {
        let lead = planes.iter().flatten().next()?;
        let &(c, l, _) = self.by_param.get(lead)?;
        let cache = &self.caches[c];
        let layer = &cache.shape.layers[l];
        let named = layer.experts.min(pairs);
        if named <= cache.shape.seats || !cache.stages(l) {
            return None;
        }
        let held: Vec<usize> = planes
            .iter()
            .flatten()
            .filter_map(|p| self.by_param.get(p).map(|&(_, _, k)| k))
            .collect();
        let from = held.iter().map(|&k| layer.planes[k].origin).min()?;
        let end = held
            .iter()
            .map(|&k| layer.planes[k].origin + layer.planes[k].bytes)
            .max()?;
        let bytes = (end - from).next_multiple_of(4);
        let seats = (cache.stage_bytes().saturating_sub(from)) / bytes.max(1);
        Some(Part {
            planes: held,
            from,
            bytes,
            seats: u32::try_from(seats).unwrap_or(u32::MAX),
            named,
        })
    }

    /// The passes an op reading `planes` runs in for a fire of `pairs`
    /// routes: one, but where its layer's stage may not seat every expert
    /// they name.
    #[must_use]
    pub fn passes(&self, planes: [Option<usize>; 4], pairs: u32) -> u32 {
        self.part(planes, pairs).map_or(1, |part| part.passes())
    }

    /// The expert table a routed op reading `planes` (`[codes or the dense
    /// plane, scales, zero points, the expert bias]`, by param) through
    /// `routes` reads, the pool as `pool` binds it; `count`: its routes
    /// count uses (the layer's first bank). Where some routed expert is in
    /// no slot, the frame so far lands, the routes are read back and those
    /// experts are staged, once a layer of a fire (`key`, held in `read`).
    /// `None` where the planes are not streamed. Pass `pass` of
    /// [`Self::passes`] for a fire of `pairs` routes, with the routes it runs
    /// over.
    #[allow(clippy::too_many_arguments)]
    pub fn table(
        &self,
        handles: &Handles<B>,
        host: &HostTier<B>,
        host_planes: &BTreeMap<usize, &HostPlane>,
        planes: [Option<usize>; 4],
        routes: Tensor,
        at: (u32, u32),
        read: &std::cell::RefCell<Staged<B>>,
        pool: crate::kernels_slang::Segments,
        stages: bool,
        (pairs, pass): (u32, u32),
    ) -> Result<Option<(ExpertTable, Tensor)>> {
        let Some(lead) = planes.iter().flatten().next() else {
            return Ok(None);
        };
        let Some(&(c, l, _)) = self.by_param.get(lead) else {
            return Ok(None);
        };
        let cache = &self.caches[c];
        let layer = &cache.shape.layers[l];
        let mut origins = [0u32; 4];
        for (k, param) in planes.iter().enumerate() {
            let Some(param) = param else {
                continue;
            };
            let Some(&(pc, pl, pk)) = self.by_param.get(param) else {
                return Err(Fault::Unbound {
                    what: format!(
                        "routed plane param {param}, read beside a streamed bank and not \
                         streamed with it"
                    ),
                });
            };
            if (pc, pl) != (c, l) {
                return Err(Fault::Unbound {
                    what: format!("routed plane param {param}, streamed in another layer's atom"),
                });
            }
            origins[k] = u32::try_from(layer.planes[pk].origin / 4).unwrap_or(u32::MAX);
        }
        let count = planes[0].is_some() && planes[0] == Some(layer.planes[0].param);
        let part = self.part(planes, pairs);
        if cache.stages(l) {
            let apart = part.as_ref().map(|_| (*lead, pass));
            let key: StageKey = (
                routes.buf,
                routes.rows,
                routes.width,
                c,
                l,
                at.0,
                at.1,
                apart,
            );
            if read.borrow().last != Some(key) {
                let cut = self.stage(
                    handles,
                    host,
                    host_planes,
                    (c, l),
                    routes,
                    (stages, part.clone().map(|part| (part, pass))),
                )?;
                let mut read = read.borrow_mut();
                read.last = Some(key);
                read.cuts.push(cut);
            }
        }
        let bind = |buffer: &B::Buffer, len: u64| -> Result<Tensor> {
            let handle = handles.bind(buffer, 0, len.max(4))?;
            Ok(Tensor::new(
                handle,
                u32::try_from(len.max(4) / 4).unwrap_or(u32::MAX),
                1,
                Dtype::U32,
            ))
        };
        let atoms = u64::from(cache.shape.count.max(1)) * 4;
        let stage = match (&cache.apart[l], &cache.stage) {
            (Apart::Host(copy), _) => copy,
            (Apart::None, Some(stage)) => stage,
            _ => &self.spare,
        };
        let stage = bind(stage, stage.bytes())?;
        let words = |bytes: u64| u32::try_from(bytes / 4).unwrap_or(u32::MAX);
        let (pool, unit) = match &cache.apart[l] {
            Apart::Device { bufs, per } => {
                let mut bound = crate::kernels_slang::Segments::one(
                    crate::kernels_slang::ABSENT,
                    words(u64::from(*per) * layer.atom_bytes()),
                );
                for (at, buffer) in bufs.iter().enumerate() {
                    bound.bufs[at] = bind(buffer, buffer.bytes())?.buf;
                }
                (bound, layer.atom_bytes())
            }
            _ => (pool, cache.unit),
        };
        let routes = match (&part, &cache.masked) {
            (Some(_), Some(masked)) => {
                let bytes = u64::from(routes.rows) * u64::from(routes.width) * 4;
                Tensor {
                    buf: handles.bind(masked, 0, bytes.max(4))?,
                    ..routes
                }
            }
            _ => routes,
        };
        let seat = match (&part, &cache.apart[l]) {
            (Some(part), _) => part.bytes,
            (None, Apart::Host(_)) => layer.atom_bytes(),
            (None, _) => cache.shape.slot_bytes,
        };
        let table = ExpertTable {
            units: bind(&cache.units, atoms)?,
            staged: bind(&cache.staged, atoms)?,
            stage,
            hits: bind(&cache.hits, atoms)?,
            pool,
            unit_words: words(unit),
            atom_words: words(seat),
            atom_first: layer.first,
            origins,
            count,
        };
        Ok(Some((table, routes)))
    }

    /// Lands the frame so far, reads `routes` back and stages each expert
    /// of layer `at` (cache, layer) they name that no slot holds, a seat
    /// each. The step's [`Cut`], for a replay to repeat.
    fn stage(
        &self,
        handles: &Handles<B>,
        host: &HostTier<B>,
        host_planes: &BTreeMap<usize, &HostPlane>,
        at: (usize, usize),
        routes: Tensor,
        (stages, part): (bool, Option<(Part, u32)>),
    ) -> Result<Cut<B>> {
        // A walk that runs nothing cuts the segment alone: neither waits for
        // the device nor stages, the step its replay repeats.
        let cut_only: fn(&B::Frame) -> Result<()> = if stages {
            B::Frame::flush_settled
        } else {
            B::Frame::flush
        };
        B::with_frame(cut_only)
            .ok_or_else(|| Fault::Residency("no frame is recording on this thread".into()))??;
        let binding = handles.get(routes.buf).ok_or_else(|| Fault::Unbound {
            what: format!("handle {}, the routes of a staged layer", routes.buf),
        })?;
        let cut = Cut {
            cache: at.0,
            layer: at.1,
            routes: binding.clone(),
            bytes: u64::from(routes.rows) * u64::from(routes.width) * 4,
            part,
        };
        // Where the step reads is the frame's as its commands are, so a
        // recording of it serves every fire that stages there; the bytes it
        // reads are the fire's, kept with its fill.
        let what = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let buffer = crate::backend::Buffer::slab_id(binding.buffer());
            let part = cut.part.as_ref().map(|(part, pass)| (&part.planes, *pass));
            (cut.cache, cut.layer, buffer, binding.offset(), part).hash(&mut h);
            h.finish()
        };
        B::with_frame(|frame| frame.note_stage(what));
        drop(binding);
        if stages {
            self.stage_cut(host, host_planes, &cut)?;
        }
        Ok(cut)
    }

    /// The host step of `cut`: reads its routes and stages each expert of
    /// its layer they name that no slot holds. Every fire that reads the
    /// stage has landed (the caller flushed, or waited on the segment
    /// before).
    pub fn stage_cut(
        &self,
        host: &HostTier<B>,
        host_planes: &BTreeMap<usize, &HostPlane>,
        cut: &Cut<B>,
    ) -> Result<()> {
        let cache = self.caches.get(cut.cache).ok_or_else(|| Fault::Unbound {
            what: format!("expert shape {} of a recorded stage", cut.cache),
        })?;
        let layer = cache
            .shape
            .layers
            .get(cut.layer)
            .ok_or_else(|| Fault::Unbound {
                what: format!("layer {} of a recorded stage", cut.layer),
            })?;
        let stage = cache.stage.as_ref().ok_or_else(|| Fault::Unbound {
            what: "the stage of an expert shape not wholly resident".into(),
        })?;
        let raw = cut.routes.read(cut.bytes)?;
        let named = |word: &[u8; 4]| {
            u32::try_from(i32::from_le_bytes(*word))
                .ok()
                .filter(|&e| e < layer.experts)
        };
        let missed = |e: u32| cache.slots[(layer.first + e) as usize] == NOT_HELD;
        let mut seated: BTreeMap<u32, u32> = BTreeMap::new();
        for e in raw
            .as_chunks::<4>()
            .0
            .iter()
            .filter_map(named)
            .filter(|&e| missed(e))
        {
            let next = u32::try_from(seated.len()).unwrap_or(u32::MAX);
            seated.entry(e).or_insert(next);
        }
        let (seats, passes) = match &cut.part {
            Some((part, _)) => (part.seats, part.passes()),
            None => (cache.shape.seats, 1),
        };
        if seated.len() as u64 > u64::from(seats) * u64::from(passes) {
            return Err(Fault::Ceiling {
                what: "experts one layer of a fire stages",
                need: seated.len() as u64,
                have: u64::from(seats) * u64::from(passes),
            });
        }
        // Nothing missed: no kernel reads the stage, which stays as it was.
        if seated.is_empty() && cut.part.is_none() {
            return Ok(());
        }
        if let (Some((_, pass)), Some(masked)) = (&cut.part, &cache.masked) {
            // The first pass runs the experts a slot holds too.
            let mine = |e: u32| seated.get(&e).map_or(0, |seat| seat / seats) == *pass;
            let mut routes = raw.clone();
            for word in routes.as_chunks_mut::<4>().0 {
                if !named(word).is_some_and(mine) {
                    *word = (-1i32).to_le_bytes();
                }
            }
            masked.write_shared(0, &routes)?;
            seated.retain(|_, seat| *seat / seats == *pass);
            for seat in seated.values_mut() {
                *seat %= seats;
            }
        }
        let of: Vec<&Plane> = match &cut.part {
            Some((part, _)) => part.planes.iter().map(|&k| &layer.planes[k]).collect(),
            None => layer.planes.iter().collect(),
        };
        let mut pieces = Vec::new();
        for plane in &of {
            if let Some(plane) = host_planes.get(&plane.param) {
                for &e in seated.keys() {
                    plane.locate(u64::from(e)..u64::from(e) + 1, &mut pieces)?;
                }
            }
        }
        host.map().missed(&pieces)?;
        let mut entries = vec![0xffu8; layer.experts as usize * 4];
        for (&e, &seat) in &seated {
            entries[e as usize * 4..e as usize * 4 + 4].copy_from_slice(&seat.to_le_bytes());
        }
        let seated: Vec<(u32, u32)> = seated.into_iter().collect();
        // Where a seat lies in the stage, and the bytes of an atom it holds.
        let (at, seat) = match &cut.part {
            Some((part, _)) => (part.from, part.bytes),
            None => (0, cache.shape.slot_bytes),
        };
        let atom = |e: u32, put: &mut dyn FnMut(u64, &[u8]) -> Result<()>| {
            Self::pieces(&of, at, u64::from(e), host, host_planes, put)
        };
        Self::copy_seats(atom, at, seat, &seated, stage, 1)?;
        cache
            .staged
            .write_shared(u64::from(layer.first) * 4, &entries)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{ExpertShape, streamed};
    use poem::Platform;
    use poem_compiler::{Budget, Budgets};

    /// A fire stages each expert its routes name that no slot holds, a seat
    /// each of one host buffer that every routed kernel binds whole. GLM-5.4
    /// (256 experts a layer, 75 MB each) and dots3.note seated every expert of
    /// their widest layer, 18 GiB and 11.25 GiB in one buffer, past what one
    /// binding holds on any card: 4 GiB under Vulkan, 2 GiB under wgpu. A
    /// layer's staged experts lie in one binding, by the sizes alone.
    #[test]
    fn a_layers_staged_experts_lie_in_one_binding() {
        use poem::Dtype::{Bf16, U4g64};
        for (spelling, weight) in [
            ("glm5(size=v5p4)", Bf16),
            ("dots3_note(size=prev)", Bf16),
            ("deepseek3(size=v3)", U4g64),
        ] {
            let deploy = poem_compiler::catalog::one_rank(weight, Bf16);
            for (platform, binding) in [(Platform::Vulkan, 4u64 << 30), (Platform::Wgpu, 2 << 30)] {
                let name = format!("{spelling}-{deploy}");
                let trace = poem_compiler::catalog::deployment(&name)
                    .unwrap_or_else(|| panic!("`{name}` spells no deployment"))
                    .trace(platform);
                let budgets = Budgets::of(Budget::default());
                let recipe = crate::chunks::recipe(&trace, &budgets, 16, 4096, binding, None)
                    .unwrap_or_else(|why| panic!("{name}'s chunk recipe: {why}"));
                let shapes = ExpertShape::of(
                    &trace,
                    &recipe,
                    &streamed(&trace),
                    crate::store::rows::WEIGHTS,
                    budgets.tokens.max_tokens,
                    binding,
                )
                .unwrap_or_else(|why| panic!("{name}'s expert shapes: {why}"));
                assert!(!shapes.is_empty(), "{name} streams a routed bank");
                for shape in &shapes {
                    let stage = u64::from(shape.seats) * shape.slot_bytes;
                    assert!(
                        stage <= binding,
                        "{name} on {platform:?}: `{}` stages {} seats of {} bytes, {stage} \
                         bytes, past the {binding} one binding holds",
                        shape.name,
                        shape.seats,
                        shape.slot_bytes
                    );
                }
            }
        }
    }
}
