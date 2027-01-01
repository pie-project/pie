use std::collections::BTreeMap;
use std::path::Path;

use crate::kernels_slang::Tensor;
use checkpoint::contract::ModelContract;
use checkpoint::error::Error as LoadError;
use checkpoint::executor::{Execution, sink::TensorSink};
use checkpoint::file::read::parse_metadata;
use checkpoint::file::zt;
use checkpoint::plan::{LoadPlan, StorageInstr, StorageTarget, compile, compile_streaming};
use checkpoint::types::{ScaleForm, TensorId};
use engine::load::Tiers;
use poem_ir::{Dtype, Trace};

use crate::backend::{Buffer as _, Context as _, GpuApi, Memory};
use crate::error::{Fault, Result};
use crate::experts::{Gathered, HostPlane, HostTier, Layout, Mapping, Plan, Tier, identity_runs};
use crate::handles::Handles;
use crate::run::{WeightRow, WeightTable};
use crate::weight_store::Store;

pub const ALIGN: u64 = 256;

/// The page a plane of at least its size starts on: what lies before a
/// plane does not then move where its reads fall across the device's large
/// pages. On an L40S a decode's gemvs read their planes up to 3% slower
/// from a start off it than from one on it.
const PLANE_PAGE: u64 = 64 << 10;

/// The bytes a plane of `bytes` takes in the weight store, as the budget
/// counts it and as [`lay_plane`] lays it: its bytes to the binding
/// alignment, and for a plane of at least a page the most its start moves
/// to land on one.
#[must_use]
pub fn plane_reservation(bytes: u64) -> u64 {
    let aligned = bytes.next_multiple_of(ALIGN);
    if bytes >= PLANE_PAGE {
        aligned + PLANE_PAGE - ALIGN
    } else {
        aligned
    }
}

/// Each of `trace`'s planes' [`plane_reservation`]: what its weights take
/// of the device where the load holds them there.
pub fn plane_reservations(trace: &Trace) -> Result<Vec<u64>> {
    Ok(plane_bytes(trace)?
        .into_iter()
        .map(plane_reservation)
        .collect())
}

/// What `trace`'s weights take of the device: every plane but those of the
/// params `streamed`, which stay on the host, every plane the load derives
/// from them past sizing ([`derived_bytes`]), and the seats of `adapters`.
pub fn held_bytes(trace: &Trace, streamed: &[usize], adapters: &engine::Adapters) -> Result<u64> {
    let planes = plane_reservations(trace)?;
    let held = (planes.iter().enumerate()).filter(|(at, _)| !streamed.contains(at));
    let held: u64 = held.map(|(_, bytes)| *bytes).sum();
    Ok(held
        .saturating_add(derived_bytes(trace))
        .saturating_add(adapter_bytes(trace, seats_of(adapters))))
}

/// The seats each bank of a load of `adapters` lays: one for each it serves,
/// and those programs bring theirs to, whether any come.
fn seats_of(adapters: &engine::Adapters) -> u32 {
    let served = u32::try_from(adapters.served.len()).unwrap_or(u32::MAX);
    served.saturating_add(match adapters.brought {
        true => BROUGHT_ADAPTERS,
        false => 0,
    })
}

/// The bytes of `seats` adapters at every bank of `trace`: 0 where it has none.
fn adapter_bytes(trace: &Trace, seats: u32) -> u64 {
    (trace.banks.iter())
        .filter(|bank| bank.kind == poem_ir::BankKind::Adapter)
        .map(|bank| bank_seats(bank, seats).3)
        .fold(0, u64::saturating_add)
}

/// The rows, the columns and the bytes of one adapter's plane of `bank`, a
/// plane of one axis a row, and the bytes of `seats` of them.
fn bank_seats(bank: &poem_ir::BankDecl, seats: u32) -> (u64, u64, u64, u64) {
    let elem = poem_compiler::arena::elem_bytes(bank.dtype).unwrap_or(0);
    let (rows, cols) = match bank.shape.as_slice() {
        [dim] => (1, *dim),
        [lead @ .., cols] => (lead.iter().product::<u64>(), *cols),
        [] => (0, 0),
    };
    let slot = rows.saturating_mul(cols).saturating_mul(elem);
    let bytes = u64::from(seats).saturating_mul(slot);
    (rows, cols, slot, bytes.max(4).next_multiple_of(4))
}

/// A plane of `bytes` laid at `cursor` (on the binding alignment): where its
/// reservation begins, where the plane starts within it and the
/// reservation's bytes; `cursor` moves past it.
fn lay_plane(cursor: &mut u64, bytes: u64) -> (u64, u64, u64) {
    let at = *cursor;
    let start = if bytes >= PLANE_PAGE {
        at.next_multiple_of(PLANE_PAGE)
    } else {
        at
    };
    let reserved = plane_reservation(bytes);
    *cursor += reserved;
    (at, start, reserved)
}

#[derive(Debug, Clone, Copy)]
pub struct AdapterPlane<'a> {
    pub bank: &'a str,

    pub bytes: &'a [u8],
}

/// The adapters programs bring that lie on the device at once, beside those a
/// load serves.
pub const BROUGHT_ADAPTERS: u32 = 64;

#[derive(Debug, Clone, Copy)]
struct Bank {
    /// Dedicated buffer index in `Weights::adapter_bufs` (for `Def::Bank`), or
    /// `None` when backed by `Weights::store`.
    buf_idx: Option<usize>,
    offset: u64,

    adapters: u32,

    slot: u64,
    rows: u64,
    cols: u64,
    elem: u64,
}

pub use poem_exec::adapter::BankSeat;

fn banks(_trace: &Trace, _places: &[Place]) -> BTreeMap<String, Bank> {
    BTreeMap::new()
}

#[derive(Debug)]
pub struct Weights<B: GpuApi> {
    store: Store<B>,

    host: Option<HostTier<B>>,

    layout: Layout,

    rows: Option<Gathered<B>>,
    table: WeightTable,

    banks: BTreeMap<String, Bank>,
    /// Dedicated device buffers backing `Trace::banks` (`Def::Bank(Adapter)`).
    adapter_bufs: Vec<B::Buffer>,

    decoded: Vec<B::Buffer>,

    /// The host bytes of the tables and routed banks the weight cache
    /// streams (the runtime's to place, not this load's own tier).
    cached_bytes: u64,

    hashes: NgramHashes<B>,
}

/// The hash constants of every n-gram id gather (`gather.ngram_ids`), one
/// run of u64 a distinct key, written at load: model bytes, kept apart
/// from any fire's buffer, which a re-carve may lay anew.
#[derive(Debug)]
pub struct NgramHashes<B: GpuApi> {
    plane: Option<B::Buffer>,
    held: Vec<(Box<[u64]>, u64)>,
}

impl<B: GpuApi> NgramHashes<B> {
    pub fn write(device: &B::Context, trace: &Trace) -> Result<NgramHashes<B>> {
        use crate::kernels_slang::gather::ngram;
        use poem_ir::{Gather, Operation};
        let mut held: Vec<(Box<[u64]>, u64)> = Vec::new();
        let mut at = 0u64;
        for node in &trace.nodes {
            let Operation::Gather(Gather::NgramIds {
                mults,
                primes,
                offsets,
                ..
            }) = &node.op
            else {
                continue;
            };
            let key: Box<[u64]> = ngram::hash_constants(mults, primes, offsets).into();
            if key.is_empty() || held.iter().any(|(seen, _)| *seen == key) {
                continue;
            }
            let start = at.next_multiple_of(ALIGN);
            at = start + 8 * key.len() as u64;
            held.push((key, start));
        }
        if held.is_empty() {
            return Ok(NgramHashes { plane: None, held });
        }
        let mut plane = B::Buffer::zeroed(device, at, crate::books::owners::NGRAM_HASHES)?;
        for (key, start) in &held {
            let bytes: Vec<u8> = key.iter().flat_map(|v| v.to_ne_bytes()).collect();
            plane.write(*start, &bytes)?;
        }
        Ok(NgramHashes {
            plane: Some(plane),
            held,
        })
    }

    /// The constants of the gather stating `mults`, `primes`, `offsets`.
    pub fn bind(
        &self,
        handles: &Handles<B>,
        mults: &[u64],
        primes: &[u64],
        offsets: &[u64],
    ) -> Option<Result<Tensor>> {
        let want = crate::kernels_slang::gather::ngram::hash_constants(mults, primes, offsets);
        let (key, start) = self.held.iter().find(|(key, _)| **key == *want)?;
        let plane = self.plane.as_ref()?;
        let bytes = 8 * key.len() as u64;
        Some(handles.bind(plane, *start, bytes).map(|buf| {
            Tensor::new(
                buf,
                1,
                u32::try_from(key.len()).unwrap_or(u32::MAX),
                Dtype::U64,
            )
        }))
    }
}

impl<B: GpuApi> Weights<B> {
    #[allow(clippy::too_many_arguments)]
    pub fn resident(
        device: &B::Context,
        handles: &Handles<B>,
        trace: &Trace,
        contract: &ModelContract,
        path: &Path,
        device_cap: u64,
        max_tokens: u32,
        streamed: &[usize],
        adapters: &engine::Adapters,
    ) -> Result<Weights<B>> {
        readable_plane_orders(trace)?;

        let (metadata, snapshot) = if path.is_dir() {
            (parse_metadata(path)?, path)
        } else {
            (zt::parse(path)?, path.parent().unwrap_or(Path::new(".")))
        };

        let target = StorageTarget::for_backend(B::STORAGE, 0, 1);
        let landing = compile(&metadata, contract, target.clone())?;

        let index: BTreeMap<&str, usize> = trace
            .params
            .iter()
            .enumerate()
            .map(|(at, param)| (param.name.as_str(), at))
            .collect();

        let pairings = pairings(&landing, &index)?;

        let reserved = plane_reservations(trace)?;
        let mut planes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (name, pairing) in &pairings {
            let at = index[name];
            let mut rows = vec![pairing.scales];
            rows.extend(pairing.biases);
            planes.insert(at, rows);
        }
        let plan = Plan::of(trace)?;

        let layout = plan.tiers(&reserved, &planes, streamed, device_cap)?;
        let places = places(trace, &layout)?;

        let cuts = cuts(trace, &places, &pairings, device.max_buffer())?;
        let spans = |tier: Tier| -> Vec<(u64, u64)> {
            (places.iter().zip(&cuts))
                .filter(|(p, _)| p.tier == tier)
                .flat_map(|(p, &cut)| spans_of(p, cut))
                .collect()
        };
        let mut store = Store::with(
            device,
            &spans(Tier::Device),
            device.max_buffer(),
            Memory::Device,
        )?;

        let streaming = compile_streaming(&metadata, contract, target.clone())?;

        // The weight cache's host copy of each plane off the device (a
        // token-id table's rows, a routed bank's experts): where the
        // checkpoint holds it, in place in its file (a `.zt` artifact's, or
        // a snapshot directory's shard), mapped. The budget decides where
        // the cache seats them (`Shell::preseat_weights`).
        let tables = crate::store::rows::streamed(trace);
        let mut gathered: Vec<usize> = plan.gathered();
        for at in plan.gathered() {
            if let Some(pairing) = pairings.get(trace.params[at].name.as_str()) {
                gathered.push(pairing.scales);
                gathered.extend(pairing.biases);
            }
        }
        let kind = |at: usize| {
            if tables.contains(&at) {
                "token-id table"
            } else if gathered.contains(&at) {
                "hashed table"
            } else {
                "routed expert bank"
            }
        };
        let mut host_planes: BTreeMap<usize, HostPlane> = BTreeMap::new();
        for (at, place) in places.iter().enumerate() {
            if place.tier != Tier::Host {
                continue;
            }
            let name = trace.params[at].name.as_str();
            let runs = identity_runs(&streaming, name, place.bytes).map_err(|why| {
                let instead = if checkpoint::file::serve::is_artifact(path) {
                    "No kernel here reads the form this artifact stores it in: serve a release \
                     whose form one does"
                } else {
                    "Import the model to a `.zt` artifact (`ztensor import`), which lays it as \
                     the trace reads it"
                };
                Fault::Residency(format!(
                    "`{name}` ({}) has its host copy read from the checkpoint as it lies, \
                     and {} does not hold it so: {why}. {instead}",
                    kind(at),
                    path.display()
                ))
            })?;
            let per = crate::experts::row_bytes(place.dtype, place.width);
            host_planes.insert(at, HostPlane::new(runs, place.bytes, per, place.rows));
        }
        let host_map = if layout.streams() {
            let files: std::collections::BTreeSet<u32> = host_planes
                .values()
                .flat_map(|plane| plane.runs().iter().map(|run| run.file))
                .collect();
            let mut held = [0u64; 3];
            for (&at, plane) in &host_planes {
                let of = if tables.contains(&at) {
                    0
                } else if gathered.contains(&at) {
                    1
                } else {
                    2
                };
                held[of] += plane.bytes;
            }
            tracing::info!(
                token_id_table_mib = held[0] >> 20,
                hashed_table_mib = held[1] >> 20,
                routed_bank_mib = held[2] >> 20,
                dense_device_mib = layout.tiers.device >> 20,
                files = files.len(),
                "the weight cache's planes keep their host copy in the checkpoint, read in \
                 place from its mapped files, each block checked against its digest at the first \
                 read; the budget decides which the pool seats"
            );
            if held[1] > 0 {
                tracing::info!(
                    hashed_table_mib = held[1] >> 20,
                    "a hashed table stays on the host: each fire waits \
                     there for the ids it hashes and the rows they name"
                );
            }
            let map = Mapping::open(snapshot, &streaming.files, &files)?;
            for (_, plane) in host_planes.iter().filter(|(at, _)| gathered.contains(at)) {
                map.scattered(plane);
            }
            Some(map)
        } else {
            None
        };

        let landed = if B::LANDS {
            // The device planes land; a host plane is the checkpoint's own
            // bytes where it lies (`identity_runs` covers it whole, copied
            // through), so the load reads none of it.
            let lands = if host_planes.is_empty() {
                None
            } else {
                let mut device_only = contract.clone();
                device_only.tensors.retain(|tensor| {
                    index
                        .get(tensor.name.as_str())
                        .is_none_or(|at| !host_planes.contains_key(at))
                });
                Some(compile_streaming(&metadata, &device_only, target)?)
            };
            let mut sink = Landing {
                store: &mut store,
                device,
                staged: 0,
                landing: None,
                places: &places,
                index: &index,
                landed: vec![false; places.len()],
            };
            Execution::new(lands.as_ref().unwrap_or(&streaming), snapshot)
                .streaming()
                .sink(&mut sink)
                .run()?;
            sink.settle()?;
            // Each plane's host copy was freed as it landed; the pages go
            // back before the pool and its spans are reserved beside them.
            engine::memory::return_freed_heap();
            let mut landed = sink.landed;
            for &at in host_planes.keys() {
                landed[at] = true;
            }
            landed
        } else {
            published(&streaming, &index, places.len())?
        };

        let mut phantom: BTreeMap<usize, u32> = BTreeMap::new();
        let host = match host_map {
            Some(map) => {
                let order: Vec<usize> = host_planes.keys().copied().collect();
                let planes = (host_planes.into_iter())
                    .map(|(at, plane)| (trace.params[at].name.as_str(), plane))
                    .collect();
                let (tier, minted) = HostTier::new(device, handles, map, planes)?;
                phantom.extend(order.into_iter().zip(minted));
                Some(tier)
            }
            None => None,
        };

        let mut weight_table = Vec::with_capacity(places.len());
        let mut pieces = Vec::with_capacity(places.len());
        for (at, place) in places.iter().enumerate() {
            if !landed[at] {
                return Err(Fault::Param {
                    name: trace.params[at].name.clone(),
                    why: "is a plan param the load contract never published",
                });
            }
            // `at`'s rows from `first`, or all of them: a cut plane's handle
            // binds its first piece, its readers each piece's own.
            let dense = |at: usize, run: Option<(u32, u32)>| -> Result<Tensor> {
                let place = &places[at];
                let row = place.bytes / u64::from(place.rows.max(1));
                let (first, rows) = run.unwrap_or((0, place.rows));
                let bytes = match run.or(cuts[at].map(|per| (0, per))) {
                    Some((_, rows)) => u64::from(rows) * row,
                    None => place.bytes,
                };
                let handle = match place.tier {
                    Tier::Device => {
                        store.bind(handles, place.offset + u64::from(first) * row, bytes)?
                    }
                    Tier::Host => *phantom.get(&at).ok_or(Fault::Ceiling {
                        what: "bytes of the host tier",
                        need: place.bytes,
                        have: 0,
                    })?,
                };
                Ok(Tensor::new(handle, rows, place.width, place.dtype))
            };
            let pairing = pairings.get(trace.params[at].name.as_str());
            let held = |run: Option<(u32, u32)>| -> Result<WeightRow> {
                Ok(match pairing {
                    Some(pairing) => WeightRow::Planes(crate::kernels_slang::Bank {
                        codes: dense(at, run)?,
                        scales: dense(pairing.scales, run)?,
                        biases: pairing.biases.map(|b| dense(b, run)).transpose()?,
                        group: pairing.group,
                        bits: pairing.bits,
                    }),
                    None => WeightRow::Dense(dense(at, run)?),
                })
            };
            weight_table.push(Some(held(None)?));
            // (a bank's scales and biases are cut with it, and read through it)
            pieces.push(match cuts[at] {
                Some(per) => (0..place.rows)
                    .step_by(per as usize)
                    .map(|first| Ok((first, held(Some((first, per.min(place.rows - first))))?)))
                    .collect::<Result<Vec<_>>>()?,
                None => Vec::new(),
            });
        }

        let mut gathered_widest = [0u64; 3];
        for at in plan.gathered() {
            if places[at].tier != Tier::Host {
                continue;
            }
            let row = |place: &Place| crate::experts::row_bytes(place.dtype, place.width);
            match pairings.get(trace.params[at].name.as_str()) {
                Some(pairing) => {
                    gathered_widest[0] = gathered_widest[0].max(row(&places[at]));
                    gathered_widest[1] = gathered_widest[1].max(row(&places[pairing.scales]));
                    if let Some(b) = pairing.biases {
                        gathered_widest[2] = gathered_widest[2].max(row(&places[b]));
                    }
                }

                None => gathered_widest[0] = gathered_widest[0].max(row(&places[at])),
            }
        }
        let demand = plan.gathered_demand(max_tokens);
        let rows = Gathered::reserve(device, handles, gathered_widest, demand)?;
        // (a rung's room is reckoned before its weights are laid)
        debug_assert_eq!(
            rows.as_ref().map_or(0, Gathered::device_bytes),
            crate::experts::seats_room(
                plan.gathered_widest(trace, |at| places[at].tier == Tier::Host),
                demand
            )[0],
            "the seats of the gathered tables the host keeps, as a rung's room reckons them"
        );
        let seats = seats_of(adapters);
        let mut adapter_bufs = Vec::new();
        let mut adapter_tensors = vec![None; trace.banks.len()];
        let mut bank_map = if trace.banks.is_empty() {
            banks(trace, &places)
        } else {
            BTreeMap::new()
        };
        for (idx, bank) in trace.banks.iter().enumerate() {
            if bank.kind != poem_ir::BankKind::Adapter {
                continue;
            }
            let elem = poem_compiler::arena::elem_bytes(bank.dtype).unwrap_or(0);
            let (rows, cols, slot, total) = bank_seats(bank, seats);
            let buf = B::Buffer::zeroed(device, total, crate::books::owners::ADAPTERS)?;
            let handle = handles.bind(&buf, 0, total)?;
            let buf_idx = adapter_bufs.len();
            adapter_bufs.push(buf);
            adapter_tensors[idx] = Some(Tensor::new(
                handle,
                u32::try_from(rows).unwrap_or(u32::MAX),
                u32::try_from(cols).unwrap_or(u32::MAX),
                bank.dtype,
            ));
            bank_map.insert(
                bank.name.clone(),
                Bank {
                    buf_idx: Some(buf_idx),
                    offset: 0,
                    adapters: seats,
                    slot,
                    rows,
                    cols,
                    elem,
                },
            );
        }
        debug_assert_eq!(
            adapter_bufs.iter().map(B::Buffer::bytes).sum::<u64>(),
            adapter_bytes(trace, seats),
            "the seats of the adapters, as the room beside the weights reckons them"
        );
        Ok(Weights {
            store,
            host,
            layout,
            rows,
            table: WeightTable(weight_table, pieces, adapter_tensors, seats),
            banks: bank_map,
            adapter_bufs,
            decoded: Vec::new(),
            // (a gathered table is no plane of the cache's: a fire waits on
            // the host for its rows)
            cached_bytes: (streamed.iter())
                .filter(|at| !gathered.contains(at))
                .map(|&at| reserved[at])
                .sum(),
            hashes: NgramHashes::write(device, trace)?,
        })
    }

    #[must_use]
    pub fn hashes(&self) -> &NgramHashes<B> {
        &self.hashes
    }

    #[must_use]
    pub fn gathered(&self) -> Option<&Gathered<B>> {
        self.rows.as_ref()
    }

    pub fn register_adapter(&mut self, id: u32, planes: &[AdapterPlane<'_>]) -> Result<()> {
        for plane in planes {
            let bank = self.banks.get(plane.bank).ok_or_else(|| Fault::Adapter {
                bank: plane.bank.to_string(),
                why: "not a bank this plan declares; a bank is a weight the model text \
                      marked `registered`, and this plan marked none by that name"
                    .to_string(),
            })?;
            if id >= bank.adapters {
                return Err(Fault::Adapter {
                    bank: plane.bank.to_string(),
                    why: format!(
                        "seats {} adapters while this registration is id {id}; capacity \
                         is a shape the model text declared, so the fix is the model \
                         text and not a retry",
                        bank.adapters
                    ),
                });
            }
            if plane.bytes.len() as u64 != bank.slot {
                return Err(Fault::Adapter {
                    bank: plane.bank.to_string(),
                    why: format!(
                        "seats {} bytes per adapter while this plane carries {}; a plane \
                         is one whole slot, zero-padded by the caller past its own rank",
                        bank.slot,
                        plane.bytes.len()
                    ),
                });
            }
        }
        for plane in planes {
            let bank = self.banks[plane.bank];
            if let Some(buf_idx) = bank.buf_idx {
                let at = u64::from(id) * bank.slot;
                self.adapter_bufs[buf_idx].write(at, plane.bytes)?;
            } else {
                let at = bank.offset + u64::from(id) * bank.slot;
                self.store.zero_span(at, bank.slot)?;
                self.store.write(at, plane.bytes)?;
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn banks(&self) -> Vec<(&str, u32, u64)> {
        self.banks
            .iter()
            .map(|(name, bank)| (name.as_str(), bank.adapters, bank.slot))
            .collect()
    }

    #[must_use]
    pub fn bank_seats(&self) -> Vec<BankSeat> {
        self.banks
            .iter()
            .map(|(name, bank)| BankSeat {
                name: name.clone(),
                adapters: bank.adapters,
                slot: bank.slot,
                rows: bank.rows,
                cols: bank.cols,
                elem: bank.elem,
            })
            .collect()
    }

    #[must_use]
    pub fn adapter_seats(&self) -> u32 {
        self.banks
            .values()
            .map(|bank| bank.adapters)
            .min()
            .unwrap_or(0)
    }

    #[must_use]
    pub fn tiers(&self) -> Tiers {
        self.layout.tiers
    }

    #[must_use]
    /// Whether this load streams weights by a tier of its own: planes on
    /// the host besides the weight cache's.
    pub fn streams(&self) -> bool {
        self.layout.tiers.host > self.cached_bytes
    }

    #[must_use]
    pub fn table(&self) -> &WeightTable {
        &self.table
    }

    pub fn decode_absorbed(
        &mut self,
        device: &B::Context,
        handles: &Handles<B>,
        trace: &Trace,
    ) -> Result<()> {
        let mut wanted = crate::decoded::absorbed_weights(trace);
        wanted.extend(crate::decoded::lane_axis_weights(trace));
        for at in wanted {
            let Some(Some(WeightRow::Planes(bank))) = self.table.0.get(at).copied() else {
                continue;
            };
            let param = &trace.params[at];
            let (n, k) = match param.shape.as_slice() {
                [n, k] => (*n as usize, *k as usize),
                _ => {
                    return Err(Fault::Param {
                        name: param.name.clone(),
                        why: "is not a two-axis plane, the only shape decoded at load",
                    });
                }
            };
            let bits = bank.bits as usize;
            let group = bank.group as usize;
            let codes = handles.read(bank.codes.buf, (n * k * bits / 8) as u64)?;
            let scales = handles.read(bank.scales.buf, (n * k / group * 2) as u64)?;
            let biases = bank
                .biases
                .map(|b| handles.read(b.buf, (n * k / group * 2) as u64))
                .transpose()?;
            let plane = crate::decoded::decode_affine(
                &codes,
                &scales,
                biases.as_deref(),
                n,
                k,
                group,
                bits,
            )
            .map_err(|why| Fault::Device {
                call: "decode_absorbed",
                why: format!("{}: {why}", param.name),
            })?;
            let mut buffer =
                B::Buffer::zeroed(device, plane.len() as u64, crate::books::owners::DERIVED)?;
            buffer.write(0, &plane)?;
            let handle = handles.bind(&buffer, 0, plane.len() as u64)?;
            self.table.0[at] = Some(WeightRow::Dense(Tensor::new(
                handle,
                u32::try_from(n).unwrap_or(u32::MAX),
                u32::try_from(k).unwrap_or(u32::MAX),
                Dtype::Bf16,
            )));
            self.decoded.push(buffer);
        }
        Ok(())
    }

    pub fn relabel_conv_weights(
        &mut self,
        device: &B::Context,
        handles: &Handles<B>,
        trace: &Trace,
    ) -> Result<()> {
        for (at, param) in trace.params.iter().enumerate() {
            let poem_ir::ParamLayout::ConvTapsMajor { c_in, taps } = param.layout else {
                continue;
            };
            let Some(Some(WeightRow::Dense(plane))) = self.table.0.get(at).copied() else {
                return Err(Fault::Param {
                    name: param.name.clone(),
                    why: "is a convolution weight that did not land as one dense plane",
                });
            };
            if plane.dtype != Dtype::Bf16 {
                return Err(Fault::Param {
                    name: param.name.clone(),
                    why: "is a convolution weight this plane relabels only in bf16",
                });
            }
            let pitch = (c_in as usize).saturating_mul(taps as usize);
            if pitch == 0 || plane.width as usize != pitch {
                return Err(Fault::Param {
                    name: param.name.clone(),
                    why: "is a convolution weight whose row is not `c_in * taps` wide",
                });
            }
            let rows = plane.rows as usize;
            let bytes = handles.read(plane.buf, (rows * pitch * 2) as u64)?;
            let mut relabelled = vec![0u8; bytes.len()];
            for n in 0..rows {
                let row = n * pitch;
                for tap in 0..taps as usize {
                    for c in 0..c_in as usize {
                        let from = (row + c * taps as usize + tap) * 2;
                        let into = (row + tap * c_in as usize + c) * 2;
                        relabelled[into..into + 2].copy_from_slice(&bytes[from..from + 2]);
                    }
                }
            }
            let mut buffer = B::Buffer::zeroed(
                device,
                relabelled.len() as u64,
                crate::books::owners::DERIVED,
            )?;
            buffer.write(0, &relabelled)?;
            let handle = handles.bind(&buffer, 0, relabelled.len() as u64)?;
            self.table.0[at] = Some(WeightRow::Dense(Tensor::new(
                handle,
                plane.rows,
                plane.width,
                Dtype::Bf16,
            )));
            self.decoded.push(buffer);
        }
        Ok(())
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.store.bytes()
            + self.decoded.iter().map(B::Buffer::bytes).sum::<u64>()
            + self.rows.as_ref().map_or(0, Gathered::device_bytes)
    }

    #[must_use]
    pub fn host_bytes(&self) -> u64 {
        self.host.as_ref().map_or(0, HostTier::bytes)
    }

    #[must_use]
    pub fn host(&self) -> Option<&HostTier<B>> {
        self.host.as_ref()
    }

    /// The host planes of the params `streams` names (the weight cache's
    /// tables and routed banks), by param.
    #[must_use]
    pub fn cached_planes(&self, streams: impl Fn(usize) -> bool) -> BTreeMap<usize, &HostPlane> {
        let Some(host) = self.host.as_ref() else {
            return BTreeMap::new();
        };
        self.table
            .0
            .iter()
            .enumerate()
            .filter(|(at, _)| streams(*at))
            .filter_map(|(at, row)| match row {
                Some(WeightRow::Dense(plane)) => host.plane(plane.buf).map(|p| (at, p)),
                Some(WeightRow::Planes(bank)) => host.plane(bank.codes.buf).map(|p| (at, p)),
                None => None,
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct Pairing {
    scales: usize,

    biases: Option<usize>,
    group: u32,
    bits: u32,
}

/// Why no kernel here reads codes whose scales pair with them as `form`
/// states; `None` where one does.
fn unread(form: ScaleForm) -> Option<&'static str> {
    Some(match form {
        ScaleForm::RawE8M0 | ScaleForm::Bf16AffineFactors => return None,
        ScaleForm::F32Factors => {
            "wants its scales expanded to f32 factors, and every quantized \
             point this shell stamps reads them in the width they are stored"
        }
        ScaleForm::E4m3TensorScaled => {
            "is an NVFP4 bank (e4m3 scales under per-row tensor scales), and \
             no point this shell stamps reads one; it serves on cuda"
        }
        ScaleForm::F32Tensor => {
            "is an e4m3 table under one f32 scale, and no point this shell \
             stamps reads one; it serves on cuda"
        }
        ScaleForm::F16Gains => {
            "is an i4g32 or i8g32 bank (offset-binary codes under f16 gains), \
             and no point this shell stamps reads one; it serves on cuda, rocm \
             and the host"
        }
    })
}

fn pairings<'a>(
    landing: &'a LoadPlan,
    index: &BTreeMap<&str, usize>,
) -> Result<BTreeMap<&'a str, Pairing>> {
    let named: BTreeMap<u32, &str> = landing
        .tensors
        .iter()
        .map(|decl| (decl.id.0, decl.name.as_str()))
        .collect();
    let mut out = BTreeMap::new();
    for attachment in &landing.attachments {
        let Some(of) = named.get(&attachment.tensor.0) else {
            continue;
        };

        if !index.contains_key(of) {
            continue;
        }
        let name = of;
        let row = |id: TensorId, what: &'static str| -> Result<usize> {
            named
                .get(&id.0)
                .and_then(|plane| index.get(plane))
                .copied()
                .ok_or_else(|| Fault::Param {
                    name: (*name).to_string(),
                    why: what,
                })
        };
        if let Some(why) = unread(attachment.scale_form) {
            return Err(Fault::Param {
                name: (*name).to_string(),
                why,
            });
        }
        let bits = match attachment.scale_form {
            ScaleForm::RawE8M0 => 4,
            ScaleForm::Bf16AffineFactors => match landing.affine_point_of(name) {
                Some((_, bits)) => bits,
                None => {
                    return Err(Fault::Param {
                        name: (*name).to_string(),
                        why: "carries affine scale factors and no quantized encoding for \
                              them to be factors OF; the point a kernel is selected at is \
                              the tensor's own `QuantSpec`, and this one has none",
                    });
                }
            },
            form => unreachable!("{form:?} is refused above"),
        };
        let biases = match (attachment.scale_form, attachment.zero_point_tensor) {
            (_, Some(id)) => Some(row(
                id,
                "is an affine bank whose zero points this plan does not publish as a \
                 param of their own",
            )?),
            (ScaleForm::Bf16AffineFactors, None) => {
                return Err(Fault::Param {
                    name: (*name).to_string(),
                    why: "is an affine bank whose scales are half of its dequantization, \
                          and this plan names no zero points for the other half; a \
                          contract states them with `TensorContract::offsetting`",
                });
            }
            (_, None) => None,
        };
        out.insert(
            *name,
            Pairing {
                scales: row(
                    attachment.scale_tensor,
                    "is a quantized weight whose scales this plan does not publish as a \
                     param of their own",
                )?,
                biases,
                group: attachment.group_size,
                bits,
            },
        );
    }
    Ok(out)
}

pub fn readable_plane_orders(trace: &Trace) -> Result<()> {
    match trace
        .params
        .iter()
        .find(|param| param.dtype == Dtype::U4g64tiled)
    {
        None => Ok(()),
        Some(param) => Err(Fault::Param {
            name: param.name.clone(),
            why: "is declared U4g64tiled — MLX affine codes in m16n8k16 fragment order, which \
                  this shell has no reader for: its qmm and qmv arms index an affine bank \
                  row-major and would answer nonsense off a relaid plane. The order is \
                  `kernels_cuda::linear::tiled`'s, and a model text reaches it only by asking \
                  for it: `poem::place` resolves a placed dtype against the platform the \
                  declaration is read for, and this platform's answer is the canonical \
                  row-major sibling. So either this plane came out of an artifact converted \
                  FOR the cuda shell — convert it again on this box, or serve it there — or a \
                  text stated the order outright, in which case it is the text that has to ask",
        }),
    }
}

#[derive(Debug, Clone, Copy)]
struct Place {
    tier: Tier,
    /// Where the plane's reservation begins in its tier.
    at: u64,
    /// Where the plane starts, within its reservation.
    offset: u64,

    bytes: u64,

    reserved: u64,
    rows: u32,
    width: u32,
    dtype: Dtype,
}

/// The bytes of the planes a load derives on the device once its weights
/// land, past sizing: each quantized plane [`Weights::decode_absorbed`]
/// decodes to bf16 (an absorbed one, or one an f32 activation multiplies),
/// and each convolution weight [`Weights::relabel_conv_weights`] lays again
/// taps-major in bf16. The room a load sizes its pool from leaves them out.
#[must_use]
pub fn derived_bytes(trace: &Trace) -> u64 {
    let mut decoded = crate::decoded::absorbed_weights(trace);
    decoded.extend(crate::decoded::lane_axis_weights(trace));
    let bf16 = |param: &poem_ir::Param| {
        let (rows, width) = rectangle(&param.shape);
        rows.saturating_mul(width).saturating_mul(2)
    };
    let decodes: u64 = decoded
        .into_iter()
        .filter_map(|at| trace.params.get(at))
        .filter(|param| {
            matches!(
                param.dtype,
                Dtype::U4g64
                    | Dtype::U4g32
                    | Dtype::U4g64tiled
                    | Dtype::U2g32
                    | Dtype::U2g64
                    | Dtype::U2g128
                    | Dtype::U8g64
            )
        })
        .map(bf16)
        .sum();
    let relabels: u64 = trace
        .params
        .iter()
        .filter(|param| matches!(param.layout, poem_ir::ParamLayout::ConvTapsMajor { .. }))
        .map(bf16)
        .sum();
    decodes.saturating_add(relabels)
}

pub fn plane_bytes(trace: &Trace) -> Result<Vec<u64>> {
    trace.params.iter().map(param_bytes).collect()
}

fn param_bytes(param: &poem_ir::Param) -> Result<u64> {
    let (rows, width) = rectangle(&param.shape);
    let codes = rows.saturating_mul(width);
    Ok(match param.dtype {
        Dtype::Mxfp4 | Dtype::U8g64 => codes,
        Dtype::U4g64 | Dtype::U4g32 | Dtype::U4g64tiled => codes.div_ceil(2),
        Dtype::U2g32 | Dtype::U2g64 | Dtype::U2g128 => codes.div_ceil(4),
        other => {
            let element = poem_compiler::arena::elem_bytes(other).ok_or_else(|| Fault::Param {
                name: param.name.clone(),
                why: "is declared in a packed storage element that has no element size",
            })?;
            codes.saturating_mul(element)
        }
    })
}

/// The rows a piece of each param's planes holds where one of them outgrows
/// one binding of `ceiling` bytes, by param (none where all bind whole): a
/// multiple of 256, as every view starts on a 256-byte boundary, and few
/// enough that each piece, its plane's padding beside it, lies in one
/// reservation. A plane laid other than row by row is left whole; one an op
/// reads that takes no pieces is refused by its name, as that op would read
/// its first piece alone.
fn cuts(
    trace: &Trace,
    places: &[Place],
    pairings: &BTreeMap<&str, Pairing>,
    ceiling: u64,
) -> Result<Vec<Option<u32>>> {
    const STEP: u64 = 256;
    let mut out = vec![None; places.len()];
    // (a bank's scales and biases are cut with its codes, below)
    let beside: std::collections::BTreeSet<usize> = (pairings.values())
        .flat_map(|pairing| std::iter::once(pairing.scales).chain(pairing.biases))
        .collect();
    for (at, param) in trace.params.iter().enumerate() {
        if beside.contains(&at) {
            continue;
        }
        let pairing = pairings.get(param.name.as_str());
        let planes: Vec<usize> = match pairing {
            Some(pairing) => [Some(at), Some(pairing.scales), pairing.biases]
                .into_iter()
                .flatten()
                .collect(),
            None => vec![at],
        };
        let rows = u64::from(places[at].rows);
        let held = || planes.iter().map(|&q| &places[q]);
        if rows == 0
            || held().all(|p| p.bytes <= ceiling)
            || held().any(|p| {
                p.tier != Tier::Device
                    || u64::from(p.rows) != rows
                    || p.bytes % rows != 0
                    || p.dtype == Dtype::U4g64tiled
            })
        {
            continue;
        }
        if let Some(op) = read_whole(trace, at) {
            let widest = held().map(|p| p.bytes).max().unwrap_or(0);
            return Err(Fault::Residency(format!(
                "`{}` takes {widest} bytes in one plane, and this device binds at most {ceiling} \
                 at once: `{op}` reads it whole (a token table's gather and an output head alone \
                 read a plane in pieces here)",
                param.name
            )));
        }
        let most = held()
            .map(|p| ceiling.saturating_sub(p.reserved - p.bytes) / (p.bytes / rows).max(1))
            .min()
            .unwrap_or(0)
            / STEP
            * STEP;
        if most == 0 {
            continue;
        }
        let per = rows.div_ceil(rows.div_ceil(most)).next_multiple_of(STEP);
        for q in planes {
            out[q] = u32::try_from(per.min(most)).ok();
        }
    }
    Ok(out)
}

/// The first op that reads param `at` other than a run of its rows at a time
/// (`Run::row_pieces`): any but a token table's gather and an output head.
fn read_whole(trace: &Trace, at: usize) -> Option<&'static str> {
    use poem_ir::{Def, Gather, Linear, Operands as _, Operation};
    let is = |id: poem_ir::ValueId| matches!(trace.values[id.0 as usize].def, Def::Weight(w) if w as usize == at);
    let mut ids = Vec::new();
    let whole = trace.nodes.iter().find(|node| {
        ids.clear();
        node.op.inputs(&mut ids);
        let read = ids.iter().filter(|&&id| is(id)).count();
        let by_rows = read == 1
            && match &node.op {
                Operation::Gather(Gather::Embed {
                    table,
                    weights: None,
                    scales: None,
                    concat: false,
                    ..
                }) => is(*table),
                Operation::Linear(Linear::Matmul {
                    w,
                    quant: None,
                    logits: true,
                    ..
                }) => is(*w),
                _ => false,
            };
        read > 0 && !by_rows
    });
    whole.map(|node| node.op.name())
}

/// Where the store may part `place`, cut `per` rows a piece: its
/// reservation's spans, one a piece.
fn spans_of(place: &Place, per: Option<u32>) -> Vec<(u64, u64)> {
    let end = place.at + place.reserved;
    let mut starts = vec![place.at];
    if let Some(per) = per {
        let row = place.bytes / u64::from(place.rows);
        starts.extend(
            (per..place.rows)
                .step_by(per as usize)
                .map(|first| place.offset + u64::from(first) * row),
        );
    }
    (starts.iter().enumerate())
        .map(|(i, &at)| (at, starts.get(i + 1).copied().unwrap_or(end) - at))
        .collect()
}

fn rectangle(shape: &[u64]) -> (u64, u64) {
    match shape.split_first() {
        Some((rows, rest)) => (*rows, rest.iter().product()),
        None => (1, 1),
    }
}

fn places(trace: &Trace, layout: &Layout) -> Result<Vec<Place>> {
    let bytes = plane_bytes(trace)?;
    let mut out = Vec::with_capacity(trace.params.len());
    let mut cursors = [0u64; 2];
    for (index, param) in trace.params.iter().enumerate() {
        let (rows, width) = rectangle(&param.shape);
        let full = bytes[index];
        let tier = layout.tier[index];
        let (at, offset, reserved) = lay_plane(&mut cursors[usize::from(tier == Tier::Host)], full);
        out.push(Place {
            tier,
            at,
            offset,
            bytes: full,
            reserved,
            rows: u32::try_from(rows).unwrap_or(u32::MAX),
            width: u32::try_from(width).unwrap_or(u32::MAX),
            dtype: param.dtype,
        });
    }
    Ok(out)
}

/// The most bytes of planes staged and not landed: half of it on the device
/// while the host writes the other. A plane past it is staged alone.
const STAGED: u64 = 64 << 20;

struct Landing<'a, B: GpuApi> {
    store: &'a mut Store<B>,
    /// Where the landings' writes are settled, [`STAGED`] of them at most: a
    /// queue that stages a write until a submission carries it holds the
    /// whole model staged otherwise, beside the planes it lands in (wgpu).
    device: &'a B::Context,
    /// The bytes written and not submitted.
    staged: u64,
    /// The submission that lands the ones before them, and their bytes.
    landing: Option<(B::Pending, u64)>,
    places: &'a [Place],
    index: &'a BTreeMap<&'a str, usize>,
    landed: Vec<bool>,
}

/// The planes `plan` publishes, each the one its scheduled `Finalize` names,
/// as an execution of it lands them; a name the plan does not hold is
/// refused in the words a landing refuses it.
fn published(plan: &LoadPlan, index: &BTreeMap<&str, usize>, planes: usize) -> Result<Vec<bool>> {
    let mut landed = vec![false; planes];
    let scheduled: std::collections::HashSet<_> = plan.schedule.iter().collect();
    for instr in &plan.instrs {
        let StorageInstr::Finalize { id, name, .. } = instr else {
            continue;
        };
        if !scheduled.contains(id) {
            continue;
        }
        let at = *index.get(name.as_str()).ok_or_else(|| {
            Fault::Load(LoadError::Contract(format!(
                "the load contract publishes `{name}`, which this plan does not \
                 name — the two were not written from each other"
            )))
        })?;
        landed[at] = true;
    }
    Ok(landed)
}

impl<B: GpuApi> Landing<'_, B> {
    /// What was submitted lands, and its staging goes.
    fn landed(&mut self) -> Result<()> {
        match self.landing.take() {
            Some((pending, _)) => crate::backend::Pending::wait(&pending),
            None => Ok(()),
        }
    }

    /// What is staged is submitted, once what was before it landed.
    fn submit(&mut self) -> Result<()> {
        self.landed()?;
        let pending = crate::backend::Frame::commit_async(self.device.frame()?, None)?;
        self.landing = Some((pending, std::mem::take(&mut self.staged)));
        Ok(())
    }

    fn settle(&mut self) -> Result<()> {
        self.submit()?;
        self.landed()
    }

    /// Lands what leaves no room to stage `bytes` more.
    fn room(&mut self, bytes: u64) -> Result<()> {
        let landing = self.landing.as_ref().map_or(0, |(_, bytes)| *bytes);
        if landing + self.staged + bytes > STAGED {
            self.landed()?;
        }
        if self.staged > 0 && self.staged + bytes > STAGED {
            self.settle()?;
        }
        Ok(())
    }
}

impl<B: GpuApi> TensorSink for Landing<'_, B> {
    fn publish(&mut self, name: &str, bytes: &[u8]) -> std::result::Result<(), LoadError> {
        let at = *self.index.get(name).ok_or_else(|| {
            LoadError::Contract(format!(
                "the load contract publishes `{name}`, which this plan does not \
                 name — the two were not written from each other"
            ))
        })?;
        let place = self.places[at];
        if bytes.len() as u64 != place.bytes {
            return Err(LoadError::Contract(format!(
                "`{name}` lands {} bytes and the plan declares {} — a plane read \
                 at the wrong width is a model that computes",
                bytes.len(),
                place.bytes
            )));
        }
        if place.tier != Tier::Device {
            return Err(LoadError::Internal(format!(
                "`{name}` lands, and the load keeps it on the host tier, read in place"
            )));
        }
        let refused = |fault: Fault| LoadError::Internal(fault.to_string());
        self.room(place.bytes).map_err(refused)?;
        self.store.write(place.offset, bytes).map_err(refused)?;
        self.staged += place.bytes;
        if self.staged >= STAGED / 2 {
            self.submit().map_err(refused)?;
        }
        self.landed[at] = true;
        Ok(())
    }
}

#[cfg(test)]
mod plane_tests {
    use super::{ALIGN, PLANE_PAGE, lay_plane, plane_reservation};

    /// The bytes the budget counts for a run of planes are the bytes the
    /// store lays them in, each plane within its own reservation, a plane
    /// of a page or more starting on one.
    #[test]
    fn the_counted_plane_bytes_are_the_laid_ones() {
        let sizes = [
            1,
            ALIGN - 1,
            ALIGN,
            PLANE_PAGE - 1,
            PLANE_PAGE,
            PLANE_PAGE + 1,
            3,
            (3 << 20) + 17,
            2 * PLANE_PAGE + ALIGN,
            100,
        ];
        let mut cursor = 0u64;
        let mut end = 0u64;
        for &bytes in &sizes {
            let (at, start, reserved) = lay_plane(&mut cursor, bytes);
            assert_eq!(at, end, "reservations pack");
            assert_eq!(reserved, plane_reservation(bytes));
            assert!(start >= at && start + bytes <= at + reserved);
            assert_eq!(at % ALIGN, 0);
            if bytes >= PLANE_PAGE {
                assert_eq!(start % PLANE_PAGE, 0);
            }
            end = at + reserved;
        }
        assert_eq!(cursor, end);
        assert_eq!(
            cursor,
            sizes.iter().map(|&b| plane_reservation(b)).sum::<u64>()
        );
    }

    /// A bank whose scales outgrow one binding too is cut at the same rows in
    /// every plane, whatever rows its scales alone would be cut at.
    #[test]
    fn a_banks_planes_are_cut_at_the_same_rows() {
        use std::collections::BTreeMap;

        use poem::ops::{elemwise, gather};
        use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};

        use super::{Pairing, cuts, places};

        const ROWS: u32 = 320_001_536;
        struct Table;
        impl ForwardHybrid for Table {
            fn states(&self) -> StateRows {
                StateRows::new()
            }

            fn forward(&self, inputs: Input) {
                let table = Weight::sym("table", [u64::from(ROWS), 160], Dtype::U4g32);
                let x = gather::embed(&inputs.tokens(), &table, ROWS);
                poem::output("x", &elemwise::cast(&x, Dtype::F32), None);
            }
        }
        let trace = poem::trace_hybrid("table", &Table, Platform::Wgpu);
        let at = |name: &str| {
            (trace.params.iter().position(|param| param.name == name))
                .unwrap_or_else(|| panic!("no plane `{name}`"))
        };
        let planes = ["table", "table.scales", "table.biases"].map(at);
        let bytes = super::plane_bytes(&trace).expect("each plane has a size");
        let places = places(&trace, &crate::experts::Layout::resident(&bytes)).expect("laid");
        let pairing = Pairing {
            scales: planes[1],
            biases: Some(planes[2]),
            group: 32,
            bits: 4,
        };
        let ceiling = (2 << 30) - 4;
        assert!(planes.iter().all(|&plane| bytes[plane] > ceiling));
        let cuts = cuts(
            &trace,
            &places,
            &BTreeMap::from([("table", pairing)]),
            ceiling,
        )
        .expect("its gather reads it in pieces");
        assert_eq!(planes.map(|plane| cuts[plane]), [Some(26_667_008); 3]);
    }
}
#[cfg(test)]
mod stored_tests {
    use checkpoint::types::ScaleForm;
    use poem::import::paired;
    use poem::{Dtype, Platform};

    /// Whether a product here, dense or `routed`, multiplies codes stored at
    /// `read` by bf16 rows.
    fn multiplied(read: Dtype, routed: bool) -> bool {
        use crate::kernels_slang::linear::{moe::select, qmm};
        let group = match read.repr() {
            dtype::Fmt::Q {
                g: dtype::Group::N(group),
                ..
            } => *group,
            _ => return false,
        };
        let bits = u32::try_from(read.bits()).expect("a code's bits");
        match paired(read) {
            Some(ScaleForm::Bf16AffineFactors) if routed => select::AFFINE.contains(&(group, bits)),
            Some(ScaleForm::Bf16AffineFactors) => qmm::stamped(group, bits),
            Some(ScaleForm::RawE8M0) => routed && (group, bits) == (32, 4),
            _ => false,
        }
    }

    /// A stored format `Platform::reads_stored` says these engines read is
    /// one their load takes and a product of theirs multiplies, dense or
    /// routed.
    #[test]
    fn a_format_said_to_be_read_is_one_a_load_takes() {
        for platform in [Platform::Vulkan, Platform::Wgpu] {
            let every = Dtype::ALL.into_iter().filter(|d| !d.placed());
            for (stored, axes) in every.flat_map(|d| [(d, 2), (d, 3)]) {
                let Some(read) = platform.reads_stored(stored, axes) else {
                    continue;
                };
                let packed = paired(stored).is_some()
                    || stored.gguf_block().is_some()
                    || stored.fp8_blocks().is_some();
                if !packed {
                    continue;
                }
                let refused = paired(read).and_then(super::unread);
                assert_eq!(refused, None, "{platform:?} {stored:?} of {axes} axes");
                assert!(
                    multiplied(read, axes == 3),
                    "{platform:?} has no product of {stored:?} of {axes} axes"
                );
                let param = poem_ir::Param {
                    name: "w".into(),
                    shape: vec![256; axes],
                    shard: poem_ir::Split::Replicated,
                    dtype: read,
                    layout: poem_ir::ParamLayout::Natural,
                    placement: poem_ir::ParamPlacement::Device,
                    experts: None,
                    format: None,
                };
                super::param_bytes(&param)
                    .unwrap_or_else(|why| panic!("{platform:?} {stored:?}: {why}"));
            }
        }
    }

    /// A packed table `Platform::gathers_stored` says these engines' row
    /// gather reads binds as an affine bank, codes beside bf16 scales and
    /// biases, at a group and width the gather is instantiated at.
    #[test]
    fn a_table_said_to_be_gathered_binds_as_the_bank_the_gather_decodes() {
        for platform in [Platform::Vulkan, Platform::Wgpu] {
            let packed = Dtype::ALL
                .into_iter()
                .filter(|d| !d.placed() && d.elem().is_none());
            for read in packed.filter(|d| platform.gathers_stored(*d)) {
                assert!(
                    matches!(paired(read), Some(ScaleForm::Bf16AffineFactors)),
                    "{platform:?} {read:?} binds as {:?}",
                    paired(read)
                );
                let group = match read.repr() {
                    dtype::Fmt::Q {
                        g: dtype::Group::N(group),
                        ..
                    } => *group,
                    other => panic!("{read:?} is {other:?}"),
                };
                assert!(
                    [32, 64, 128].contains(&group) && [2, 4, 8].contains(&read.bits()),
                    "{platform:?} {read:?}: no gather at group {group}, {} bits",
                    read.bits()
                );
            }
        }
    }
}
