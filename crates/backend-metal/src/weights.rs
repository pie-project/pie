use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;

use crate::kernels_metal::Tensor;
use checkpoint::contract::{ModelContract, TensorContract};
use checkpoint::error::Error as LoadError;
use checkpoint::executor::{Execution, sink::TensorSink};
use checkpoint::file::Metadata;
use checkpoint::file::read::parse_metadata;
use checkpoint::file::serve;
use checkpoint::file::serve::{Artifact, FirstReads, Reads};
use checkpoint::file::zt;
use checkpoint::overwrite::{Held, Overwrite};
use checkpoint::plan::{StorageTarget, compile_streaming};
use checkpoint::types::{BackendKind, ScaleForm};
use poem_ir::{Dtype, Trace};

use crate::device::{Buffer, Context, Handles};
use crate::error::{Fault, Result};
use crate::experts::Plan;
use crate::mapping::{self, Mapping};
use crate::run::{WeightRow, WeightTable};
use crate::weight_store::Store;

pub(crate) const ALIGN: u64 = 256;

#[derive(Debug, Clone, Copy)]
pub struct AdapterPlane<'a> {
    pub bank: &'a str,
    pub bytes: &'a [u8],
}

/// The adapter ids a bank's address table holds: one a landed adapter
/// (an item of `Adapter` slots) at a time.
pub const ADAPTER_IDS: u32 = 256;

#[derive(Debug)]
pub struct Weights {
    /// The tensor-parallel share this load landed, `(rank, world)`: a reload
    /// lands the same share.
    partition: (u32, u32),
    store: Store,
    mapped: Vec<Buffer>,
    table: WeightTable,
    banks: BTreeMap<String, Bank>,
    /// The registered banks' region of the pool's tables run: the zero
    /// plane and each bank's address table, laid once the pool is
    /// ([`Weights::lay_banks`]).
    bank_region: Option<crate::inputs::Region>,
    /// The zero plane's GPU address: what an id no adapter holds reads.
    zero_plane: u64,
    /// The adapters the load serves for its life.
    served: Served,
    /// Weights the load derives from the stored ones, each with what it is
    /// (a ledger line of its own): fixed weights outside the pool.
    decoded: Vec<(&'static str, Buffer)>,
    /// The tables the weight cache streams by their rows, each in an
    /// allocation of its own where the load lands them (the cold road), so
    /// a held set can give them back (`store::streamed`).
    hosted: BTreeMap<usize, Buffer>,
    /// Of `hosted`, the tables a warm held load reads out of the serving
    /// file through windows of their own (no other window spans them): the
    /// mapping and each one's offset in it, so a pool slot is filled from
    /// the file without touching the mapping's pages.
    filed: BTreeMap<usize, (std::sync::Arc<Mapping>, u64, u64)>,
    /// The file `filed` is read from, until its weights are checked against
    /// its digests ([`Weights::check_filed`]).
    unchecked: Option<Artifact>,
    /// Of `filed`, the tensor-parallel rank's shares of planes the file
    /// stores whole that lie in no one run of it: each is read only into
    /// the weight cache's slots, an entry's runs at a time
    /// (`store::streamed::Plane::share`), and never through a window.
    shares: BTreeMap<usize, crate::store::streamed::Share>,
    /// Of `filed`, the windows past the first of a weight read in place
    /// through more than one (`Weights::open_filed`).
    pieces: BTreeMap<usize, Vec<Buffer>>,
    /// The bytes a window over a weight read in place spans at most, where
    /// the plan states fewer than the device binds (`Plan::window_ceiling`).
    window_ceiling: Option<u64>,
    places: Vec<Place>,
}

/// The adapters a load serves for its life: their ids are the first.
#[derive(Debug, Default)]
struct Served {
    ids: u32,
    /// Their planes, in one buffer kept resident.
    buffer: Option<Buffer>,
    /// Where each lies in it: its bank, its adapter's id and its GPU address.
    planes: Vec<(String, u32, u64)>,
}

#[derive(Debug, Clone, Copy)]
struct Bank {
    /// Index in `Trace::banks` (`Def::Bank(idx)`), declared via `adapter_weight`.
    bank_idx: usize,
    /// Where its address table lies in the tables region: one GPU address
    /// an adapter id ([`ADAPTER_IDS`]), what the correction reads through.
    table_at: u64,
    adapters: u32,
    slot: u64,
    rows: u64,
    cols: u64,
    elem: u64,
    dtype: Dtype,
}

pub use poem_exec::adapter::BankSeat;

fn banks(trace: &Trace, _places: &[Place]) -> BTreeMap<String, Bank> {
    trace
        .banks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.kind == poem_ir::BankKind::Adapter)
        .map(|(idx, bank)| {
            let elem = poem_compiler::arena::elem_bytes(bank.dtype).unwrap_or(0);
            let (rows, cols) = match bank.shape.as_slice() {
                [dim] => (1, *dim),
                [r, c] => (*r, *c),
                [lead @ .., c] => (lead.iter().copied().product::<u64>(), *c),
                [] => (0, 0),
            };
            let slot = rows.saturating_mul(cols).saturating_mul(elem);
            (
                bank.name.clone(),
                Bank {
                    bank_idx: idx,
                    table_at: 0,
                    adapters: ADAPTER_IDS,
                    slot,
                    rows,
                    cols,
                    elem,
                    dtype: bank.dtype,
                },
            )
        })
        .collect()
}

impl Weights {
    pub fn resident(
        device: &Context,
        handles: &Handles,
        trace: &Trace,
        contract: &ModelContract,
        path: &Path,
        plan: &Plan,
    ) -> Result<Weights> {
        readable_plane_orders(trace)?;

        let (metadata, snapshot) = if path.is_dir() {
            (parse_metadata(path)?, path)
        } else {
            (zt::parse(path)?, path.parent().unwrap_or(Path::new(".")))
        };

        // A tensor-parallel rank lands its share of each cut weight.
        let (rank, world) = plan.partition();
        let target = StorageTarget::for_backend(BackendKind::Metal, rank, world);
        // Every plane is published as it lands, so the walk holds none past
        // its last use: what the plan's transforms keep live (a bank's
        // widening, one at a time), never a host image of the whole model.
        let landing = compile_streaming(&metadata, contract, target.clone())?;

        let places = places(trace)?;
        let index = index_of(trace);
        let pairings = pairings(trace, &index)?;
        // A warm load keeps each streamable weight out of the mapped
        // windows, read out of the serving file through a window of its own
        // that only a miss opens: a held set seats it in the pool, a
        // streaming one reads a few atoms of it at a time.
        let apart: std::collections::BTreeSet<usize> = if !plan.whole_weights() {
            crate::store::streamed::streamed(trace)
                .into_iter()
                .collect()
        } else {
            std::collections::BTreeSet::new()
        };

        match warm(
            device,
            handles,
            trace,
            contract,
            &metadata,
            snapshot,
            target.clone(),
            path,
            &places,
            &pairings,
            &apart,
        ) {
            Ok(mut weights) => {
                weights.window_ceiling = plan.window_ceiling();
                return Ok(weights);
            }
            Err(Unwarmed::Refused(fault)) => return Err(fault),
            Err(Unwarmed::Cold(None)) => {}
            Err(Unwarmed::Cold(Some(why))) => {
                let held = std::fs::metadata(path).map(|it| it.len()).unwrap_or(0);
                tracing::warn!(
                    "backend-metal: {} loads cold — {why}.\n\
                     backend-metal: that road reads all {:.2} GiB of it through the executor; \
                     the warm arm would have read no weight byte at all.",
                    path.display(),
                    held as f64 / (1u64 << 30) as f64,
                );
            }
        }

        // The row-streamed tables land in allocations of their own, out of
        // the store, which packs the other planes as before.
        let own: std::collections::BTreeSet<usize> = crate::store::streamed::streamed(trace)
            .into_iter()
            .collect();
        let places = {
            let mut packed = places;
            let mut at = 0u64;
            for (index, place) in packed.iter_mut().enumerate() {
                place.offset = at;
                if own.contains(&index) {
                    place.reserved = 0;
                }
                at += place.reserved;
            }
            packed
        };
        let mut hosted = BTreeMap::new();
        for &index in &own {
            hosted.insert(index, Buffer::zeroed(device, places[index].full)?);
        }
        let spans: Vec<(u64, u64)> = places.iter().map(|p| (p.offset, p.reserved)).collect();
        let mut store = Store::zeroed(device, &spans, device.max_buffer())?;

        let mut sink = Landing {
            store: &mut store,
            hosted: &mut hosted,
            places: &places,
            index: &index,
            landed: vec![false; places.len()],
        };
        Execution::new(&landing, snapshot)
            .streaming()
            .sink(&mut sink)
            .run()?;
        let landed = sink.landed;

        if let Some(at) = landed.iter().position(|landed| !landed) {
            return Err(Fault::Param {
                name: trace.params[at].name.clone(),
                why: "is a plan param the load contract never published",
            });
        }
        let weight_table = table_rows(trace, &pairings, |index: usize| -> Result<Tensor> {
            let place = &places[index];
            let handle = match hosted.get(&index) {
                Some(own) => handles.bind(own, 0, place.bytes)?,
                None => store.bind(handles, place.offset, place.bytes)?,
            };
            Ok(Tensor::new(handle, place.rows, place.width, place.dtype))
        })?;
        Ok(Weights {
            partition: (rank, world),
            store,
            mapped: Vec::new(),
            table: WeightTable(weight_table, Vec::new(), vec![None; trace.banks.len()]),
            banks: banks(trace, &places),
            bank_region: None,
            zero_plane: 0,
            served: Served::default(),
            decoded: Vec::new(),
            hosted,
            filed: BTreeMap::new(),
            unchecked: None,
            shares: BTreeMap::new(),
            pieces: BTreeMap::new(),
            window_ceiling: None,
            places,
        })
    }

    #[must_use]
    pub fn warm(&self) -> bool {
        !self.mapped.is_empty()
    }

    #[must_use]
    pub fn windows(&self) -> usize {
        self.mapped.len()
    }

    /// The tables run's bytes the registered banks take: one zero plane
    /// (what an id no adapter holds reads) and each bank's address table,
    /// each on the arena's boundary. The model text's seat count is no
    /// capacity: adapters land in `Adapter` slots.
    #[must_use]
    pub fn bank_bytes(&self) -> u64 {
        if self.banks.is_empty() {
            return 0;
        }
        crate::arena::room(self.widest_bank_plane())
            + self.banks.len() as u64 * crate::arena::room(u64::from(ADAPTER_IDS) * 8)
    }

    /// Mints each registered bank's handle, a row of no bytes until
    /// [`Weights::lay_banks`] points it at the bank's table: minted before
    /// the load seals its handles, it outlives every fire's rewind.
    pub fn mint_banks(&mut self, device: &Context, handles: &Handles) -> Result<()> {
        if self.banks.is_empty() {
            return Ok(());
        }
        let unlaid = Buffer::zeroed(device, 0)?;
        for bank in self.banks.values() {
            let idx = bank.bank_idx;
            if self.table.2.len() <= idx {
                self.table.2.resize(idx + 1, None);
            }
            self.table.2[idx] = Some(Tensor::new(
                handles.bind(&unlaid, 0, 0)?,
                u32::try_from(bank.rows).unwrap_or(u32::MAX),
                u32::try_from(bank.cols).unwrap_or(u32::MAX),
                bank.dtype,
            ));
        }
        Ok(())
    }

    /// Lands the planes of `adapters`, served for the load's life, in one
    /// buffer kept resident: kernels reach it through the banks' tables alone
    /// ([`Weights::lay_banks`]).
    pub fn serve_adapters(
        &mut self,
        device: &Context,
        adapters: &[engine::AdapterRegistration],
    ) -> Result<()> {
        let count = u32::try_from(adapters.len()).unwrap_or(u32::MAX);
        if count > ADAPTER_IDS {
            return Err(Fault::Ceiling {
                what: "adapter ids a bank's table holds",
                need: u64::from(count),
                have: u64::from(ADAPTER_IDS),
            });
        }
        self.served.ids = count;
        let bytes = served_bytes(adapters);
        if bytes == 0 {
            return Ok(());
        }
        let mut buffer = Buffer::zeroed(device, bytes)?;
        let mut at = 0;
        for adapter in adapters {
            for plane in &adapter.planes {
                let refused = |why: String| Fault::Adapter {
                    bank: plane.bank.clone(),
                    why,
                };
                let bank = (self.banks.get(&plane.bank))
                    .ok_or_else(|| refused("not a bank this plan declares".to_string()))?;
                if plane.bytes.len() as u64 != bank.slot {
                    return Err(refused(format!(
                        "adapter {}'s plane is {} bytes, and the bank's {}",
                        adapter.id,
                        plane.bytes.len(),
                        bank.slot
                    )));
                }
                buffer.write(at, &plane.bytes)?;
                let address = buffer.address_at(at).ok_or_else(|| Fault::Unbound {
                    what: "a GPU address for the adapters the load serves".to_string(),
                })?;
                (self.served.planes).push((plane.bank.clone(), adapter.id, address));
                at += (plane.bytes.len() as u64).next_multiple_of(ALIGN);
            }
        }
        device.hold_resident([buffer.slab()], true)?;
        self.served.buffer = Some(buffer);
        Ok(())
    }

    /// The adapters the load serves for its life: ids `0..` are theirs, those
    /// past them the adapters' programs bring.
    #[must_use]
    pub fn served_ids(&self) -> u32 {
        self.served.ids
    }

    /// Lays the zero plane and each bank's address table in one region
    /// `table` hands out of the pool's tables run, every id pointing at the
    /// zero plane, and points each bank's handle at its table.
    pub fn lay_banks(
        &mut self,
        handles: &Handles,
        table: impl FnOnce(u64) -> Result<crate::inputs::Region>,
    ) -> Result<()> {
        if self.banks.is_empty() {
            return Ok(());
        }
        let mut region = table(self.bank_bytes())?;
        let zero = region
            .view()
            .address_at(region.at(0))
            .ok_or_else(|| Fault::Unbound {
                what: "a GPU address for the banks' zero plane".to_string(),
            })?;
        let mut table_at = crate::arena::room(self.widest_bank_plane());
        let mut entries: Vec<(u64, u64)> = Vec::new();
        for bank in self.banks.values_mut() {
            let idx = bank.bank_idx;
            let Some(Some(minted)) = self.table.2.get(idx).copied() else {
                return Err(Fault::Unbound {
                    what: format!("bank {idx}'s handle, which the load did not mint"),
                });
            };
            handles.rebind_at(minted.buf, region.view(), region.at(table_at))?;
            bank.table_at = table_at;
            for id in 0..u64::from(ADAPTER_IDS) {
                entries.push((table_at + id * 8, zero));
            }
            table_at += crate::arena::room(u64::from(ADAPTER_IDS) * 8);
        }
        for (name, id, address) in &self.served.planes {
            entries.push((self.banks[name].table_at + u64::from(*id) * 8, *address));
        }
        for (at, address) in entries {
            region.write(at, &address.to_le_bytes())?;
        }
        self.zero_plane = zero;
        self.bank_region = Some(region);
        Ok(())
    }

    /// Points adapter id `id` of bank `name` at `address` (where that
    /// adapter's plane of the bank lies), or at the zero plane (`None`):
    /// what the correction reads from the next fire on.
    pub fn point(&mut self, name: &str, id: u32, address: Option<u64>) -> Result<()> {
        if id >= ADAPTER_IDS {
            return Err(Fault::Ceiling {
                what: "adapter ids a bank's table holds",
                need: u64::from(id) + 1,
                have: u64::from(ADAPTER_IDS),
            });
        }
        let bank = self.banks.get(name).ok_or_else(|| Fault::Adapter {
            bank: name.to_string(),
            why: "not a bank this plan declares".to_string(),
        })?;
        let at = bank.table_at + u64::from(id) * 8;
        let address = address.unwrap_or(self.zero_plane);
        let region = self.bank_region.as_mut().ok_or_else(|| Fault::Unbound {
            what: "the registered banks' tables, laid at the load".to_string(),
        })?;
        region.write(at, &address.to_le_bytes())
    }

    /// The widest plane of a registered bank: an `Adapter` slot's bytes.
    #[must_use]
    pub fn widest_bank_plane(&self) -> u64 {
        self.banks.values().map(|bank| bank.slot).max().unwrap_or(0)
    }

    /// Why a reload cannot write this load's planes in place, as the whole
    /// refusal: what the load holds and what serves a new checkpoint
    /// instead. `None` where every plane lies in the weight store.
    #[must_use]
    pub fn unreloadable(&self) -> Option<&'static str> {
        if !self.mapped.is_empty() {
            Some(
                "this load reads its planes in place from the imported artifact's file \
                 mapping, which a reload cannot write: restart the server on the new \
                 artifact, or import it without the file mapping's layout to make its \
                 weights reloadable",
            )
        } else if !self.hosted.is_empty() || !self.filed.is_empty() {
            Some(
                "this load streams embedding rows from a copy of their own, which a reload \
                 does not rewrite: restart the server on the new checkpoint",
            )
        } else if !self.decoded.is_empty() {
            Some(
                "this load derives planes from the checkpoint's at load (decoded or repacked \
                 copies), which a reload does not redo: restart the server on the new \
                 checkpoint",
            )
        } else {
            None
        }
    }

    pub fn reload(
        &mut self,
        trace: &Trace,
        contract: &ModelContract,
        path: &Path,
        torn: &mut bool,
    ) -> Result<(u32, u64)> {
        if let Some(why) = self.unreloadable() {
            return Err(Fault::Load(LoadError::Unsupported(why.to_string())));
        }
        let held: Vec<Option<Held<'_>>> = trace
            .params
            .iter()
            .zip(&self.places)
            .map(|(param, place)| {
                Some(Held {
                    name: &param.name,
                    shape: &param.shape,
                    bytes: place.full,
                })
            })
            .collect();
        let target =
            StorageTarget::for_backend(BackendKind::Metal, self.partition.0, self.partition.1);
        let overwrite = Overwrite::plan(path, contract, target, &held)?;
        let (store, places) = (&mut self.store, &self.places);
        *torn = true;
        let written = overwrite.run(None, |at, plane| {
            store
                .write(places[at].offset, plane)
                .map_err(|fault| LoadError::Internal(fault.to_string()))
        })?;
        *torn = false;
        Ok(written)
    }

    #[must_use]
    pub fn banks(&self) -> Vec<(&str, u32, u64)> {
        self.banks
            .iter()
            .map(|(name, bank)| (name.as_str(), bank.adapters, bank.slot))
            .collect()
    }

    #[must_use]
    pub fn seats(&self) -> Vec<BankSeat> {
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

    /// Reads `param` through `rows` from the next fire on (the weight
    /// cache's row table).
    pub fn read_through(&mut self, param: usize, rows: crate::store::streamed::Streamed) {
        let tables = &mut self.table.1;
        if tables.len() <= param {
            tables.resize(param + 1, None);
        }
        tables[param] = Some(rows);
    }

    /// Reads `param` whole again from the next fire on, through no weight
    /// cache table (undoes [`Weights::read_through`]).
    pub fn read_whole(&mut self, param: usize) {
        if let Some(table) = self.table.1.get_mut(param) {
            *table = None;
        }
    }

    /// Gives back `param`'s own allocation, where the load landed it in one
    /// (`store::streamed`): answers whether there was one. No fire reads it.
    pub fn release_hosted(&mut self, param: usize) -> bool {
        self.filed.remove(&param);
        self.shares.remove(&param);
        self.pieces.remove(&param);
        self.hosted.remove(&param).is_some()
    }

    /// Opens `param`'s window of its own over the serving file (see
    /// `filed`), and points `handle` at it: answers where a fire then reads
    /// it in place, each window with the byte of the weight it starts at.
    /// A weight past what one buffer binds is cut into windows of whole
    /// `grain`s (a cache's entry group: no entry straddles two), the first
    /// at `handle`, the rest reached through addresses; with no `grain` it
    /// is one window. `None` where it is not kept apart. `in_place`, the
    /// window is never copied into a buffer of the load's own (see
    /// [`Buffer::window_in_place`]).
    pub fn open_filed(
        &mut self,
        device: &Context,
        handles: &Handles,
        param: usize,
        handle: u32,
        grain: Option<u64>,
        in_place: bool,
    ) -> Result<Option<Vec<(u64, crate::device::handles::Binding)>>> {
        let Some((map, offset, bytes)) = self.filed.get(&param).cloned() else {
            return Ok(None);
        };
        if self.shares.contains_key(&param) {
            return Err(Fault::Param {
                name: format!("param {param}"),
                why: "is a tensor-parallel rank's share of a plane the serving file stores \
                      whole, which lies in no one run of the file: no window reads it in \
                      place, only the weight cache's ring of slots filled from the file",
            });
        }
        // A window spans whole pages around its bytes: a page either side.
        let most = mapping::ceiling(device.max_buffer())
            .min(self.window_ceiling.unwrap_or(u64::MAX))
            .saturating_sub(2 * mapping::page() as u64);
        let span = window_span(bytes, grain, most)?;
        let mut opened = Vec::new();
        let mut pieces = Vec::new();
        for (start, len) in window_spans(bytes, span) {
            let cut = mapping::Cut::around(&map, offset + start, len);
            let window = if in_place {
                Buffer::window_in_place(device, std::sync::Arc::clone(&map), cut)?
            } else {
                Buffer::window(device, std::sync::Arc::clone(&map), cut)?
            };
            let view = cut.view(offset + start).unwrap_or(0);
            if start == 0 {
                handles.rebind_at(handle, &window, view)?;
                let Some(binding) = handles.get(handle).map(|binding| binding.clone()) else {
                    return Ok(None);
                };
                opened.push((0, binding));
                self.hosted.insert(param, window);
            } else {
                opened.push((start, crate::device::handles::Binding::of(&window, view)));
                pieces.push(window);
            }
        }
        if !pieces.is_empty() {
            tracing::info!(
                param,
                bytes,
                windows = opened.len(),
                span,
                "a weight read in place past one buffer is read through windows of whole entries"
            );
            self.pieces.insert(param, pieces);
        }
        Ok(Some(opened))
    }

    /// Each weight read out of the serving file in place: its param, its
    /// bytes and the windows it is read through (none until a miss opens
    /// them).
    #[cfg(feature = "test-limits")]
    #[must_use]
    pub fn read_in_place(&self) -> Vec<(usize, u64, usize)> {
        self.filed
            .iter()
            .map(|(&param, &(_, _, bytes))| {
                let opened = usize::from(self.hosted.contains_key(&param));
                (
                    param,
                    bytes,
                    opened + self.pieces.get(&param).map_or(0, Vec::len),
                )
            })
            .collect()
    }

    /// Checks the weights kept apart against the serving file's digests, but
    /// for the `streamed` ones, which are read as fires miss them: answers
    /// what checks those, each block when a slot is first filled from it.
    pub fn check_filed(
        &mut self,
        streamed: &std::collections::BTreeSet<usize>,
    ) -> Result<Option<FirstReads>> {
        let Some(artifact) = self.unchecked.take() else {
            return Ok(None);
        };
        let mut reads = Vec::new();
        for (param, &(_, offset, bytes)) in &self.filed {
            if streamed.contains(param) {
                continue;
            }
            match self.shares.get(param) {
                Some(share) => {
                    reads.extend((share.spans()).map(|(at, len)| offset + at..offset + at + len));
                }
                None => reads.push(offset..offset + bytes),
            }
        }
        check(&artifact, reads, streamed.len())?;
        Ok((!streamed.is_empty()).then(|| FirstReads::of(std::sync::Arc::new(artifact), 0)))
    }

    /// Opens the window of every weight kept apart that `claimed` (the
    /// weight cache's params) does not take: such a weight is read whole,
    /// in place, and the load says which. A weight kept apart that neither
    /// a cache takes nor a window opens would be read from no memory at
    /// all: the load is refused, naming it. `in_place`, as `open_filed`'s.
    pub fn open_unclaimed(
        &mut self,
        device: &Context,
        handles: &Handles,
        trace: &Trace,
        claimed: &std::collections::BTreeSet<usize>,
        in_place: bool,
    ) -> Result<()> {
        let unclaimed: Vec<usize> = self
            .filed
            .keys()
            .copied()
            .filter(|param| !claimed.contains(param))
            .collect();
        let named = |param: usize| {
            trace
                .params
                .get(param)
                .map_or_else(|| format!("param {param}"), |p| p.name.clone())
        };
        let mut whole = Vec::new();
        for param in unclaimed {
            if self.shares.contains_key(&param) {
                return Err(Fault::Param {
                    name: named(param),
                    why: "is a tensor-parallel rank's share of a plane the serving file \
                          stores whole, in no one run of it, kept apart for the weight \
                          cache, and no cache shape takes it: no window reads it in place, \
                          so it would be read from no memory",
                });
            }
            let handle = match self.table.0.get(param).copied().flatten() {
                Some(WeightRow::Dense(plane)) => plane.buf,
                Some(WeightRow::Planes(bank)) => bank.codes.buf,
                None => {
                    return Err(Fault::Param {
                        name: named(param),
                        why: "is kept apart from the mapped weights for the weight cache, \
                              no cache shape takes it, and it has no row of the weight \
                              table to be read whole through: it would be read from no \
                              memory",
                    });
                }
            };
            if self
                .open_filed(device, handles, param, handle, None, in_place)?
                .is_none()
            {
                return Err(Fault::Param {
                    name: named(param),
                    why: "is kept apart from the mapped weights for the weight cache, no \
                          cache shape takes it, and its window in the serving file does \
                          not open: it would be read from no memory",
                });
            }
            self.filed.remove(&param);
            whole.push(named(param));
        }
        if !whole.is_empty() {
            tracing::info!(
                planes = whole.len(),
                "backend-metal: these weights were kept apart for the weight cache and no \
                 cache shape takes them, so they are read whole, in place: {}",
                whole.join(", ")
            );
        }
        Ok(())
    }

    /// The bytes of the weights kept apart from the mapped windows (see
    /// `filed`), which no window charges.
    #[must_use]
    pub fn filed_bytes(&self) -> u64 {
        self.filed.values().map(|(_, _, bytes)| *bytes).sum()
    }

    /// How `param`'s bytes lie in the serving file where they are a
    /// tensor-parallel rank's share of a plane it stores whole, in no one
    /// run of it (see `shares`): the weight cache fills its entries run by
    /// run.
    #[must_use]
    pub fn share(&self, param: usize) -> Option<&crate::store::streamed::Share> {
        self.shares.get(&param)
    }

    /// Where `param` lies in the serving file, where a warm held load
    /// reads it through a window of its own (see `filed`).
    #[must_use]
    pub fn filed(&self, param: usize) -> Option<(std::sync::Arc<Mapping>, u64)> {
        self.filed
            .get(&param)
            .map(|(map, offset, _)| (std::sync::Arc::clone(map), *offset))
    }

    /// The bytes of the streamed weights' own allocations (`hosted`) that
    /// are memory of their own: a window of the serving file is not.
    #[must_use]
    pub fn hosted_bytes(&self) -> u64 {
        self.hosted
            .iter()
            .filter(|(at, _)| !self.filed.contains_key(at))
            .map(|(_, buffer)| buffer.bytes())
            .sum()
    }

    #[must_use]
    pub fn table(&self) -> &WeightTable {
        &self.table
    }

    pub fn relabel_conv_weights(
        &mut self,
        device: &Context,
        handles: &Handles,
        trace: &Trace,
    ) -> Result<()> {
        relabelled_convs(trace)?;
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
            let mut buffer = Buffer::zeroed(device, relabelled.len() as u64)?;
            buffer.write(0, &relabelled)?;
            let handle = handles.bind(&buffer, 0, relabelled.len() as u64)?;
            self.table.0[at] = Some(WeightRow::Dense(Tensor::new(
                handle,
                plane.rows,
                plane.width,
                plane.dtype,
            )));
            self.decoded.push(("relabelled conv weights", buffer));
        }
        Ok(())
    }

    /// Repack the dense banks once for the MPP matmul when the profile lays
    /// weights out that way.
    pub fn repack_mpp(
        &mut self,
        device: &Context,
        handles: &Handles,
        trace: &Trace,
        layout: crate::chip::WeightsLayout,
    ) -> Result<()> {
        use crate::device::Pipelines;
        use crate::encode::Sink;
        use crate::kernels_metal::encode::{Arg, Encode, Fire, Grid};
        if layout != crate::chip::WeightsLayout::MppPacked {
            return Ok(());
        }
        let mut dense = vec![false; trace.params.len()];
        for node in &trace.nodes {
            for (_, w, _) in crate::legs::matmuls(&node.op) {
                if let poem_ir::Def::Weight(at) = trace.values[w.0 as usize].def {
                    dense[at as usize] = true;
                }
            }
        }
        let pipelines = Pipelines::new();
        for (row, used) in self.table.0.iter_mut().zip(dense) {
            if !used {
                continue;
            }
            let Some(WeightRow::Planes(bank)) = row else {
                continue;
            };
            let (n, k) = (bank.codes.rows, bank.codes.width);
            if bank.bits != 4 || bank.group != 64 || n % 256 != 0 || k % 64 != 0 {
                continue;
            }
            let Some(biases) = bank.biases else { continue };
            if bank.scales.dtype != Dtype::Bf16 || biases.dtype != Dtype::Bf16 {
                continue;
            }
            let work = n.checked_mul(k / 8).ok_or_else(|| {
                Fault::Residency("MPP packed bank exceeds the dispatch grid limit".into())
            })?;
            let bytes = u64::from(n) * u64::from(k) / 2 + u64::from(n) * u64::from(k / 64) * 4;
            let buffer = Buffer::zeroed(device, bytes)?;
            let packed = Tensor::new(handles.bind(&buffer, 0, bytes)?, n, k, Dtype::U4g64);
            let frame = device.frame()?;
            let sink = Sink::new(device, &frame, &pipelines, handles);
            sink.fire(
                Fire::at("linear/qmm_mpp.metal", "qmm_mpp_pack_bank")
                    .apply(Grid::of([work, 1, 1], [256, 1, 1])),
                &[
                    bank.codes.arg(),
                    bank.scales.arg(),
                    biases.arg(),
                    packed.arg_mut(),
                    k.arg(),
                    n.arg(),
                ],
            )?;
            frame.commit()?;
            bank.mpp_codes = Some(packed);
            self.decoded.push(("MPP-packed 4-bit banks", buffer));
        }
        Ok(())
    }

    pub fn decode_absorbed(
        &mut self,
        device: &Context,
        handles: &Handles,
        trace: &Trace,
    ) -> Result<()> {
        let started = std::time::Instant::now();
        let mut decoded_bytes = 0u64;
        for at in decoded_at_load(trace) {
            let Some(Some(WeightRow::Planes(bank))) = self.table.0.get(at).copied() else {
                continue;
            };
            let param = &trace.params[at];
            let (n, k) = decodable(param, &bank)?;
            let bits = bank.bits as usize;
            let group = bank.group as usize;
            let codes = handles.read(bank.codes.buf, (n * k * bits / 8) as u64)?;
            let whole = |plane: Tensor| {
                let bytes = u64::from(plane.rows) * u64::from(plane.width);
                handles.read(plane.buf, bytes * plane.dtype.bits() / 8)
            };
            let scales = whole(bank.scales)?;
            let beside = bank.biases.or(bank.gains).map(whole).transpose()?;
            let plane = match bank.format() {
                Some(format) if format.block().is_some() => {
                    crate::decoded::decode_block(format, &codes, &scales, beside.as_deref(), n, k)
                }
                _ => crate::decoded::decode_affine(
                    &codes,
                    &scales,
                    beside.as_deref(),
                    n,
                    k,
                    group,
                    bits,
                ),
            }
            .map_err(|why| Fault::Device {
                call: "decode_absorbed",
                why: format!("{}: {why}", param.name),
            })?;
            let mut buffer = Buffer::zeroed(device, plane.len() as u64)?;
            buffer.write(0, &plane)?;
            let handle = handles.bind(&buffer, 0, plane.len() as u64)?;
            decoded_bytes += plane.len() as u64;
            self.table.0[at] = Some(WeightRow::Dense(Tensor::new(
                handle,
                u32::try_from(n).unwrap_or(u32::MAX),
                u32::try_from(k).unwrap_or(u32::MAX),
                Dtype::Bf16,
            )));
            self.decoded.push(("decoded absorbed weights", buffer));
        }
        if decoded_bytes > 0 && crate::diag::on().tier_trace {
            eprintln!(
                "load: decoded {:.2} GiB of absorbed banks to bf16 in {:.2} s",
                decoded_bytes as f64 / (1u64 << 30) as f64,
                started.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.store.bytes()
            + self.mapped.iter().map(Buffer::bytes).sum::<u64>()
            + self
                .decoded
                .iter()
                .map(|(_, buffer)| buffer.bytes())
                .sum::<u64>()
            + self.adapter_bytes()
            + self.hosted_bytes()
    }

    /// [`Weights::bytes`] without the serving file's windows, among them
    /// those `open_unclaimed` leaves in `hosted`.
    pub(crate) fn private_bytes(&self) -> u64 {
        let unclaimed = self
            .hosted
            .iter()
            .filter(|(at, buffer)| buffer.is_mapped() && !self.filed.contains_key(at))
            .map(|(_, buffer)| buffer);
        self.bytes()
            - self
                .mapped
                .iter()
                .chain(unclaimed)
                .map(Buffer::bytes)
                .sum::<u64>()
    }

    fn adapter_bytes(&self) -> u64 {
        self.served.buffer.as_ref().map_or(0, Buffer::bytes)
    }

    /// The weights by what they are, a ledger line each: the store, the
    /// serving file's mapped windows, each kind the load derives, and the
    /// row-streamed tables' own copies. All fixed weights outside the pool.
    #[must_use]
    pub fn lines(&self) -> Vec<(&'static str, u64)> {
        let mut lines = vec![
            ("weights: the store", self.store.bytes()),
            (
                "weights: the serving file's mapped windows",
                self.mapped.iter().map(Buffer::bytes).sum(),
            ),
        ];
        for kind in [
            "relabelled conv weights",
            "MPP-packed 4-bit banks",
            "decoded absorbed weights",
        ] {
            let bytes = self
                .decoded
                .iter()
                .filter(|(of, _)| *of == kind)
                .map(|(_, buffer)| buffer.bytes())
                .sum();
            lines.push((
                match kind {
                    "relabelled conv weights" => {
                        "weights derived at the load: relabelled conv weights"
                    }
                    "MPP-packed 4-bit banks" => {
                        "weights derived at the load: MPP-packed 4-bit banks"
                    }
                    _ => "weights derived at the load: decoded absorbed weights",
                },
                bytes,
            ));
        }
        lines.push(("weights: the adapters served", self.adapter_bytes()));
        lines.push((
            "weights: row-streamed tables' own copies",
            self.hosted_bytes(),
        ));
        lines
    }
}

#[derive(Debug, Clone, Copy)]
struct Pairing {
    scales: usize,
    biases: Option<usize>,
    /// An NVFP4 bank's tensor scales, one f32 a row.
    gains: Option<usize>,
    group: u32,
    bits: u32,
}

/// The planes each quantized weight of `trace` is read by, at the point its
/// dtype states: its scales' and zero points' params, by its name.
fn pairings<'a>(
    trace: &'a Trace,
    index: &BTreeMap<&str, usize>,
) -> Result<BTreeMap<&'a str, Pairing>> {
    let mut out = BTreeMap::new();
    for param in &trace.params {
        if !matches!(
            param.dtype,
            Dtype::Mxfp4
                | Dtype::Nvfp4
                | Dtype::E4m3tensor
                | Dtype::U4g64
                | Dtype::U8g64
                | Dtype::U8g32
                | Dtype::U4g32
                | Dtype::I4g32
                | Dtype::I8g32
                | Dtype::U2g32
                | Dtype::U2g64
                | Dtype::U2g128
        ) {
            continue;
        }
        let refused = |why: &'static str| Fault::Param {
            name: param.name.clone(),
            why,
        };
        let row = |suffix: &str, why: &'static str| -> Result<usize> {
            (index
                .get(format!("{}{suffix}", param.name).as_str())
                .copied())
            .ok_or_else(|| refused(why))
        };
        let point = poem::import::scaling(&poem::Weight::of_plane(param));
        let (biases, gains) = match point.form {
            ScaleForm::RawE8M0 => (None, None),
            ScaleForm::Bf16AffineFactors => {
                let biases = row(
                    poem_ir::BIASES,
                    "is an affine bank whose zero points this plan does not publish as a \
                     param of their own",
                )?;
                (Some(biases), None)
            }
            // An NVFP4 bank's second companion is its tensor scales, not zero
            // points.
            ScaleForm::E4m3TensorScaled => {
                let gains = row(
                    poem_ir::GLOBAL_SCALES,
                    "is an NVFP4 bank whose tensor scales this plan does not publish as a \
                     param of their own",
                )?;
                (None, Some(gains))
            }
            ScaleForm::F32Factors => {
                return Err(refused(
                    "wants its scales expanded to f32 factors, and every quantized \
                     point this shell stamps reads them in the width they are stored",
                ));
            }
            ScaleForm::F32Tensor => {
                return Err(refused(
                    "is an e4m3 table under one f32 scale, and no point this shell \
                     stamps reads one; it serves on cuda",
                ));
            }
            ScaleForm::F16Gains => {
                return Err(refused(
                    "is an i4g32 or i8g32 bank (offset-binary codes under f16 gains), \
                     and no point this shell stamps reads one; it serves on cuda, rocm \
                     and the host",
                ));
            }
        };
        let scales = row(
            poem_ir::SCALES,
            "is a quantized weight whose scales this plan does not publish as a \
             param of their own",
        )?;
        out.insert(
            param.name.as_str(),
            Pairing {
                scales,
                biases,
                gains,
                group: point.group_size,
                bits: u32::try_from(param.dtype.bits()).unwrap_or(0),
            },
        );
    }
    out.extend(e4m3_banks(trace, index));
    Ok(out)
}

/// The rows `trace`'s params are read by, a quantized one's planes as
/// `pairings` pairs them, each plane bound by `row`.
fn table_rows<E>(
    trace: &Trace,
    pairings: &BTreeMap<&str, Pairing>,
    row: impl Fn(usize) -> std::result::Result<Tensor, E>,
) -> std::result::Result<Vec<Option<WeightRow>>, E> {
    (trace.params.iter().enumerate())
        .map(|(at, param)| {
            let codes = row(at)?;
            Ok(Some(match pairings.get(param.name.as_str()) {
                Some(pairing) => WeightRow::Planes(crate::kernels_metal::Bank {
                    mpp_codes: None,
                    gains: pairing.gains.map(&row).transpose()?,
                    ld: codes.width,
                    codes,
                    scales: row(pairing.scales)?,
                    biases: pairing.biases.map(&row).transpose()?,
                    group: pairing.group,
                    bits: pairing.bits,
                }),
                // PTQ1_0 is a single-inline-plane ternary codec (its fp16 scale
                // lives inside each 28-byte block), so it pairs with no separate
                // `.scales`/`.biases` plane — but it must still resolve as a
                // quantized BANK, or the matmul dispatch reads its ternary bytes as
                // bf16. The decode-in-dot kernel keys off `codes.dtype == Ptq1_0`
                // and never touches `scales`/`group`/`bits`, so the codes plane
                // doubles as the (unused) scales placeholder.
                None if param.dtype == Dtype::Ptq1_0 => {
                    WeightRow::Planes(crate::kernels_metal::Bank {
                        ld: codes.width,
                        codes,
                        scales: codes,
                        biases: None,
                        group: 128,
                        bits: 2,
                        mpp_codes: None,
                        gains: None,
                    })
                }
                None => WeightRow::Dense(codes),
            }))
        })
        .collect()
}

/// `trace`'s weights as a load would read them, bound to nothing: each
/// plane at its rows, columns and element.
///
/// # Errors
///
/// A weight stored in a form no kernel here reads, by its name.
pub(crate) fn unbound(trace: &Trace) -> Result<WeightTable> {
    readable_plane_orders(trace)?;
    relabelled_convs(trace)?;
    let pairings = pairings(trace, &index_of(trace))?;
    let places = places(trace)?;
    let row = |at: usize| -> Result<Tensor> {
        let place = &places[at];
        let nil = crate::device::handles::NIL;
        Ok(Tensor::new(nil, place.rows, place.width, place.dtype))
    };
    let mut rows = table_rows(trace, &pairings, row)?;
    for at in decoded_at_load(trace) {
        if let Some(Some(WeightRow::Planes(bank))) = rows.get(at).copied() {
            let (n, k) = decodable(&trace.params[at], &bank)?;
            let [n, k] = [n, k].map(|n| u32::try_from(n).unwrap_or(u32::MAX));
            let nil = crate::device::handles::NIL;
            rows[at] = Some(WeightRow::Dense(Tensor::new(nil, n, k, Dtype::Bf16)));
        }
    }
    let mut adapters = vec![None; trace.banks.len()];
    for bank in banks(trace, &places).values() {
        let [rows, cols] = [bank.rows, bank.cols].map(|n| u32::try_from(n).unwrap_or(u32::MAX));
        let nil = crate::device::handles::NIL;
        adapters[bank.bank_idx] = Some(Tensor::new(nil, rows, cols, bank.dtype));
    }
    Ok(WeightTable(rows, Vec::new(), adapters))
}

/// The params a load decodes to bf16 where they are quantized.
fn decoded_at_load(trace: &Trace) -> std::collections::BTreeSet<usize> {
    let mut wanted = crate::decoded::absorbed_weights(trace);
    wanted.extend(crate::decoded::lane_axis_weights(trace));
    wanted
}

/// The bytes the planes of `adapters` take ([`Weights::serve_adapters`]).
pub(crate) fn served_bytes(adapters: &[engine::AdapterRegistration]) -> u64 {
    (adapters.iter().flat_map(|adapter| &adapter.planes))
        .map(|plane| (plane.bytes.len() as u64).next_multiple_of(ALIGN))
        .sum()
}

/// The bytes a load of `trace` lays beside the weights it stores: those it
/// decodes to bf16, and the convolutions it relabels.
pub(crate) fn derived_bytes(trace: &Trace) -> u64 {
    let relabelled = (trace.params.iter().enumerate())
        .filter(|(_, param)| matches!(param.layout, poem_ir::ParamLayout::ConvTapsMajor { .. }))
        .map(|(at, _)| at);
    let decoded = (decoded_at_load(trace).into_iter()).filter(|&at| {
        matches!(
            trace.params[at].dtype,
            Dtype::U8g64
                | Dtype::U8g32
                | Dtype::U4g64
                | Dtype::U4g32
                | Dtype::U2g32
                | Dtype::U2g64
                | Dtype::U2g128
                | Dtype::Mxfp4
                | Dtype::Nvfp4
                | Dtype::E4m3
        )
    });
    (relabelled.chain(decoded))
        .map(|at| {
            let (rows, width) = rectangle(&trace.params[at].shape);
            rows.saturating_mul(width).saturating_mul(2)
        })
        .sum()
}

/// The rows and columns of `param`, a quantized weight the load decodes to
/// bf16: two axes, of a format its decoders read.
fn decodable(param: &poem_ir::Param, bank: &crate::kernels_metal::Bank) -> Result<(usize, usize)> {
    let refused = |why: &'static str| Fault::Param {
        name: param.name.clone(),
        why,
    };
    let [n, k] = param.shape[..] else {
        return Err(refused(
            "is not a two-axis plane, the only shape decoded at load",
        ));
    };
    if bank.format().is_none() {
        return Err(refused(
            "is read by a kernel that takes it in bf16, and is of no format decoded at load",
        ));
    }
    Ok((n as usize, k as usize))
}

/// Each param's place in `trace`, by its name.
fn index_of(trace: &Trace) -> BTreeMap<&str, usize> {
    (trace.params.iter().enumerate())
        .map(|(at, param)| (param.name.as_str(), at))
        .collect()
}

/// The routed e4m3 banks of `trace`, which a bank stated plane by plane pairs
/// by the codes' scales name (no load attachment names them).
fn e4m3_banks<'a>(trace: &'a Trace, index: &BTreeMap<&str, usize>) -> Vec<(&'a str, Pairing)> {
    trace
        .params
        .iter()
        .filter_map(|param| {
            let scales = *index.get(format!("{}{}", param.name, poem_ir::SCALES).as_str())?;
            let group = poem_exec::metal::e4m3_group(param, &trace.params[scales])?;
            Some((
                param.name.as_str(),
                Pairing {
                    scales,
                    biases: None,
                    gains: None,
                    group,
                    bits: 8,
                },
            ))
        })
        .collect()
}

/// Refuses a convolution weight [`Weights::relabel_conv_weights`] does not
/// lay taps first: one of no 16-bit element.
fn relabelled_convs(trace: &Trace) -> Result<()> {
    let relabelled = |param: &&poem_ir::Param| {
        matches!(param.layout, poem_ir::ParamLayout::ConvTapsMajor { .. })
            && !matches!(param.dtype, Dtype::Bf16 | Dtype::F16)
    };
    match trace.params.iter().find(relabelled) {
        None => Ok(()),
        Some(param) => Err(Fault::Param {
            name: param.name.clone(),
            why: "is a convolution weight this plane relabels only in bf16 or f16",
        }),
    }
}

pub(crate) fn readable_plane_orders(trace: &Trace) -> Result<()> {
    match trace
        .params
        .iter()
        .find(|param| param.dtype == Dtype::U4g64tiled)
    {
        None => Ok(()),
        Some(param) => Err(Fault::Param {
            name: param.name.clone(),
            why: "is declared U4g64tiled — affine codes in m16n8k16 fragment order, which \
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
    offset: u64,
    bytes: u64,
    reserved: u64,
    full: u64,
    rows: u32,
    width: u32,
    dtype: Dtype,
}

pub(crate) fn plane_bytes(trace: &Trace) -> Result<Vec<u64>> {
    trace
        .params
        .iter()
        .map(|param| {
            let (rows, width) = rectangle(&param.shape);
            Ok(match param.dtype {
                Dtype::Mxfp4 => rows.saturating_mul(width),
                Dtype::Nvfp4 | Dtype::U4g64 | Dtype::U4g32 | Dtype::U4g64tiled => {
                    rows.saturating_mul(width).div_ceil(2)
                }
                Dtype::U2g32 | Dtype::U2g64 | Dtype::U2g128 => {
                    rows.saturating_mul(width).div_ceil(4)
                }
                Dtype::U8g64 | Dtype::U8g32 => rows.saturating_mul(width),
                // PTQ1_0 is block-interleaved: each 128-weight row-segment is a
                // 28-byte block (`qs[24]` + `qh[2]` + inline fp16 scale), so a
                // K-wide row is `ceil(K/128) * 28` bytes across a single plane.
                Dtype::Ptq1_0 => rows.saturating_mul(width.div_ceil(128).saturating_mul(28)),
                other => {
                    let element =
                        poem_compiler::arena::elem_bytes(other).ok_or_else(|| Fault::Param {
                            name: param.name.clone(),
                            why: "is declared in a packed storage element that has no element \
                                  size",
                        })?;
                    rows.saturating_mul(width).saturating_mul(element)
                }
            })
        })
        .collect()
}

#[derive(Debug, Clone, Copy)]
enum Seat {
    Artifact(u64),
    Store(u64),
    /// In the artifact at this offset, read through a window of its own.
    Apart(u64),
}

/// Why a warm load did not happen: a road the cold load still takes (with
/// what kept the warm one shut, where anything is worth saying), or a
/// refusal of the load itself, naming the plane, where the cold road would
/// be the wrong answer (a tensor-parallel rank's share it cannot read in
/// place is no reason to read the whole artifact through the executor).
#[derive(Debug)]
enum Unwarmed {
    Cold(Option<String>),
    Refused(Fault),
}

impl From<Option<String>> for Unwarmed {
    fn from(why: Option<String>) -> Unwarmed {
        Unwarmed::Cold(why)
    }
}

use crate::store::streamed::Share;

/// The share of the stored plane `object` (`len` bytes laid out as its
/// logical `shape` states, row-major, at one width of bits an element) that
/// the contract's `expr` reads for `partition`'s rank: the cuts a TP
/// import states (`Shard` of the plane, of a `Slice` of it, a `Concat` of
/// such legs along one axis). Anything else names no byte range of the
/// stored plane, and is answered with why.
fn share_of(
    expr: &checkpoint::contract::Expr,
    object: &str,
    shape: &[u64],
    len: u64,
    partition: checkpoint::contract::Partition,
) -> std::result::Result<Share, String> {
    let elements: u64 = shape.iter().product();
    if elements == 0 || !(len * 8).is_multiple_of(elements) {
        return Err(format!(
            "its stored plane is {len} bytes over {elements} elements, no whole number \
             of bits an element"
        ));
    }
    let bits = len * 8 / elements;
    let Some((axis, picked)) = picks(expr, object, shape, partition)? else {
        return Ok(Share {
            outer: 1,
            pitch: len,
            runs: vec![(0, len)],
        });
    };
    let outer: u64 = shape[..axis].iter().product();
    let inner_bits = bits * shape[axis + 1..].iter().product::<u64>();
    let pitch_bits = inner_bits * shape[axis];
    let mut runs: Vec<(u64, u64)> = Vec::with_capacity(picked.len());
    for (start, len) in picked {
        let (from, bits) = (start * inner_bits, len * inner_bits);
        if !from.is_multiple_of(8) || !bits.is_multiple_of(8) || !pitch_bits.is_multiple_of(8) {
            return Err(format!(
                "its cut along axis {axis} falls inside a byte of the stored plane \
                 ({bits} bits at bit {from} of a {pitch_bits}-bit block)"
            ));
        }
        let (from, len) = (from / 8, bits / 8);
        match runs.last_mut() {
            Some((at, held)) if *at + *held == from => *held += len,
            _ => runs.push((from, len)),
        }
    }
    Ok(Share {
        outer,
        pitch: pitch_bits / 8,
        runs,
    })
}

/// The axis a rank's share of a plane picks along, and the runs of indices
/// along it, `(first, count)` in order.
type Picks = (usize, Vec<(u64, u64)>);

/// The indices along one axis of `shape` (the stored plane's) that `expr`
/// reads for `partition`'s rank, in order: `None` for the whole plane.
fn picks(
    expr: &checkpoint::contract::Expr,
    object: &str,
    shape: &[u64],
    partition: checkpoint::contract::Partition,
) -> std::result::Result<Option<Picks>, String> {
    use checkpoint::contract::Expr;
    let extent = |axis: usize| {
        shape.get(axis).copied().ok_or_else(|| {
            format!(
                "its contract cuts axis {axis} of a plane stored {}-dimensional",
                shape.len()
            )
        })
    };
    // One run along `axis` of what `src` reads: the whole axis, or the one
    // run a slice or a cut of it reads there.
    let run = |src: &Expr, axis: usize| -> std::result::Result<(u64, u64), String> {
        match picks(src, object, shape, partition)? {
            None => Ok((0, extent(axis)?)),
            Some((along, read)) if along == axis && read.len() == 1 => Ok(read[0]),
            Some(_) => Err(format!(
                "its contract cuts axis {axis} of what it already reads as more than one \
                 run, or along another axis"
            )),
        }
    };
    match expr {
        Expr::Src(name) if name == object => Ok(None),
        Expr::Src(name) => Err(format!(
            "its contract reads `{name}`, and the artifact stores it as `{object}`"
        )),
        Expr::Slice {
            src,
            axis,
            start,
            len,
        } => {
            let axis = usize::from(axis.0);
            let (at, held) = run(src, axis)?;
            let (start, len) = (u64::try_from(*start), u64::try_from(*len));
            let (Ok(start), Ok(len)) = (start, len) else {
                return Err(format!(
                    "its contract slices axis {axis} at a negative index"
                ));
            };
            if start + len > held {
                return Err(format!(
                    "its contract slices {start}..{} of axis {axis}, which holds {held}",
                    start + len
                ));
            }
            Ok(Some((axis, vec![(at + start, len)])))
        }
        Expr::Shard {
            src,
            axis,
            replicas,
        } => {
            let axis = usize::from(axis.0);
            let (at, held) = run(src, axis)?;
            let part = partition
                .grouped(*replicas)
                .map_err(|why| why.to_string())?;
            let held = i64::try_from(held).map_err(|_| "an extent past i64".to_string())?;
            let (start, len) =
                checkpoint::contract::local_range(held, part.world, part.rank, object)
                    .map_err(|why| why.to_string())?;
            Ok(Some((
                axis,
                vec![(at + start.unsigned_abs(), len.unsigned_abs())],
            )))
        }
        Expr::Concat { axis, parts } => {
            let axis = usize::from(axis.0);
            let mut read = Vec::with_capacity(parts.len());
            for part in parts {
                read.push(run(part, axis)?);
            }
            Ok(Some((axis, read)))
        }
        other => Err(format!(
            "its contract reads it through `{}`, which names no byte range of the \
             plane the artifact stores",
            other.node_name()
        )),
    }
}

/// Where a warm load seats a plane the artifact stores whole and this
/// tensor-parallel rank holds a share of (`share`, of the stored plane at
/// `offset`): in place where the share is one run starting on a matrix
/// operand's alignment (`Apart` for a weight the cache streams); a weight
/// the cache streams whose share is anything else is filled into its slots
/// from the file, an entry's runs at a time (`store::streamed::Plane::share`),
/// and read from nowhere else; any other is gathered into the store, run by
/// run, read from the file.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Shared {
    InPlace(u64),
    Gathered(Vec<(u64, u64)>),
    Filled,
}

fn seat_share(share: &Share, offset: u64, streamed: bool) -> Shared {
    if let Some(start) = share.contiguous()
        && (offset + start).is_multiple_of(ALIGN)
    {
        return Shared::InPlace(offset + start);
    }
    if streamed {
        return Shared::Filled;
    }
    Shared::Gathered(
        share
            .spans()
            .map(|(start, len)| (offset + start, len))
            .collect(),
    )
}

/// The refusal of a load whose tensor-parallel rank `partition` holds a
/// share of `name` it cannot read out of the artifact at `path`, and why:
/// the load stops here, naming the plane, rather than read the whole
/// artifact through the executor.
fn unshared(name: &str, partition: (u32, u32), path: &Path, why: &str) -> Fault {
    Fault::Load(LoadError::Unsupported(format!(
        "tensor-parallel rank {} of {} cannot read its share of `{name}` out of {}: \
         `{name}` {why}",
        partition.0,
        partition.1,
        path.display(),
    )))
}

const PROBE: usize = 32;

#[allow(clippy::too_many_arguments)]
fn warm(
    device: &Context,
    handles: &Handles,
    trace: &Trace,
    contract: &ModelContract,
    metadata: &Metadata,
    snapshot: &Path,
    target: StorageTarget,
    path: &Path,
    places: &[Place],
    pairings: &BTreeMap<&str, Pairing>,
    apart: &std::collections::BTreeSet<usize>,
) -> std::result::Result<Weights, Unwarmed> {
    if path.is_dir() {
        return Err(Unwarmed::Cold(None));
    }
    let partition = (target.tp_rank, target.tp_size);
    let artifact = Artifact::open(path).map_err(|_| None)?;
    let spans = artifact.spans();
    let align = serve::alignment(&spans);
    if align == 0 || !align.is_multiple_of(ALIGN) {
        return Err(Some(format!(
            "its serving offsets are aligned to {align} and a matrix operand on this \
             device wants {ALIGN}"
        ))
        .into());
    }
    let locate = |name: &str| -> Option<(u64, u64, Vec<u64>)> {
        let located = artifact.locate(name).ok()?;
        Some((
            located.at + located.plane.offset,
            located.plane.len,
            located.plane.shape,
        ))
    };
    let refuse = |name: &str, why: String| {
        Unwarmed::Refused(unshared(name, (target.tp_rank, target.tp_size), path, &why))
    };
    let named: BTreeMap<&str, &TensorContract> = contract
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();

    let verbatim: BTreeMap<&str, &str> = contract
        .tensors
        .iter()
        .filter_map(|tensor| match &tensor.expr {
            checkpoint::contract::Expr::Src(from) => Some((tensor.name.as_str(), from.as_str())),
            _ => None,
        })
        .collect();

    let mut seats = Vec::with_capacity(places.len());
    let mut covers: Vec<(&str, u64, u64)> = Vec::with_capacity(places.len());
    let mut objects: Vec<&str> = Vec::with_capacity(places.len());
    let mut landed: Vec<TensorContract> = Vec::new();
    let mut store_bytes = 0u64;
    // Each plane read out of the file, where the artifact stores it whole:
    // its offset and its stored bytes, which a probe compares with the ones
    // the container publishes.
    let mut from_file: Vec<Option<(u64, u64)>> = vec![None; places.len()];
    // The planes a tensor-parallel rank holds a share of that does not lie
    // in place: the store's offset each lands at and the file's runs it
    // gathers, in order.
    let mut gathered: Vec<(u64, Vec<(u64, u64)>)> = Vec::new();
    // The weights the cache streams whose share is filled into its slots
    // run by run ([`Shared::Filled`]): each one's share and the bytes of
    // the stored plane it lies in.
    let mut shares: BTreeMap<usize, (Share, u64)> = BTreeMap::new();
    for (index, param) in trace.params.iter().enumerate() {
        let place = &places[index];
        // A plane the contract derives or re-encodes lands through it: only
        // one it reads as stored is mapped out of the file.
        let object = contract
            .reads_as_stored(&param.name)
            .then(|| {
                locate(&param.name)
                    .map(|found| (param.name.as_str(), found))
                    .or_else(|| {
                        verbatim
                            .get(param.name.as_str())
                            .and_then(|from| locate(from).map(|found| (*from, found)))
                    })
            })
            .flatten();
        let Some(object) = object else {
            let Some(residue_of) = residue_of(contract, &param.name) else {
                if !contract.reads_as_stored(&param.name) {
                    return Err(Some(format!(
                        "`{}` is not stored as this load reads it, so the load lands it \
                         through the contract",
                        param.name,
                    ))
                    .into());
                }
                return Err(Some(format!(
                    "it carries no plane `{}` and this contract declares none — the \
                     artifact and the trace were not written from each other",
                    param.name,
                ))
                .into());
            };
            landed.push(residue_of);
            seats.push(Seat::Store(store_bytes));
            objects.push(param.name.as_str());
            store_bytes += place.reserved;
            continue;
        };
        let (object, (offset, length, shape)) = object;
        // A tensor-parallel rank holds a share of a plane the artifact
        // stores whole: where the contract cuts it into byte runs of the
        // stored plane, the share is read in place (one run on the
        // alignment) or gathered into the store; anything else refuses the
        // load by name, for the cold road would read the whole artifact.
        let share = if length != place.full && target.tp_size > 1 && place.bytes == place.full {
            let Some(entry) = named.get(param.name.as_str()) else {
                return Err(refuse(
                    &param.name,
                    format!(
                        "is stored {length} bytes whole, this rank's plan declares {}, \
                         and this contract states no cut of it",
                        place.full
                    ),
                ));
            };
            let partition = checkpoint::contract::Partition::new(target.tp_rank, target.tp_size);
            let share = share_of(&entry.expr, object, &shape, length, partition)
                .map_err(|why| refuse(&param.name, why))?;
            if share.bytes() != place.full {
                return Err(refuse(
                    &param.name,
                    format!(
                        "is cut by its contract into a share of {} bytes, and this \
                         rank's plan declares {}",
                        share.bytes(),
                        place.full
                    ),
                ));
            }
            Some((seat_share(&share, offset, apart.contains(&index)), share))
        } else {
            None
        };
        if share.is_none() && (length != place.full || place.bytes != place.full) {
            return Err(Some(format!(
                "its plane `{}` (stored as `{object}`) is {length} bytes and this plan \
                 declares {}",
                param.name, place.full,
            ))
            .into());
        }
        if !offset.is_multiple_of(ALIGN) {
            return Err(Some(format!(
                "its plane `{}` (stored as `{object}`) lies at {offset}, and a matrix \
                 operand on this device wants {ALIGN}-byte alignment",
                param.name,
            ))
            .into());
        }
        from_file[index] = Some((offset, length));
        objects.push(object);
        let offset = match share {
            None => offset,
            Some((Shared::InPlace(at), _)) => at,
            Some((Shared::Filled, share)) => {
                // Read from the file into the cache's slots alone: the
                // window it is kept out of spans the whole stored plane.
                shares.insert(index, (share, length));
                seats.push(Seat::Apart(offset));
                continue;
            }
            Some((Shared::Gathered(runs), _)) => {
                gathered.push((store_bytes, runs));
                seats.push(Seat::Store(store_bytes));
                store_bytes += place.reserved;
                continue;
            }
        };
        if apart.contains(&index) {
            seats.push(Seat::Apart(offset));
            continue;
        }
        covers.push((param.name.as_str(), offset, place.full));
        seats.push(Seat::Artifact(offset));
    }

    let map = Mapping::of(path).map_err(|why| Some(why.to_string()))?;
    for (index, param) in trace.params.iter().enumerate() {
        let Some((offset, length)) = from_file[index] else {
            continue;
        };
        let from = usize::try_from(offset).unwrap_or(usize::MAX);
        let upto = usize::try_from(offset.saturating_add(length)).unwrap_or(usize::MAX);
        let mine = map.get(from..upto).ok_or_else(|| {
            Some(format!(
                "its plane `{}` lies at {offset}..{upto} and the file holds {} bytes",
                param.name,
                map.len(),
            ))
        })?;
        let published = artifact.plane(objects[index]).map_err(|why| {
            Some(format!(
                "its plane `{}` has no zero-copy view ({why})",
                param.name
            ))
        })?;
        let ends = |bytes: &[u8]| {
            let head = bytes
                .get(..PROBE.min(bytes.len()))
                .unwrap_or_default()
                .to_vec();
            let tail = bytes
                .get(bytes.len().saturating_sub(PROBE)..)
                .unwrap_or_default()
                .to_vec();
            (head, tail)
        };
        if published.len() != mine.len() || ends(published) != ends(mine) {
            return Err(Some(format!(
                "its manifest puts `{}` at {offset} and the bytes there are not the ones \
                 the container publishes for it — two readings of one offset that do not \
                 agree, so nothing here binds either",
                param.name,
            ))
            .into());
        }
    }

    // The planes read where they lie, or gathered from there, are checked
    // against the file's digests; the landed ones, as they are read; one
    // kept apart, once the load knows whether it reads it
    // (`Weights::check_filed`).
    let mut reads: Vec<Range<u64>> = covers.iter().map(|&(_, at, len)| at..at + len).collect();
    reads.extend(
        gathered
            .iter()
            .flat_map(|(_, runs)| runs)
            .map(|&(at, len)| at..at + len),
    );

    let spans: Vec<(u64, u64)> = places
        .iter()
        .enumerate()
        .filter_map(|(index, place)| match seats[index] {
            Seat::Store(offset) => Some((offset, place.reserved)),
            Seat::Artifact(_) | Seat::Apart(_) => None,
        })
        .collect();
    debug_assert_eq!(
        spans
            .last()
            .map_or(0, |&(offset, reserved)| offset + reserved),
        store_bytes,
        "the store's spans pack to the bytes the arm counted"
    );
    let mut store =
        Store::zeroed(device, &spans, device.max_buffer()).map_err(|why| Some(why.to_string()))?;
    // A rank's share that does not lie in place is read out of the file
    // run by run into its seat: only the share's bytes, never the plane's.
    if !gathered.is_empty() {
        let jobs: Vec<(u64, u64, u64)> = gathered
            .iter()
            .flat_map(|(into, runs)| {
                runs.iter().scan(*into, |at, &(from, len)| {
                    let job = (*at, from, len);
                    *at += len;
                    Some(job)
                })
            })
            .collect();
        let file = std::fs::File::open(path).map_err(|why| Some(why.to_string()))?;
        let threads = usize::try_from(crate::chip::perf_cores())
            .unwrap_or(1)
            .max(1);
        store
            .write_from_file(&file, &jobs, threads)
            .map_err(|why| Some(format!("the ranks' shares do not gather ({why})")))?;
        tracing::info!(
            planes = gathered.len(),
            runs = jobs.len(),
            bytes = jobs.iter().map(|&(_, _, len)| len).sum::<u64>(),
            "backend-metal: this tensor-parallel rank's shares that do not lie in place \
             were gathered out of the serving file"
        );
    }
    if !landed.is_empty() {
        let into: BTreeMap<&str, (u64, u64)> = trace
            .params
            .iter()
            .enumerate()
            .filter_map(|(index, param)| match seats[index] {
                Seat::Store(offset) => Some((param.name.as_str(), (offset, places[index].full))),
                _ => None,
            })
            .collect();
        let only = ModelContract {
            alignment: contract.alignment,
            tensors: landed,
            groups: Vec::new(),
            factors: contract.factors.clone(),
        };
        let plan = compile_streaming(metadata, &only, target).map_err(|why| {
            Some(format!(
                "the {} plane(s) it does not store do not compile ({why})",
                only.tensors.len(),
            ))
        })?;
        let mut sink = Residue {
            store: &mut store,
            into: &into,
            landed: 0,
        };
        Execution::new(&plan, snapshot)
            .streaming()
            .sink(&mut sink)
            .run()
            .map_err(|why| match why {
                // A file that is not what it states reads no better whole.
                LoadError::Checkpoint(_) => Unwarmed::Refused(Fault::Load(why)),
                why => Unwarmed::Cold(Some(format!(
                    "the plane(s) it does not store do not land ({why})"
                ))),
            })?;
        if sink.landed != only.tensors.len() {
            return Err(Some(format!(
                "the residue landing published {} of {} plane(s)",
                sink.landed,
                only.tensors.len(),
            ))
            .into());
        }
    }
    let kept_apart: Vec<(u64, u64)> = seats
        .iter()
        .enumerate()
        .filter_map(|(index, seat)| match seat {
            Seat::Apart(offset) => Some((
                *offset,
                shares
                    .get(&index)
                    .map_or(places[index].full, |&(_, stored)| stored),
            )),
            _ => None,
        })
        .collect();
    let cuts = mapping::cut(
        &map,
        mapping::ceiling(device.max_buffer()),
        &covers,
        &kept_apart,
    )
    .map_err(|why| Some(why.to_string()))?;
    let mut files = Vec::with_capacity(cuts.len());
    for cut in &cuts {
        files.push(
            Buffer::window(device, std::sync::Arc::clone(&map), *cut)
                .map_err(|why| Some(why.to_string()))?,
        );
    }
    // Dense weights live on the device: the windows join the frame queue's
    // residency set now, so the system wires their pages at load rather
    // than the IOGPU mapping thread faulting them in under a fire.
    let window_bytes: u64 = files.iter().map(Buffer::bytes).sum();
    // Checked while the residency set reads the same bytes in.
    let (checked, held) = std::thread::scope(|scope| {
        let checking = scope.spawn(|| check(&artifact, reads, 0));
        let held = device.hold_resident(files.iter().map(Buffer::slab), true);
        (checking.join(), held)
    });
    checked
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        .map_err(Unwarmed::Refused)?;
    let held = held.map_err(|why| Some(why.to_string()))?;
    tracing::info!(
        windows = files.len(),
        bytes = window_bytes,
        artifact_bytes = map.len(),
        held,
        "backend-metal: weight windows mapped{}",
        if held { " and held resident" } else { "" }
    );
    // Each plane kept apart is bound to no memory until a fire would read
    // it in place: a window of its own is opened then
    // (`Weights::open_filed`); a slot is filled from the file.
    let hosted = BTreeMap::new();
    let mut filed = BTreeMap::new();
    // A row of the handle table a weight read apart binds until its window
    // opens: one of the three tiny fixed buffers outside the pool (this, the
    // keepalive sink, the shared empty buffer), left there by ruling.
    let placeholder = Buffer::zeroed(device, ALIGN).map_err(|why| Some(why.to_string()))?;
    for (index, seat) in seats.iter().enumerate() {
        let Seat::Apart(offset) = *seat else { continue };
        filed.insert(
            index,
            (std::sync::Arc::clone(&map), offset, places[index].full),
        );
    }
    let row = |index: usize| -> std::result::Result<Tensor, Option<String>> {
        let place = &places[index];
        let handle = match seats[index] {
            Seat::Artifact(offset) => {
                let at = cuts
                    .iter()
                    .rposition(|cut| cut.holds(offset, place.bytes))
                    .ok_or_else(|| {
                        Some(format!(
                            "`{}` lies at {offset} for {} bytes, which no one of this \
                             artifact's {} mapped window(s) holds whole",
                            trace.params[index].name,
                            place.bytes,
                            cuts.len(),
                        ))
                    })?;
                let view = cuts[at].view(offset).ok_or_else(|| {
                    Some(format!(
                        "`{}` does not seat in its window",
                        trace.params[index].name
                    ))
                })?;
                handles.bind(&files[at], view, place.bytes)
            }
            Seat::Store(offset) => store.bind(handles, offset, place.bytes),
            Seat::Apart(_) => handles.bind(&placeholder, 0, 0),
        }
        .map_err(|why| {
            Some(format!(
                "`{}` does not bind ({why})",
                trace.params[index].name
            ))
        })?;
        Ok(Tensor::new(handle, place.rows, place.width, place.dtype))
    };
    // One handle a param: a bank reads its scales and zero points through
    // their own rows' handles, so a plane kept apart and opened later
    // (`Weights::open_unclaimed`) is opened for the bank too.
    let rows: Vec<Tensor> = (0..trace.params.len())
        .map(row)
        .collect::<std::result::Result<_, _>>()?;
    let table = table_rows(trace, pairings, |at| Ok::<_, Unwarmed>(rows[at]))?;
    Ok(Weights {
        partition,
        store,
        mapped: files,
        table: WeightTable(table, Vec::new(), vec![None; trace.banks.len()]),
        banks: banks(trace, places),
        bank_region: None,
        zero_plane: 0,
        served: Served::default(),
        decoded: Vec::new(),
        hosted,
        unchecked: (!filed.is_empty()).then_some(artifact),
        filed,
        shares: shares
            .into_iter()
            .map(|(index, (share, _))| (index, share))
            .collect(),
        pieces: BTreeMap::new(),
        window_ceiling: None,
        places: Vec::new(),
    })
}

/// Checks the file's blocks that `reads` takes whole against the digests it
/// states, and says how much of what the load reads goes unchecked: the
/// blocks a cut takes in part; the `streamed` weights are checked later.
fn check(artifact: &Artifact, reads: Vec<Range<u64>>, streamed: usize) -> Result<()> {
    let started = std::time::Instant::now();
    let bytes: u64 = reads.iter().map(|run| run.end - run.start).sum();
    let parts = artifact.verify_reads(&Reads::of(reads))?;
    tracing::info!(
        bytes,
        ms = started.elapsed().as_millis() as u64,
        unchecked_blocks = parts,
        streamed_weights = streamed,
        "backend-metal: the weights read where they lie in the file match its digests; \
         blocks a cut reads in part are not checked, and those of weights streamed later \
         are as a slot is first filled from them"
    );
    Ok(())
}

fn residue_of(contract: &ModelContract, name: &str) -> Option<TensorContract> {
    let entry = contract.tensors.iter().find(|it| it.name == name)?;
    if entry.scales.is_some() || entry.zero_points.is_some() {
        return None;
    }
    let mut names_another = false;
    entry.expr.visit(&mut |node| {
        if matches!(node, checkpoint::contract::Expr::Out(_)) {
            names_another = true;
        }
    });
    (!names_another).then(|| entry.clone())
}

struct Residue<'a> {
    store: &'a mut Store,
    into: &'a BTreeMap<&'a str, (u64, u64)>,
    landed: usize,
}

impl TensorSink for Residue<'_> {
    fn publish(&mut self, name: &str, bytes: &[u8]) -> std::result::Result<(), LoadError> {
        let Some((offset, full)) = self.into.get(name).copied() else {
            return Ok(());
        };
        if bytes.len() as u64 != full {
            return Err(LoadError::Contract(format!(
                "`{name}` lands {} bytes and the plan declares {full} — a plane read at \
                 the wrong width is a model that computes",
                bytes.len(),
            )));
        }
        self.store
            .write(offset, bytes)
            .map_err(|fault| LoadError::Internal(fault.to_string()))?;
        self.landed += 1;
        Ok(())
    }
}

fn places(trace: &Trace) -> Result<Vec<Place>> {
    let bytes = plane_bytes(trace)?;
    let mut out = Vec::with_capacity(trace.params.len());
    let mut at = 0u64;
    for (index, param) in trace.params.iter().enumerate() {
        let (rows, width) = rectangle(&param.shape);
        let full = bytes[index];
        out.push(Place {
            offset: at,
            bytes: full,
            reserved: full.next_multiple_of(ALIGN),
            full,
            rows: u32::try_from(rows).unwrap_or(u32::MAX),
            width: u32::try_from(width).unwrap_or(u32::MAX),
            dtype: param.dtype,
        });
        at += full.next_multiple_of(ALIGN);
    }
    Ok(out)
}

fn rectangle(shape: &[u64]) -> (u64, u64) {
    match shape.split_first() {
        Some((rows, rest)) => (*rows, rest.iter().product()),
        None => (1, 1),
    }
}

struct Landing<'a> {
    store: &'a mut Store,
    hosted: &'a mut BTreeMap<usize, Buffer>,
    places: &'a [Place],
    index: &'a BTreeMap<&'a str, usize>,
    landed: Vec<bool>,
}

impl TensorSink for Landing<'_> {
    fn publish(&mut self, name: &str, bytes: &[u8]) -> std::result::Result<(), LoadError> {
        let at = *self.index.get(name).ok_or_else(|| {
            LoadError::Contract(format!(
                "the load contract publishes `{name}`, which this plan does not \
                 name — the two were not written from each other"
            ))
        })?;
        let place = self.places[at];
        if bytes.len() as u64 != place.full {
            return Err(LoadError::Contract(format!(
                "`{name}` lands {} bytes and the plan declares {} — a plane read \
                 at the wrong width is a model that computes",
                bytes.len(),
                place.full
            )));
        }
        if let Some(own) = self.hosted.get_mut(&at) {
            own.write(0, bytes)
                .map_err(|fault| LoadError::Internal(fault.to_string()))?;
        } else {
            self.store
                .write(place.offset, bytes)
                .map_err(|fault| LoadError::Internal(fault.to_string()))?;
        }
        self.landed[at] = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use checkpoint::contract::Expr;
    use checkpoint::types::{DType, Encoding};
    use poem_ir::Platform;

    use super::*;

    #[test]
    fn weights_every_case() {
        the_residue_is_a_leaf_and_a_chain_is_not();
        the_store_is_laid_out_aligned_disjoint_and_in_plan_order();
    }

    fn the_residue_is_a_leaf_and_a_chain_is_not() {
        let entry = |name: &str, expr: Expr| TensorContract {
            name: name.to_string(),
            expr,
            shape: None,
            encoding: Encoding::Raw(DType::F32),
            scales: None,
            zero_points: None,
            visibility: Default::default(),
            composite_axis: None,
        };
        let contract = ModelContract {
            alignment: 256,
            tensors: vec![
                entry(
                    "leaf",
                    Expr::Cast {
                        src: Box::new(Expr::Src("stored".into())),
                        to: Encoding::Raw(DType::F32),
                        chunks: 0,
                    },
                ),
                entry(
                    "chained",
                    Expr::Cast {
                        src: Box::new(Expr::Out("leaf".into())),
                        to: Encoding::Raw(DType::F32),
                        chunks: 0,
                    },
                ),
            ],
            groups: Vec::new(),
            factors: Default::default(),
        };

        assert!(
            residue_of(&contract, "leaf").is_some(),
            "a cast of one stored tensor is a plane this arm can land by itself"
        );
        assert!(
            residue_of(&contract, "chained").is_none(),
            "an entry that names another entry is a chain, and the cold path is what \
             runs chains"
        );
        assert!(
            residue_of(&contract, "nowhere").is_none(),
            "a plane the contract does not declare is not a residue at all"
        );
    }

    fn the_store_is_laid_out_aligned_disjoint_and_in_plan_order() {
        let trace = poem_compiler::catalog::deployment("qwen35(size=d0p8b)-bf16-kv-bf16")
            .expect("the catalog ships the deployment")
            .trace(Platform::Metal);
        let places = places(&trace).expect("every param of a bf16 deployment has an element size");

        assert_eq!(places.len(), trace.params.len());
        let mut end = 0u64;
        for (place, param) in places.iter().zip(&trace.params) {
            assert!(
                place.offset >= end,
                "`{}` overlaps its predecessor",
                param.name
            );
            assert_eq!(place.offset % ALIGN, 0, "`{}` is misaligned", param.name);
            assert!(place.bytes > 0, "`{}` reserves nothing", param.name);
            end = place.offset + place.reserved;
        }

        assert_eq!(places[0].offset, 0);
        assert_eq!(places[0].rows, 248_320);
        assert_eq!(places[0].width, 1024);
        assert_eq!(places[0].bytes, 248_320 * 1024 * 2);
    }
}

/// The bytes each window over a weight of `bytes` read in place spans:
/// the whole weight where it fits `most`, else the most whole `grain`s
/// (an entry group a window must not cut) that do.
fn window_span(bytes: u64, grain: Option<u64>, most: u64) -> Result<u64> {
    let span = match grain {
        Some(grain) if grain > 0 && bytes > most => most / grain * grain,
        _ => bytes,
    };
    if span == 0 {
        return Err(Fault::Ceiling {
            what: "bytes of one entry of a weight read in place, in one buffer",
            need: grain.unwrap_or(bytes),
            have: most,
        });
    }
    Ok(span)
}

/// The windows `(start, len)` a weight of `bytes` is read through, each
/// `span` bytes but the last: one window of no bytes for an empty weight.
fn window_spans(bytes: u64, span: u64) -> Vec<(u64, u64)> {
    if bytes == 0 {
        return vec![(0, 0)];
    }
    (0..bytes.div_ceil(span))
        .map(|k| (k * span, span.min(bytes - k * span)))
        .collect()
}

#[cfg(test)]
mod windows_in_place {
    use super::{window_span, window_spans};

    #[test]
    fn a_weight_past_one_buffer_is_read_through_windows_of_whole_entries() {
        const GIB: u64 = 1 << 30;
        // RDMA's stage 0: layer 1's Engram codes, a block of one 256-byte
        // row, under a device that binds 86.6 GB in one buffer.
        let bytes = 384_006_168 * 256;
        let most = 86_586_540_032 - 2 * 16384;
        let span = window_span(bytes, Some(256), most).expect("a row fits a buffer");
        assert!(span <= most && span.is_multiple_of(256) && span > most - 256);
        let spans = window_spans(bytes, span);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans.iter().map(|(_, len)| len).sum::<u64>(), bytes);
        assert!(spans.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
        assert!(spans.iter().all(|(start, _)| start % 256 == 0));
        // A weight that fits is one window, whatever its grain.
        assert_eq!(window_span(6 * GIB, Some(7), most).unwrap(), 6 * GIB);
        assert_eq!(window_spans(6 * GIB, 6 * GIB), vec![(0, 6 * GIB)]);
        // No grain past the ceiling: one window (the device then refuses it).
        assert_eq!(window_span(bytes, None, most).unwrap(), bytes);
        // An entry wider than a buffer is refused.
        assert!(window_span(bytes, Some(most + 1), most).is_err());
        // An expert bank: entries of a group, whole groups a window.
        let group = 3 * 1_000_000;
        let span = window_span(10 * group + 5, Some(group), 4 * group + 1).unwrap();
        assert_eq!(span, 4 * group);
        assert_eq!(
            window_spans(10 * group + 5, span),
            vec![
                (0, 4 * group),
                (4 * group, 4 * group),
                (8 * group, 2 * group + 5)
            ]
        );
    }
}

#[cfg(test)]
mod shares {
    use std::path::Path;

    use checkpoint::contract::{Expr, ModelContract, Partition, TensorContract};
    use checkpoint::executor::Execution;
    use checkpoint::file::zt;
    use checkpoint::plan::{StorageTarget, compile};
    use checkpoint::types::{BackendKind, DType, Encoding};

    use super::{ALIGN, Share, Shared, seat_share, share_of, unshared};

    fn rank(rank: u32) -> Partition {
        Partition::new(rank, 2)
    }

    #[test]
    fn a_contiguous_outer_axis_shard_is_read_in_place_at_the_ranks_byte_offset() {
        // DeepSeek-V4.1-Flash's `layers.N.attn.q_up`: u4g64 codes stored
        // [32768, 1280] (20971520 bytes), its bf16 scales [32768, 20], each
        // cut on its rows; the plane lies at a 256-aligned offset.
        let codes = Expr::src("q_up").shard(0);
        let scales = Expr::src("q_up.scales").shard(0);
        let offset = 4096 * ALIGN;
        for (r, at) in [(0, 0), (1, 10_485_760)] {
            let share = share_of(&codes, "q_up", &[32768, 1280], 20_971_520, rank(r))
                .expect("a row cut of u4 codes is a byte range");
            assert_eq!(share.bytes(), 10_485_760);
            assert_eq!(share.contiguous(), Some(at));
            assert_eq!(
                seat_share(&share, offset, false),
                Shared::InPlace(offset + at)
            );
            // A streamed weight's share of one run is read in place too.
            assert_eq!(
                seat_share(&share, offset, true),
                Shared::InPlace(offset + at)
            );
        }
        let share = share_of(&scales, "q_up.scales", &[32768, 20], 1_310_720, rank(1))
            .expect("a row cut of bf16 scales is a byte range");
        assert_eq!(
            seat_share(&share, offset, false),
            Shared::InPlace(offset + 655_360)
        );
        // A routed bank's MXFP4 codes cut on the experts' rows of one expert
        // are as contiguous where the bank holds one expert.
        let bank = Expr::src("bank").shard(1);
        let share = share_of(&bank, "bank", &[1, 64, 64], 2048, rank(1)).expect("a byte range");
        assert_eq!(share.contiguous(), Some(1024));
        // One run off the alignment (an attention sink of 64 bf16 rows, rank
        // 1's 64 bytes in) is gathered: a matrix operand wants 256. A streamed
        // one is filled into the cache's slots.
        let sink = Expr::src("sink").shard(0);
        let share = share_of(&sink, "sink", &[64], 128, rank(1)).expect("a byte range");
        assert_eq!(share.contiguous(), Some(64));
        assert_eq!(
            seat_share(&share, offset, false),
            Shared::Gathered(vec![(offset + 64, 64)])
        );
        assert_eq!(seat_share(&share, offset, true), Shared::Filled);
    }

    /// A strided share is the rank's bytes exactly: the ones the cold road's
    /// executor lands for the same contract, out of the same file.
    #[test]
    fn a_strided_shard_gathers_exactly_the_ranks_bytes() {
        let dir = std::env::temp_dir().join(format!("pie_metal_shares_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let path = dir.join("planes.zt");
        // Two bf16 planes, [8, 8], each element its own index.
        let whole: Vec<u8> = (0u16..64).flat_map(|v| v.to_le_bytes()).collect();
        let mut writer = ztensor::Writer::create(&path).expect("a scratch file");
        for name in ["down", "gate_up"] {
            writer
                .add(name, vec![8u64, 8], ztensor::Leaf::BF16, &whole)
                .expect("a bf16 plane");
        }
        writer.finish().expect("the file closes");
        // `down` cut on its inner axis (a row's columns), `gate_up` two
        // legs of rows each cut apart, as the shared expert's are.
        let down = Expr::src("down").shard(1);
        let gate_up = Expr::concat(
            0,
            vec![
                Expr::src("gate_up").slice(0, 0, 4).shard(0),
                Expr::src("gate_up").slice(0, 4, 4).shard(0),
            ],
        );
        let contract = ModelContract {
            alignment: 256,
            tensors: vec![
                TensorContract::inferred("down", down.clone(), Encoding::Raw(DType::Bf16)),
                TensorContract::inferred("gate_up", gate_up.clone(), Encoding::Raw(DType::Bf16)),
            ],
            groups: Vec::new(),
            factors: Default::default(),
        };
        let metadata = zt::parse(&path).expect("the scratch file parses");
        for r in 0..2 {
            let target = StorageTarget::for_backend(BackendKind::Metal, r, 2);
            let plan = compile(&metadata, &contract, target).expect("the cut compiles");
            let landed = Execution::new(&plan, &dir)
                .run()
                .expect("the cold road lands");
            for (name, expr) in [("down", &down), ("gate_up", &gate_up)] {
                let share = share_of(expr, name, &[8, 8], 128, rank(r)).expect("runs of the plane");
                assert_eq!(share.contiguous(), None, "`{name}` is strided");
                let cold = landed
                    .tensors
                    .iter()
                    .find(|(landed, _)| landed.as_str() == name)
                    .map(|(_, bytes)| bytes.to_vec())
                    .expect("the cold road lands it");
                assert_eq!(share.gather(&whole), cold, "rank {r}'s `{name}`");
                // Seated, the runs are the plane's, at its offset, in order.
                let Shared::Gathered(runs) = seat_share(&share, 512, false) else {
                    panic!("`{name}` is gathered");
                };
                let read: Vec<u8> = runs
                    .iter()
                    .flat_map(|&(at, len)| {
                        whole[(at - 512) as usize..(at - 512 + len) as usize].to_vec()
                    })
                    .collect();
                assert_eq!(read, cold);
            }
        }
        // By hand: rank 1 of `down` reads the last 8 bytes of each 16-byte
        // row; of `gate_up`, rows 2..4 of the first leg and 6..8 of the
        // second.
        let down = share_of(&down, "down", &[8, 8], 128, rank(1)).expect("runs");
        assert_eq!(
            down.spans().collect::<Vec<_>>(),
            (0..8).map(|row| (row * 16 + 8, 8)).collect::<Vec<_>>()
        );
        let gate_up = share_of(&gate_up, "gate_up", &[8, 8], 128, rank(1)).expect("runs");
        assert_eq!(
            gate_up.spans().collect::<Vec<_>>(),
            vec![(32, 32), (96, 32)]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The weight cache's plane of a routed bank a rank holds a strided
    /// share of: each entry (an expert, or a piece of its rows) is filled
    /// from the runs of the stored bank its bytes of the share lie in, back
    /// to back into its slot, and the slot then holds exactly the rank's
    /// bytes of that entry. At one rank an entry is the one run it was.
    #[test]
    fn a_multi_run_entry_fills_a_slot_with_exactly_the_ranks_bytes() {
        use crate::store::streamed::{FileRun, Plane};
        // A bank of 4 experts of 8 rows of 64 one-byte codes, each byte its
        // own (mod 251, so neighbours differ).
        let (experts, rows, cols) = (4u64, 8u64, 64u64);
        let whole: Vec<u8> = (0..experts * rows * cols)
            .map(|i| (i % 251) as u8)
            .collect();
        let file_at = 4096u64;
        let mut file = vec![0xAAu8; file_at as usize];
        file.extend_from_slice(&whole);
        file.extend_from_slice(&[0x55; 512]);
        // DeepSeek-V4.1-Flash's two cuts of a routed bank: `down` on each
        // row's columns, `gate_up` two legs of an expert's rows, each cut.
        let down = Expr::src("bank").shard(2);
        let gate_up = Expr::concat(
            1,
            vec![
                Expr::src("bank").slice(1, 0, 4).shard(1),
                Expr::src("bank").slice(1, 4, 4).shard(1),
            ],
        );
        for (cut, expr) in [("down", &down), ("gate_up", &gate_up)] {
            for r in 0..2 {
                let share = share_of(
                    expr,
                    "bank",
                    &[experts, rows, cols],
                    whole.len() as u64,
                    rank(r),
                )
                .expect("runs of the bank");
                let local = share.gather(&whole);
                let (local_rows, row) = match cut {
                    "down" => (rows, cols / 2),
                    _ => (rows / 2, cols),
                };
                for pieces in [1u32, 2] {
                    let piece_rows = local_rows / u64::from(pieces);
                    let plane = Plane {
                        param: 0,
                        atom: 0,
                        entries: experts as u32 * pieces,
                        stride: local_rows * row,
                        pieces,
                        piece: piece_rows * row,
                        piece_rows: piece_rows as u32,
                        at: 0,
                        bytes: experts * local_rows * row,
                        counts: true,
                        share: Some(share.clone()),
                    };
                    for entry in 0..plane.entries {
                        // The fill as the cache states it: file runs, a slot apart.
                        let mut runs = Vec::new();
                        for (from, into, len) in plane.file_runs(entry) {
                            FileRun::push(&mut runs, file_at + from, into, len);
                        }
                        let mut slot = vec![0u8; plane.piece as usize];
                        for run in &runs {
                            for k in 0..run.count {
                                let from = (run.from + k * run.len) as usize;
                                let to = (run.to + k * run.stride) as usize;
                                slot[to..to + run.len as usize]
                                    .copy_from_slice(&file[from..from + run.len as usize]);
                            }
                        }
                        let at = (u64::from(entry / pieces) * plane.stride
                            + u64::from(entry % pieces) * plane.piece)
                            as usize;
                        assert_eq!(
                            slot,
                            local[at..at + plane.piece as usize],
                            "`{cut}` rank {r}, {pieces} piece(s), entry {entry}"
                        );
                    }
                }
            }
        }
        // At one rank (no share) an entry is the one run it always was.
        let plane = Plane {
            param: 0,
            atom: 0,
            entries: 8,
            stride: 1024,
            pieces: 2,
            piece: 512,
            piece_rows: 4,
            at: 0,
            bytes: 4096,
            counts: true,
            share: None,
        };
        assert_eq!(plane.file_runs(0), vec![(0, 0, 512)]);
        assert_eq!(plane.file_runs(3), vec![(1024 + 512, 0, 512)]);
    }

    #[test]
    fn a_share_no_byte_range_names_is_refused_by_name() {
        // A cast reads no byte range of the stored plane.
        let cast = Expr::src("w").cast(Encoding::Raw(DType::F32)).shard(0);
        let why = share_of(&cast, "w", &[4, 4], 32, Partition::new(0, 2)).expect_err("a cast");
        assert!(why.contains("Cast"), "{why}");
        // Nor does an expert-parallel rank's slots.
        let slots = Expr::src("bank").experts(4, 2).shard(1);
        let why =
            share_of(&slots, "bank", &[4, 4, 4], 128, Partition::new(0, 2)).expect_err("experts");
        assert!(why.contains("Experts"), "{why}");
        // A cut tp_size does not divide.
        let odd = Expr::src("w").shard(0);
        assert!(share_of(&odd, "w", &[3, 4], 24, Partition::new(0, 2)).is_err());
        // A cut inside a byte of u4 codes (one column of 4-bit codes).
        let narrow = Expr::src("w").shard(1);
        let why = share_of(&narrow, "w", &[4, 2], 4, Partition::new(1, 2)).expect_err("a nibble");
        assert!(why.contains("inside a byte"), "{why}");
        // A routed bank the cache streams, cut inside each expert, as
        // DeepSeek-V4.1-Flash's `mlp.down` is at TP=2: filled into the
        // cache's slots, an entry's runs at a time.
        let down = Expr::src("down").shard(2);
        let share = share_of(&down, "down", &[4, 8, 64], 1024, Partition::new(1, 2))
            .expect("runs of the bank");
        assert_eq!(
            share,
            Share {
                outer: 32,
                pitch: 32,
                runs: vec![(16, 16)]
            }
        );
        assert_eq!(seat_share(&share, 0, true), Shared::Filled);
        // The load's refusal names the plane, the rank and the artifact.
        let fault = unshared(
            "layers.8.mlp.down",
            (1, 2),
            Path::new("/models/dsv41.zt"),
            &why,
        )
        .to_string();
        for named in ["`layers.8.mlp.down`", "rank 1 of 2", "/models/dsv41.zt"] {
            assert!(fault.contains(named), "{fault}");
        }
    }
}
