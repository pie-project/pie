#![allow(unsafe_code)]
use crate::kernels_cuda::Tensor;
use poem_compiler::ArenaMap;
use poem_exec::store::arena::rect;
use poem_ir::ValueId;

use crate::error::{Fault, Result};
use crate::run::SlotTable;
use crate::store::Pools;

use std::sync::{Arc, Mutex};

/// A fire's activation: the span under the state pool's end
/// ([`Pools::activation_base`]), backed as far as the load's fires reach.
#[derive(Debug)]
pub struct Arena {
    committed: u64,
    reserved: u64,
    /// The activation rungs (SPEC decision 6): for fires of at most so many
    /// tokens (and lanes), the carve laid out for them, smallest first.
    /// Each lies at the reservation's end, so a rung's fires touch only the
    /// top of the span and state may take what lies under it.
    rungs: Vec<(u32, ArenaMap)>,
    /// The lanes every fire carves for, whatever its own: a fire that
    /// replays a recorded body lays its lane tables at the body's capacity
    /// (`window::lane_capacity`), so its carve is the smallest rung's that
    /// holds that many lanes. 0 where fires carve for their own lanes.
    lane_reach: u32,
    /// The bytes kept at the reservation's end above every carve: a load
    /// that keeps rings lays its fires' own-row pages there
    /// (`store::OwnRows`).
    top: u64,
    /// The carves fires have laid, by what decides one: a fire's slots are
    /// a function of its map, the span's base and its rows alone, so a fire
    /// of a shape seen before takes its table again rather than walking
    /// every value of the trace. Emptied wherever the rungs change.
    carved: Mutex<Vec<(CarveKey, Arc<SlotTable>)>>,
}

/// What decides a carve: the map laid (by address, with its size as a
/// check), the span's base it lies at, and the fire's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CarveKey {
    map: usize,
    bytes: u64,
    values: usize,
    base: u64,
    rows: poem_compiler::FireRows,
}

/// The carves kept: a load serves a handful of buckets and lane counts.
const CARVES_KEPT: usize = 32;

impl Arena {
    /// `bytes`, the most any arena map this load carves asks for: what the
    /// pool was reserved its activation chunks for.
    #[must_use]
    pub fn reserve(bytes: u64) -> Arena {
        Arena {
            committed: 0,
            reserved: bytes,
            rungs: Vec::new(),
            lane_reach: 0,
            top: 0,
            carved: Mutex::new(Vec::new()),
        }
    }

    /// With `bytes` of the reservation's end kept above every carve.
    #[must_use]
    pub fn keeping_top(mut self, bytes: u64) -> Arena {
        self.top = bytes;
        self.forget_carves();
        self
    }

    /// Every fire of this load carves for `lanes` lanes at least: what the
    /// rungs state to the runtime follows the carve a fire really lays.
    pub fn reach_lanes(&mut self, lanes: u32) {
        self.lane_reach = lanes;
    }

    /// With `rungs`, each a carve no larger than the reservation, smallest
    /// first: a fire carves the smallest that holds it, at the
    /// reservation's end ([`Arena::fire_slots`]).
    #[must_use]
    pub fn with_rungs(mut self, mut rungs: Vec<(u32, ArenaMap)>) -> Arena {
        rungs.retain(|(_, map)| map.bytes + self.top <= self.reserved);
        rungs.sort_by_key(|&(tokens, _)| tokens);
        self.rungs = rungs;
        self.forget_carves();
        self
    }

    /// Whether this load lays carves at the reservation's end.
    #[must_use]
    pub fn has_rungs(&self) -> bool {
        !self.rungs.is_empty()
    }

    /// Total activation bytes reserved for this arena (including `top`).
    #[must_use]
    pub const fn reserved_bytes(&self) -> u64 {
        self.reserved
    }

    /// Replaces the activation rung maps after a step-boundary `.piepack` reload
    /// (keeping only rungs that fit within the existing reservation), returning
    /// the previous rung table for transactional rollback on re-arm failure.
    pub fn replace_rungs(&mut self, mut rungs: Vec<(u32, ArenaMap)>) -> Vec<(u32, ArenaMap)> {
        rungs.retain(|(_, map)| map.bytes + self.top <= self.reserved);
        rungs.sort_by_key(|&(tokens, _)| tokens);
        self.forget_carves();
        std::mem::replace(&mut self.rungs, rungs)
    }

    /// Each rung's tokens and the bytes of the span under what a fire of
    /// it takes at the top (its carve, or `forked`'s where a fire that forks
    /// is wider) that state may take at that rung: no more than the prefix
    /// backed from the span's start ([`Arena::ensure`]), so state never
    /// lands where nothing is backed.
    ///
    /// A wider rung never states more under it than a narrower one: the
    /// arena's packer can lay a wider fire in less (a readout slot that
    /// fits a gap only the wider fire's token rows leave), so each rung
    /// states the widest carve of its own and every narrower rung's.
    #[must_use]
    pub fn rungs(&self, forked: Option<&ArenaMap>) -> Vec<(u32, u64)> {
        let mut widest = 0u64;
        self.rungs
            .iter()
            .map(|(tokens, _)| {
                // The carve a fire cut to this rung lays: the smallest
                // rung's that holds its tokens and the lanes it carves
                // for, the whole arena past every rung
                // ([`Arena::fire_slots`]).
                let carve = self
                    .rungs
                    .iter()
                    .find(|(rung, _)| rung >= tokens && *rung >= self.lane_reach)
                    .map_or(self.reserved - self.top, |(_, map)| map.bytes);
                widest = widest.max(carve);
                let bytes = widest.max(forked.map_or(0, |forked| forked.bytes)) + self.top;
                (
                    *tokens,
                    self.reserved.saturating_sub(bytes).min(self.committed),
                )
            })
            .collect()
    }

    /// The rung a fire of `tokens` tokens and `lanes` lanes carves (its
    /// tokens; `top` where it carves the whole arena) and the bytes of the
    /// span under that carve, as [`Arena::rungs`] states them.
    #[must_use]
    pub fn rung_of(
        &self,
        forked: Option<&ArenaMap>,
        tokens: u64,
        lanes: u64,
        top: u32,
    ) -> (u32, u64) {
        self.rungs(forked)
            .into_iter()
            .find(|&(rung, _)| u64::from(rung) >= tokens && u64::from(rung) >= lanes)
            .unwrap_or((top, 0))
    }

    /// Every rung's tokens and the bytes under its carve, the whole arena's
    /// (`top` tokens, nothing under it) last.
    #[must_use]
    pub fn every_rung(&self, forked: Option<&ArenaMap>, top: u32) -> Vec<(u32, u64)> {
        let mut rungs = self.rungs(forked);
        rungs.push((top, 0));
        rungs
    }

    /// The bytes of the span a fire of `tokens` tokens and `lanes` lanes
    /// carves (its rung's carve, or `forked`'s where a fire that forks is
    /// wider; the whole reservation past every rung): what the span must be
    /// backed to before the fire runs ([`Arena::ensure`]).
    #[must_use]
    pub fn carve_of(&self, forked: Option<&ArenaMap>, tokens: u64, lanes: u64) -> u64 {
        let carve = self
            .rungs
            .iter()
            .find(|(rung, _)| {
                u64::from(*rung) >= tokens && u64::from(*rung) >= lanes && *rung >= self.lane_reach
            })
            .map_or(self.reserved - self.top, |(_, map)| map.bytes);
        carve.max(forked.map_or(0, |forked| forked.bytes)) + self.top
    }

    /// No smaller rung: every fire's arena at the span's start.
    pub fn drop_rungs(&mut self) {
        self.rungs.clear();
        self.forget_carves();
    }

    /// The reservation's bytes: the most any carve this load lays asks for.
    #[must_use]
    pub fn reserved(&self) -> u64 {
        self.reserved
    }

    pub fn ensure(&mut self, pools: &mut Pools, bytes: u64) -> Result<()> {
        if bytes <= self.committed {
            return Ok(());
        }
        pools.hold_activation(bytes, false)?;
        self.committed = bytes;
        Ok(())
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.committed
    }

    pub fn slots(
        &self,
        pools: &Pools,
        map: &ArenaMap,
        rows: poem_compiler::FireRows,
    ) -> Result<Arc<SlotTable>> {
        self.carved(pools.activation_base(), map, rows)
    }

    /// `map`'s carve at `base` for `rows`, laid once for each such fire.
    fn carved(
        &self,
        base: u64,
        map: &ArenaMap,
        rows: poem_compiler::FireRows,
    ) -> Result<Arc<SlotTable>> {
        let key = CarveKey {
            map: std::ptr::from_ref(map) as usize,
            bytes: map.bytes,
            values: map.placements.len(),
            base,
            rows,
        };
        let mut carved = self
            .carved
            .lock()
            .expect("the arena's carve cache poisoned");
        if let Some(at) = carved.iter().position(|(seen, _)| *seen == key) {
            return Ok(Arc::clone(&carved[at].1));
        }
        let table = Arc::new(carve(base, map, rows)?);
        if carved.len() == CARVES_KEPT {
            carved.remove(0);
        }
        carved.push((key, Arc::clone(&table)));
        Ok(table)
    }

    fn forget_carves(&mut self) {
        self.carved
            .get_mut()
            .expect("the arena's carve cache poisoned")
            .clear();
    }

    /// A fire's slots: `map` (the arena in order, or the forked one) as
    /// laid at the span's start, or, where this load states rungs, the
    /// smallest rung's carve that holds `rows` (a fire that forks keeps its
    /// own) at the reservation's end. The place each carve takes is fixed,
    /// so a body recorded at any rung stays good at every rung its fire
    /// fits.
    pub fn fire_slots(
        &self,
        pools: &Pools,
        map: &ArenaMap,
        forked: bool,
        rows: poem_compiler::FireRows,
        present: &[u32],
    ) -> Result<Arc<SlotTable>> {
        if self.rungs.is_empty() {
            return self.slots(pools, map, rows);
        }
        let chosen = if forked {
            map
        } else {
            self.rung_for(rows, present).unwrap_or(map)
        };
        let base = pools.activation_base() + self.reserved.saturating_sub(self.top + chosen.bytes);
        self.carved(base, chosen, rows)
    }

    /// The narrowest rung that holds a fire of `rows` whose classes are
    /// `present`: wide enough, and carved for every class the fire runs. The
    /// one-token rung keeps the decode classes alone, and a one-token fire of
    /// another class (a prefill of one row) reads values only it would hold.
    fn rung_for(&self, rows: poem_compiler::FireRows, present: &[u32]) -> Option<&ArenaMap> {
        rung_for(&self.rungs, rows, present)
    }

    /// Reads `into.len()` bytes at `at` on `stream` (the shell's own), and
    /// waits for it. Not on the legacy stream: that waits on every blocking
    /// stream of the context, a peer rank's on the same device too, and a
    /// peer spinning in its next step's collective waits on this rank's
    /// launch, which queues behind the legacy copy.
    pub fn read(
        &self,
        pools: &Pools,
        stream: *mut core::ffi::c_void,
        at: u64,
        into: &mut [u8],
    ) -> Result<()> {
        let base = pools.activation_base();
        let offset = at.checked_sub(base).ok_or(Fault::Ceiling {
            what: "bytes into the arena",
            need: at,
            have: base,
        })?;
        let backed = self.committed;
        if offset.saturating_add(into.len() as u64) > backed {
            return Err(Fault::Ceiling {
                what: "bytes into the arena's committed prefix",
                need: offset.saturating_add(into.len() as u64),
                have: backed,
            });
        }
        #[cfg(feature = "device")]
        {
            use crate::device::rt;
            // SAFETY: `at..at + len` lies inside the committed prefix, and
            // `stream` is the caller's live stream of this device.
            unsafe {
                crate::device::ctx::check(
                    "cudaMemcpyAsync",
                    rt::cudaMemcpyAsync(
                        into.as_mut_ptr().cast(),
                        at as *const core::ffi::c_void,
                        into.len(),
                        rt::cudaMemcpyKind::cudaMemcpyDeviceToHost,
                        stream.cast(),
                    ),
                )?;
            }
            crate::device::ctx::sync(stream)
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = (stream, into);
            Err(Fault::Runtimeless)
        }
    }
}

/// `map`'s slots for a fire of `rows`, each value's rectangle at its
/// place. A rectangle past the bytes the map laid its slot for is refused
/// by name before anything is written: a carve wider than the layout (more
/// rows, more lanes) would land its rows in a neighbour's value.
pub fn carve(base: u64, map: &ArenaMap, rows: poem_compiler::FireRows) -> Result<SlotTable> {
    let mut cells: Vec<Option<Tensor>> = Vec::with_capacity(map.placements.len());
    for value in 0..map.placements.len() {
        let value = ValueId(value as u32);
        let Some(rect) = rect(map, value, rows) else {
            cells.push(None);
            continue;
        };
        let laid = map.placements[map.root(value).0 as usize].bytes();
        if rect.bytes > laid {
            return Err(Fault::Overcarved {
                value: value.0,
                rows: rect.rows,
                need: rect.bytes,
                laid,
            });
        }
        cells.push(Some(Tensor::new(
            base + rect.offset,
            rect.rows,
            rect.width,
            rect.dtype,
        )));
    }
    let cover_scratch = map
        .cover_scratch
        .iter()
        .map(|s| (s.cover, base + s.offset, s.bytes))
        .collect();
    Ok(SlotTable {
        slots: cells,
        cover_scratch,
    })
}

fn rung_for<'a>(
    rungs: &'a [(u32, ArenaMap)],
    rows: poem_compiler::FireRows,
    present: &[u32],
) -> Option<&'a ArenaMap> {
    rungs
        .iter()
        .find(|(tokens, map)| {
            u64::from(*tokens) >= rows.tokens
                && u64::from(*tokens) >= rows.lanes
                && map
                    .classes
                    .as_ref()
                    .is_none_or(|kept| present.iter().all(|&class| kept.contains(class as usize)))
        })
        .map(|(_, rung)| rung)
}

#[cfg(test)]
mod tests {
    use poem::Platform;
    use poem_compiler::{Budget, DeviceProfile, compile};

    use super::*;

    const DEPLOYMENT: &str = "qwen35(size=d0p8b)-bf16-kv-bf16";

    fn compiled() -> (poem_ir::Trace, poem_compiler::CompiledModel) {
        let trace = poem_compiler::catalog::deployment(DEPLOYMENT)
            .expect("the catalog ships the smoke's deployment")
            .trace(Platform::Cuda);
        let compiled = compile(&trace, &Budget::new(4, 64), &DeviceProfile::default())
            .expect("the smoke's deployment bakes");
        (trace, compiled)
    }

    /// A load whose fires replay bodies carves every rung's fire for the
    /// body's lane capacity: what a rung states state may take is what lies
    /// under that wider carve, nothing where no rung holds the lanes.
    #[test]
    fn a_rung_lends_state_only_under_the_carve_its_fires_lay() {
        let map = |bytes| ArenaMap {
            placements: Vec::new(),
            spans: Vec::new(),
            live_in: Vec::new(),
            cover_scratch: Vec::new(),
            bytes,
            classes: None,
        };
        let mut arena = Arena::reserve(3000).with_rungs(vec![(256, map(1000)), (1024, map(2000))]);
        arena.committed = 3000;
        assert_eq!(arena.rungs(None), vec![(256, 2000), (1024, 1000)]);
        arena.reach_lanes(1024);
        assert_eq!(arena.rungs(None), vec![(256, 1000), (1024, 1000)]);
        assert_eq!(arena.carve_of(None, 1, 1), 2000);
        arena.reach_lanes(2048);
        assert_eq!(arena.rungs(None), vec![(256, 0), (1024, 0)]);
        assert_eq!(arena.carve_of(None, 1, 1), 3000);
    }

    /// The one-token rung keeps the decode classes alone
    /// (`arena_decode_rung`): a one-token fire of another class (a prefill
    /// of one row, a regime split's twin arm) takes the next rung that holds
    /// its class, never one whose carve elided the values it reads.
    #[test]
    fn a_one_token_fire_of_another_class_never_takes_the_decode_rung() {
        let map = |bytes, classes: Option<poem_ir::ClassSet>| ArenaMap {
            placements: Vec::new(),
            spans: Vec::new(),
            live_in: Vec::new(),
            cover_scratch: Vec::new(),
            bytes,
            classes,
        };
        let decode = poem_ir::ClassSet::of(16..32usize);
        let rungs = vec![(1, map(100, Some(decode))), (8, map(200, None))];
        let one = poem_compiler::FireRows::text_only(1, 1);
        let bytes = |present: &[u32]| super::rung_for(&rungs, one, present).map(|m| m.bytes);
        assert_eq!(
            bytes(&[16]),
            Some(100),
            "a decode fire takes the decode rung"
        );
        assert_eq!(
            bytes(&[16, 20]),
            Some(100),
            "every class it runs is a decode class"
        );
        assert_eq!(
            bytes(&[0]),
            Some(200),
            "a one-row prefill takes the next rung"
        );
        assert_eq!(
            bytes(&[16, 0]),
            Some(200),
            "one class outside the carve is enough"
        );
        let none = vec![(1, map(100, Some(poem_ir::ClassSet::of(16..32usize))))];
        assert_eq!(
            super::rung_for(&none, one, &[0]).map(|m| m.bytes),
            None,
            "no rung holds it: the fire lays the whole arena"
        );
    }

    /// A wider rung whose carve the packer laid in less than a narrower
    /// one's (gpt-oss-20b: 1767 MB at 8192 tokens, 1731 MB at 15025) states
    /// no more under it than the narrower: the runtime's rungs ascend.
    #[test]
    fn a_wider_rung_never_states_more_under_it_than_a_narrower() {
        let map = |bytes| ArenaMap {
            placements: Vec::new(),
            spans: Vec::new(),
            live_in: Vec::new(),
            cover_scratch: Vec::new(),
            bytes,
            classes: None,
        };
        let mut arena = Arena::reserve(3000).with_rungs(vec![
            (256, map(1000)),
            (512, map(2000)),
            (1024, map(1500)),
        ]);
        arena.committed = 3000;
        assert_eq!(
            arena.rungs(None),
            vec![(256, 2000), (512, 1000), (1024, 1000)]
        );
        // A fire still lays its own rung's carve.
        assert_eq!(arena.carve_of(None, 1024, 1), 1500);
    }

    #[test]
    fn the_carve_fits_the_allocation_it_asks_for() {
        let (_, compiled) = compiled();
        let slots = carve(
            0,
            &compiled.arena,
            poem_compiler::FireRows::text_only(64, 4),
        )
        .expect("a fire at the arena's own ceilings carves");
        for handle in slots.slots.iter().flatten() {
            let end = handle.ptr
                + handle.elements() * poem_compiler::arena::elem_bytes(handle.dtype).unwrap_or(0);
            assert!(
                end <= compiled.arena.bytes,
                "a rectangle ending at {end} in an arena of {} bytes",
                compiled.arena.bytes
            );
        }
    }

    /// A fire carved at twice the lanes the arena was laid for (a body's
    /// lane capacity against `max_lanes`-laid slots) is refused by name
    /// before a slot is handed out, not written past its value's slot into
    /// its neighbour's: two lane values, the second laid right after the
    /// first, as `m`'s two halves were.
    #[test]
    fn a_carve_past_the_laid_lanes_is_refused() {
        use poem_compiler::arena::{Placement, RowExpr};
        const MAX_LANES: u64 = 8;
        let lane_value = |offset: u64| Placement::Arena {
            offset,
            bytes: MAX_LANES * 64 * 4,
            rows: RowExpr::Lanes,
            width: 64,
            dtype: poem_ir::Dtype::F32,
        };
        let laid = MAX_LANES * 64 * 4;
        let map = ArenaMap {
            placements: vec![lane_value(0), lane_value(laid)],
            spans: vec![None, None],
            live_in: vec![poem_ir::ClassSet::default(); 2],
            cover_scratch: Vec::new(),
            bytes: 2 * laid,
            classes: None,
        };
        let refused = carve(
            0,
            &map,
            poem_compiler::FireRows::text_only(64, 2 * MAX_LANES),
        )
        .expect_err("twice the laid lanes");
        assert!(
            matches!(refused, Fault::Overcarved { value: 0, rows: 16, need, laid: at } if need == 2 * at),
            "{refused}"
        );
        let slots = carve(0, &map, poem_compiler::FireRows::text_only(64, MAX_LANES))
            .expect("the laid lanes carve");
        assert_eq!(slots.slots.iter().flatten().count(), 2);
    }
}
