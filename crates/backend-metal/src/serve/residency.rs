//! The shell's pool residency: the activation rung and its span, evacuation
//! and repointing, slot and record copies, and the host and disk tiers.

use super::*;

impl Shell {
    /// See `Engine::set_rung`: a raise backs the carve of `to` before any
    /// fire of it, refused as [`Fault::Refused`]; a lower gives back the
    /// carve above it. Either way, where the rung's staged regions move,
    /// every frame drains first: the new rung's regions lie over the old
    /// rung's carve.
    #[allow(unsafe_code)]
    pub fn set_rung(&mut self, from: u32, to: u32) -> Result<()> {
        let reach = self.span_for(to)?;
        if crate::diag::on().tier_trace {
            eprintln!(
                "residency: rung {from} -> {to}, the carve {reach} bytes from the span's top \
                 (span backed {})",
                self.pools.span_held_bytes()
            );
        }
        if to >= from {
            self.pools.cover(reach)?;
        }
        let index = self.arena.index(to);
        let moved = index != self.arena.current();
        if moved || to < from {
            self.drain()?;
        }
        // A refused move leaves the rung as it was: the runtime keeps `from`
        // on a refusal (`lower_refused`), so a switch made before a step that
        // failed is undone, or Metal would stage in `to`'s regions while the
        // runtime cuts fires to `from` (the M1 stress: "this fire wants 2
        // token rows ... the load reserved 1" at rung 2).
        let left = self.arena.current();
        // No fire the pipeline walk prepares runs: a raise of it leaves its
        // staged regions' bytes alone, which zeroing would back for good.
        let zeroed = !self.warming;
        if moved {
            if let Err(fault) = host_rung(
                &self.pools,
                &mut self.inputs,
                &mut self.readout,
                left,
                false,
                zeroed,
            ) {
                self.rehost(left);
                return Err(fault);
            }
            // What the fires mapped at the rung left lies where its regions
            // did: given back, the next fire maps what it touches at `to`'s.
            // SAFETY: drained above, on the one thread that submits.
            if let Err(fault) = unsafe { self.pools.untouch() } {
                self.rehost(left);
                return Err(fault);
            }
            self.arena.set_current(to);
            if let Err(fault) = host_rung(
                &self.pools,
                &mut self.inputs,
                &mut self.readout,
                index,
                true,
                zeroed,
            ) {
                self.unswitch(from, index, left);
                return Err(fault);
            }
        }
        if to >= from {
            self.rung = to;
            return Ok(());
        }
        // SAFETY: drained just above, on the one thread that submits; the
        // runtime lowers only once every fire wider than `to` retired, and
        // the rung's regions lie inside what stays.
        if let Err(fault) = unsafe { self.pools.narrow(reach) } {
            if moved {
                self.unswitch(from, index, left);
            }
            return Err(fault);
        }
        self.rung = to;
        Ok(())
    }

    /// Hosts rung `slot`'s regions again after a move that failed; a failure
    /// here leaves the load unable to stage, and says so.
    pub(super) fn rehost(&mut self, slot: usize) {
        if let Err(fault) = host_rung(
            &self.pools,
            &mut self.inputs,
            &mut self.readout,
            slot,
            true,
            true,
        ) {
            tracing::error!(%fault, "metal: a refused rung move could not host the rung it kept");
        }
    }

    /// Undoes a rung switch to `index` whose next step failed: `index`'s
    /// regions let go, the arena back on `from` and its regions (`left`)
    /// hosted again.
    pub(super) fn unswitch(&mut self, from: u32, index: usize, left: usize) {
        if let Err(fault) = host_rung(
            &self.pools,
            &mut self.inputs,
            &mut self.readout,
            index,
            false,
            true,
        ) {
            tracing::error!(%fault, "metal: a refused rung move could not let go of the rung it tried");
        }
        self.arena.set_current(from);
        self.rehost(left);
    }

    /// The span's bytes from its end a rung of `to` tokens takes, as the
    /// runtime counts it: the model's chunks. Nothing guest lies in the
    /// span: a guest program's state is its instances' and its pair's, in
    /// `Instance` slots (`engine::Engine::guest_state`).
    pub(super) fn span_for(&self, to: u32) -> Result<u64> {
        let chunk = self.pools.layout().chunk_bytes.max(1);
        Ok(self.arena.rung_reach(to).div_ceil(chunk) * chunk)
    }

    /// The bytes the span backs from the range's end now: the rung's
    /// carve, and nothing guest beside it.
    #[must_use]
    pub fn span_covered(&self) -> u64 {
        self.pools.covered()
    }

    /// See `Engine::guest_state`: what an instance of `program_id` at
    /// `extents` and its pair hold in `Instance` slots.
    pub fn guest_state(
        &self,
        program_id: engine::ProgramId,
        extents: &eta_exec::Extents,
    ) -> Result<engine::GuestState> {
        self.programs.guest_state(&self.pools, program_id, extents)
    }

    /// Raises the rung to the widest, backing its carve: what a caller that
    /// fires this shell itself, with no runtime raising the rung, asks
    /// first (tuning, the tests).
    pub fn raise_whole(&mut self) -> Result<()> {
        self.set_rung(0, u32::MAX)
    }

    /// See `Engine::release_span`: every frame drains first.
    #[allow(unsafe_code)]
    pub fn release_span(&mut self, segments: u32) -> Result<()> {
        self.drain()?;
        // SAFETY: drained just above, on the one thread that submits; the
        // runtime holds no state chunk in what goes back.
        unsafe { self.pools.release_span(segments) }
    }

    /// See `Engine::release_segments`: every frame drains first.
    #[allow(unsafe_code)]
    pub fn release_segments(&mut self, segments: u32) -> Result<()> {
        self.drain()?;
        // SAFETY: drained just above, on the one thread that submits; the
        // runtime evacuated the segments' chunks before asking.
        unsafe { self.pools.release_segments(segments) }
    }

    /// The state pool's chunk table as it stands (`Engine::chunk_table`).
    #[must_use]
    pub fn chunk_table(&self) -> &engine::chunk::ChunkTable {
        self.pools.chunk_table()
    }

    /// See `Engine::evacuate`: the moved chunks' bytes land, and the chunk
    /// table changes, before any later fire is encoded.
    pub fn evacuate(&mut self, evacuation: &engine::chunk::Evacuation) -> Result<()> {
        if evacuation.moves.is_empty() {
            return Ok(());
        }
        self.drain()?;
        let before = self.pools.chunk_table().clone();
        let mut frame = self.device.frame()?;
        self.pools.evacuate(&mut frame, evacuation)?;
        // (refused, each chunk's bytes lie where they lay)
        if let Err(fault) = frame.commit() {
            self.pools.evacuated_nothing(before);
            return Err(fault);
        }
        // Guest tables, rings and landed adapters in moved chunks: the refs
        // stand, their addresses do not.
        let Err(refused) = self.repoint_after_move() else {
            return Ok(());
        };
        // Refused past the copies (a holder whose refs this table cannot
        // resolve): the evacuation is taken back whole, each chunk's bytes
        // still where they lay and nothing run since, so the refusal
        // means nothing moved (`Engine::evacuate`), the runtime takes its
        // raise back too, and the two keep one map. Answered as half done,
        // the runtime's map and this one would part, and a later hand-out
        // could land on bytes the engine had moved a holder onto.
        tracing::warn!(
            %refused,
            moves = evacuation.moves.len(),
            "metal: an evacuation's rebind was refused; its moves are taken back"
        );
        self.pools.evacuated_nothing(before);
        self.repoint_after_move().map_err(|again| {
            Fault::program(
                "serve::evacuate",
                format!(
                    "an evacuation refused ({refused}) and taken back could not repoint where its \
                     holders lay before it ({again}): a bug"
                ),
            )
        })?;
        Err(refused)
    }

    /// Every landing, guest table, ring and lay pointed where the chunk
    /// table puts their refs now ([`Self::evacuate`]).
    pub(super) fn repoint_after_move(&mut self) -> Result<()> {
        let landings: Vec<Landing> = self.landings.values().cloned().collect();
        for landing in &landings {
            self.point_landing(landing)?;
        }
        self.programs.rebind(&self.pools)?;
        #[cfg(feature = "fault-injection")]
        if FAIL_NEXT_REPOINT.with(|next| next.replace(false)) {
            return Err(Fault::program(
                "serve::evacuate",
                "a refusal injected by `fail_next_repoint`, past the copies and the rebind",
            ));
        }
        Ok(())
    }

    /// Fixed slots carry the source record's unreported fold with their bytes.
    pub(super) fn copy_fixed_slots(
        &mut self,
        frame: &mut Frame,
        moves: &[(u32, u32)],
    ) -> Result<()> {
        if moves.is_empty() {
            return Ok(());
        }
        self.pools
            .copy_shape(frame, crate::store::layout::FIXED, moves)?;
        carry_folds(&mut self.frozen_ahead, moves);
        Ok(())
    }

    /// See `Tiers::move_record`: the pieces copied, and what a fold left
    /// ahead of the runtime's count kept under none of the slots left. Waited
    /// for: refused, the record stands where it stood.
    pub fn move_record(
        &mut self,
        domain: engine::MemoryDomain,
        from: &[(engine::chunk::ShapeId, Vec<u32>)],
        to: &[(engine::chunk::ShapeId, Vec<u32>)],
    ) -> Result<()> {
        self.drain()?;
        let ahead = self.frozen_ahead.clone();
        let earlier = std::mem::take(&mut self.unsettled.submitted);
        let moved = self.copy_record(domain, from, to);
        let moved = moved.and(self.settle_copies());
        self.unsettled.submitted = earlier;
        if moved.is_err() {
            self.frozen_ahead = ahead;
            return moved;
        }
        for ((shape, src), (_, dst)) in from.iter().zip(to) {
            if *shape == self.pools.record_shape() {
                forget_left(&mut self.frozen_ahead, src, dst);
            }
        }
        Ok(())
    }

    fn copy_record(
        &mut self,
        domain: engine::MemoryDomain,
        from: &[(engine::chunk::ShapeId, Vec<u32>)],
        to: &[(engine::chunk::ShapeId, Vec<u32>)],
    ) -> Result<()> {
        for ((shape, src), (_, dst)) in from.iter().zip(to) {
            let slots: Vec<(u32, u32)> = (src.iter().copied().zip(dst.iter().copied()))
                .filter(|(src, dst)| src != dst)
                .collect();
            self.copy_slots(&engine::chunk::SlotCopy {
                shape: *shape,
                src: domain,
                dst: domain,
                slots,
                runs: Vec::new(),
            })?;
        }
        Ok(())
    }

    /// Whole-slot copies a fire states (`Lane::slot_copies`), each
    /// `[src, dst]` of its shape: they land before any lane of the fire
    /// reads or writes.
    pub fn copy_slot_pairs(
        &mut self,
        copies: &[(engine::chunk::ShapeId, Vec<[u32; 2]>)],
    ) -> Result<()> {
        if copies.iter().all(|(_, pairs)| pairs.is_empty()) {
            return Ok(());
        }
        self.drain()?;
        let mut frame = self.device.frame()?;
        let mut fixed_moves = Vec::new();
        for (shape, pairs) in copies {
            let moves = pairs.iter().map(|&[src, dst]| (src, dst));
            if *shape == crate::store::layout::FIXED {
                fixed_moves.extend(moves);
            } else {
                let moves = moves.collect::<Vec<_>>();
                self.pools.copy_shape(&mut frame, *shape, &moves)?;
                if *shape == self.pools.record_shape() {
                    carry_folds(&mut self.frozen_ahead, &moves);
                }
            }
        }
        self.copy_fixed_slots(&mut frame, &fixed_moves)?;
        self.unsettled.of_fire(frame.commit_async(None)?);
        Ok(())
    }

    /// See `Engine::copy_slots`.
    pub fn copy_slots(&mut self, copy: &engine::chunk::SlotCopy) -> Result<()> {
        if let Some(frame) = self.encode_copy(copy)? {
            self.unsettled.submitted(frame.commit_async(None)?);
        }
        Ok(())
    }

    /// `copy` drained behind every frame and encoded (a host copy to or
    /// from the slot files done here); the frame to
    /// commit, `None` for an empty copy.
    pub(super) fn encode_copy(&mut self, copy: &engine::chunk::SlotCopy) -> Result<Option<Frame>> {
        if copy.slots.is_empty() && copy.runs.is_empty() {
            return Ok(None);
        }
        self.drain()?;
        if copy.src != copy.dst {
            // (the host reads or writes the slots itself)
            self.unsettled.landed()?;
        }
        let mut frame = self.device.frame()?;
        let device = engine::MemoryDomain::Device {
            ordinal: 0,
            reach: engine::DeviceReach::HostShared,
        };
        let fixed = crate::store::layout::FIXED;
        if copy.shape == fixed && copy.src == device && copy.dst == device && copy.runs.is_empty() {
            self.copy_fixed_slots(&mut frame, &copy.slots)?;
        } else {
            self.pools.copy_slots(&mut frame, copy)?;
            // A record brought back from disk carries the boundary the
            // runtime already settled before parking it.
            if copy.shape == self.pools.record_shape() && copy.dst == device {
                if copy.src == device {
                    carry_folds(&mut self.frozen_ahead, &copy.slots);
                } else {
                    for &(_, dst) in &copy.slots {
                        self.frozen_ahead.remove(&dst);
                    }
                }
            }
        }
        Ok(Some(frame))
    }

    /// See `Engine::copy_slots_landing`: whether `copy`'s sources may go
    /// back now. A copy on the device is encoded into a command buffer the
    /// device may still be running when this returns: `false`, and
    /// `landed`'s sink is called with its token from that buffer's
    /// completion; with no sink installed (the runtime installs it before
    /// any copy) it is refused by name, before anything is encoded. A move
    /// to or from the slot files is a host copy done here,
    /// past the drain: `true`.
    pub fn copy_slots_landing(
        &mut self,
        copy: &engine::chunk::SlotCopy,
        landed: Option<(engine::LandingSink, u64)>,
    ) -> Result<bool> {
        let device = engine::MemoryDomain::Device {
            ordinal: 0,
            reach: engine::DeviceReach::HostShared,
        };
        if copy.src != device || copy.dst != device {
            self.copy_slots(copy)?;
            return Ok(true);
        }
        let Some((sink, token)) = landed else {
            return Err(Fault::Unbound {
                what: "a copy on the device with no landing sink installed \
                       (Engine::on_landed comes before any copy_slots_landing)"
                    .into(),
            });
        };
        let Some(frame) = self.encode_copy(copy)? else {
            return Ok(true);
        };
        // Told once the buffer retires, landed or not: a faulted copy has
        // stopped reading its sources too.
        let copy = frame.commit_async(Some(Box::new(move |refused| {
            sink(
                token,
                refused.map_or(engine::Landing::Landed, engine::Landing::Failed),
            )
        })))?;
        self.unsettled.submitted(copy);
        Ok(false)
    }

    /// Slot ref `slot` of shape `id`, read whole on the host once every
    /// copy has settled.
    pub fn read_slot_bytes(&mut self, id: engine::chunk::ShapeId, slot: u32) -> Result<Vec<u8>> {
        self.unsettled.landed()?;
        self.pools.read_slot_bytes(id, slot)
    }

    /// Writes one slot's `bytes` into slot ref `slot` of shape `id` once
    /// every copy has settled.
    pub fn write_slot_bytes(
        &mut self,
        id: engine::chunk::ShapeId,
        slot: u32,
        bytes: &[u8],
    ) -> Result<()> {
        self.unsettled.wait();
        self.pools.write_slot_bytes(id, slot, bytes)
    }

    /// Each slot `(shape, slot ref)` read whole once every fire and copy
    /// before has landed: a snapshot's share of this load.
    pub fn read_slots(&mut self, slots: &[(engine::chunk::ShapeId, u32)]) -> Result<Vec<Vec<u8>>> {
        self.drain()?;
        self.unsettled.landed()?;
        slots
            .iter()
            .map(|&(id, slot)| self.pools.read_slot_bytes(id, slot))
            .collect()
    }

    /// Writes `bytes[i]` over slot `slots[i]` whole once every fire and copy
    /// before has landed. A fixed record written so starts from the fold its
    /// next fire states: no fold this engine counted for the slot's last
    /// occupant follows it.
    pub fn write_slots(
        &mut self,
        slots: &[(engine::chunk::ShapeId, u32)],
        bytes: &[Vec<u8>],
    ) -> Result<()> {
        if slots.len() != bytes.len() {
            return Err(Fault::Unbound {
                what: format!(
                    "{} slots written with {} slots' bytes",
                    slots.len(),
                    bytes.len()
                ),
            });
        }
        self.drain()?;
        for (&(id, slot), bytes) in slots.iter().zip(bytes) {
            self.pools.write_slot_bytes(id, slot, bytes)?;
            if id == self.pools.record_shape() {
                self.frozen_ahead.remove(&slot);
            }
        }
        Ok(())
    }

    /// The bytes one disk chunk takes.
    #[must_use]
    pub fn disk_chunk_bytes(&self) -> u64 {
        self.pools.disk_chunk_bytes()
    }

    /// Test builds (`test-slot-fill`): the runtime's given-back slots
    /// poisoned before this engine's next verb ([`engine::chunk::PoisonQueue`]):
    /// a slot is given back only once every fire that touched it retired
    /// and every copy reading it landed, and its next owner writes nothing
    /// before a verb of its own, so a host fill here races neither. The
    /// ranges poisoned.
    #[cfg(feature = "test-slot-fill")]
    pub fn poison_given_back(&self, ranges: &[(u64, u64)]) -> usize {
        self.pools.poison_ranges(ranges)
    }

    /// See `Engine::settle_copies`: every copy submitted since the last retires,
    /// its sink told; refused by the first that did not land.
    pub fn settle_copies(&mut self) -> Result<()> {
        self.unsettled.settle()
    }

    /// Lets go of what was copied for a fire refused before it was committed.
    pub fn forget_fire_copies(&mut self) {
        for copy in self.unsettled.fire.drain(..) {
            let _ = copy.wait();
        }
    }
}

/// The copies committed beside the fires, whose verdict is not taken yet: each
/// is, by who settles them and by the fire that may read what it wrote.
#[derive(Default)]
pub(super) struct Copies {
    submitted: Vec<Copied>,
    /// Those made for the next fire alone, which answers for them.
    fire: Vec<Pending>,
}

struct Copied {
    copy: Pending,
    /// Whether a fire answered for its failure.
    told: bool,
}

impl Copies {
    pub(super) fn submitted(&mut self, copy: Pending) {
        (self.submitted).retain(|held| held.copy.ended() != Some(true));
        self.submitted.push(Copied { copy, told: false });
    }

    pub(super) fn of_fire(&mut self, copy: Pending) {
        self.fire.push(copy);
    }

    /// Has the fire `frame` answer for every copy it may read the destination
    /// of: its own, and each that has not ended yet or failed untold.
    pub(super) fn ahead_of(&mut self, frame: &mut Frame) {
        for held in &mut self.submitted {
            let failed = match held.copy.ended() {
                Some(true) => continue,
                Some(false) => true,
                None => false,
            };
            if failed && std::mem::replace(&mut held.told, true) {
                continue;
            }
            frame.behind(&held.copy);
        }
        for copy in self.fire.drain(..) {
            frame.behind(&copy);
        }
    }

    /// Every copy ended, its sink told, whatever it ended with.
    pub(super) fn wait(&self) {
        for copy in (self.submitted.iter().map(|held| &held.copy)).chain(&self.fire) {
            let _ = copy.wait();
        }
    }

    /// Refused by the first submitted that did not land, all of them ended.
    fn landed(&self) -> Result<()> {
        self.wait();
        self.submitted.iter().try_for_each(|held| held.copy.wait())
    }

    fn settle(&mut self) -> Result<()> {
        let settled = self.landed();
        self.submitted.clear();
        settled
    }
}

/// What a fold left ahead of the runtime's count goes with the record's
/// bytes. In the blits' order: a later source can be an earlier destination.
pub(super) fn carry_folds(ahead: &mut std::collections::HashMap<u32, u32>, moves: &[(u32, u32)]) {
    for &(src, dst) in moves {
        match ahead.get(&src).copied() {
            Some(at) => ahead.insert(dst, at),
            None => ahead.remove(&dst),
        };
    }
}

/// A moved record leaves nothing under the slots it no longer has.
fn forget_left(ahead: &mut std::collections::HashMap<u32, u32>, from: &[u32], to: &[u32]) {
    ahead.retain(|slot, _| to.contains(slot) || !from.contains(slot));
}

#[cfg(test)]
mod tests {
    /// A record seated next at a slot another moved from inherits no fold.
    #[test]
    fn a_moved_record_leaves_no_fold_behind() {
        let mut ahead = std::collections::HashMap::from([(3, 70), (9, 40)]);
        super::carry_folds(&mut ahead, &[(3, 5)]);
        super::forget_left(&mut ahead, &[3, 4], &[5, 4]);
        assert_eq!(ahead, [(5, 70), (9, 40)].into());
    }
}
