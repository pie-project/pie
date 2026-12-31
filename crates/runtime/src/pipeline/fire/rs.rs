use crate::store::rs::write::{RsPreparedWrite, RsPublished, RsSnapshot};
use crate::store::rs::{RsGrant, RsSlotId, RsStore, RsUnits, RsWorkingSetId};

#[derive(Debug)]
pub struct RsTxn {
    published: RsPublished,
}

impl RsTxn {
    /// The seqs its writes were published under.
    pub fn seqs(&self) -> &[u64] {
        self.published.seqs()
    }

    /// The snapshots the fire was to land, which no checkpoint will take.
    pub fn abandon(&self, store: &mut RsStore) {
        for snap in self.published.snapshots() {
            store.release_working_set(snap.snapshot);
        }
    }
}

pub fn validate_count(
    rs_count: usize,
    qo_indptr: &[u32],
    has_recurrent_state: bool,
) -> Result<usize, String> {
    if !has_recurrent_state {
        if rs_count == 0 {
            return Ok(qo_indptr.len().saturating_sub(1));
        }
        return Err(format!(
            "a model without recurrent state bound {rs_count} recurrent state(s)"
        ));
    }
    let request_count = qo_indptr
        .len()
        .checked_sub(1)
        .ok_or_else(|| "resolved qo_indptr is empty".to_string())?;
    if rs_count != request_count {
        return Err(format!(
            "the pass has {request_count} lane(s) and binds {rs_count} recurrent state(s); a \
             model with recurrent state binds one a lane",
        ));
    }
    Ok(request_count)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RsPlan {
    /// Recurrent state, and windowed layers an engine serves as ring +
    /// buffer (CONTRACT-BC 19, 21): lanes sharing a set (a beam group)
    /// share its folded window and fold it once.
    Groups(Vec<GroupPlan>),
}

/// The first lane carries its fold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupPlan {
    pub lanes: Vec<usize>,
    /// The slots its lanes' rows land on in its buffer. None when its one
    /// lane's rows follow what the state holds and all fold in the forward,
    /// so nothing is buffered.
    pub writes: Option<std::ops::Range<u32>>,
    pub fold: GroupFold,
    /// Rows of its one lane the fire lands the state as of, each in a slot
    /// of its own (`Lane::rs_snapshots`).
    pub snapshots: Vec<u32>,
    /// Whether its lanes are a beam group's (`parents`): each beam replays
    /// every buffered slot through its own page list, which the engine's
    /// head step resolves (`BEAM-PAGE-LISTS.md` §11), not the slots a mask
    /// admits of one shared list.
    pub beams: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupFold {
    None,
    Host(u32),
    Device,
}

/// What a fire writes of a working set's state: whether the state, to a
/// fresh slot (other lanes read the one it holds), the count it freezes on
/// publish, and the buffered slots: the rs list's (or a store's one
/// buffer) and a hybrid's window buffer's ([`RsStore::split_writes`]).
type GroupWrite = (
    bool,
    bool,
    Option<u32>,
    Option<std::ops::Range<u32>>,
    Option<std::ops::Range<u32>>,
);

impl GroupPlan {
    fn write(&self, store: &RsStore, ws: RsWorkingSetId) -> Result<GroupWrite, String> {
        let held = store.folded_slot(ws).map_err(|error| error.to_string())?;
        let fold = match self.fold {
            GroupFold::Host(count) if count > 0 => Some(count),
            _ => None,
        };
        let folds = fold.is_some() || self.fold == GroupFold::Device;
        // A state that holds nothing yet starts from zeros, which every lane
        // reads: only when none of them folds into it in the same fire.
        if held.is_none() && folds && self.lanes.len() > 1 {
            return Err(format!(
                "lanes {:?} share a working set whose recurrent state holds nothing yet and \
                 fold it in the same fire; fold a pass of one lane into it first",
                self.lanes
            ));
        }
        let write_state = folds || held.is_none();
        let fresh = folds && held.is_some() && self.lanes.len() > 1;
        // A window buffer holds no row a lone lane folds itself.
        let (writes, wwrites) = store
            .split_writes(ws, self.lanes.len() == 1, fold, self.writes.clone())
            .map_err(|error| error.to_string())?;
        Ok((write_state, fresh, fold, writes, wwrites))
    }
}

pub fn demand(
    store: &RsStore,
    working_sets: &[RsWorkingSetId],
    plan: &RsPlan,
) -> Result<RsUnits, String> {
    let mut total = RsUnits::default();
    match plan {
        RsPlan::Groups(groups) => {
            for group in groups {
                let ws = working_sets[group.lanes[0]];
                let (write_state, fresh, _, writes, wwrites) = group.write(store, ws)?;
                total = total.add(
                    store
                        .group_demand_split(ws, write_state, fresh, writes, wwrites)
                        .map_err(|e| e.to_string())?,
                );
            }
        }
    }
    Ok(total)
}

/// What `plan` asks of the state of the lanes `lanes` alone: the groups it
/// leads with one of them ([`demand`] of the lanes one KV working set
/// carries).
pub fn demand_of_lanes(
    store: &RsStore,
    working_sets: &[RsWorkingSetId],
    plan: &RsPlan,
    lanes: &[usize],
) -> Result<RsUnits, String> {
    let mut total = RsUnits::default();
    match plan {
        RsPlan::Groups(groups) => {
            for group in groups
                .iter()
                .filter(|group| lanes.contains(&group.lanes[0]))
            {
                let ws = working_sets[group.lanes[0]];
                let (write_state, fresh, _, writes, wwrites) = group.write(store, ws)?;
                total = total.add(
                    store
                        .group_demand_split(ws, write_state, fresh, writes, wwrites)
                        .map_err(|e| e.to_string())?,
                );
            }
        }
    }
    Ok(total)
}

/// What a fire is refused by that copies slots on an engine of no shared pool.
pub const UNSTATED: &str = "pipeline: this fire writes a page or a state another sequence still \
                            reads, and its engine keeps no shared pool to copy it in";

#[derive(Debug, Default)]
pub struct PreparedRs {
    pub slot_ids: Vec<u32>,
    pub slot_flags: Vec<u8>,
    pub copies: (Vec<u32>, Vec<u32>),
    /// In the engine's page numbering.
    pub page_copies: (Vec<u32>, Vec<u32>),
    /// The lane each of `page_copies` is stated on in a shared pool: its
    /// group's first ([`apply_shared`] lowers them to
    /// `Lane::slot_copies` of the rs list).
    pub page_copy_lanes: Vec<usize>,
    pub buffer_slot_ids: Vec<u32>,
    pub verbs: Vec<engine::fire::RsVerb>,
    /// Each lane's window-buffer table as the fire found it and the row
    /// its entry 0 holds, where the store buffers windowed layers' rows
    /// (CONTRACT-BC 19, 21); `None` for a lane that buffers nothing.
    pub window_tables: Vec<Option<(u32, Vec<u32>)>>,
    /// The window buffer is a pool beside the rs list (a hybrid): its tail
    /// copies are `wpage_copies`, `(lane, src, dst)` slot refs, apart from
    /// the rs list's `page_copies`.
    pub window_buffer_apart: bool,
    pub wpage_copies: Vec<(usize, u32, u32)>,
    pub snapshots: Vec<RsSnapshot>,
    pub txn: Option<RsTxn>,
    /// The state slots are a shared pool's records: a lane names them by
    /// `Lane::fixed`, and a copy is the engine's `[run, cow]`, not a
    /// `StateCopy`.
    pub shared: bool,
    /// Whether `RsStore` is backed by a shard-autonomous `VmPool` (logical
    /// record/buffer IDs are translated by `VmPool::translate_step`).
    pub vm_active: bool,
    /// Lanes whose `slot_ids` name a record their working set writes or
    /// holds.
    pub bound: Vec<bool>,
}

impl PreparedRs {
    /// Lane `row`'s `[run, cow]` records: the one its working set held and
    /// the one the fire writes, the same where it writes in place.
    #[must_use]
    pub fn run_cow(&self, row: usize) -> Option<(u32, u32)> {
        if !self.bound.get(row).copied().unwrap_or(false) {
            return None;
        }
        let slot = *self.slot_ids.get(row)?;
        let run = self
            .copies
            .1
            .iter()
            .position(|&dst| dst == slot)
            .map_or(slot, |at| self.copies.0[at]);
        Some((run, slot))
    }

    /// Whether the fire copies state or `kv` pages that no lane of it can
    /// state: a lane names slots of a shared pool alone ([`apply_shared`]).
    #[must_use]
    pub fn copies_unstated(&self, shared: bool, kv: &super::kv::PageCopies) -> bool {
        (!shared && !kv.0.is_empty())
            || (!self.shared && !(self.copies.0.is_empty() && self.page_copies.0.is_empty()))
    }

    pub fn apply_to(&self, request: &mut crate::engine::FireRequest) {
        for (row, lane) in request.lanes.iter_mut().enumerate() {
            if let Some(verb) = self.verbs.get(row) {
                lane.rs = verb.clone();
                // Its replay as the runtime counts it, from the verb it
                // sends (what the engine's submit cross-check compares): a
                // lane sharing its set whose mask the device resolves is no
                // one run as far as the host can say.
                lane.lane.replay_stated =
                    engine::fire::LaneReplay::of(verb, lane.lane.mask.as_ref(), lane.lane.kv.held)
                        .map(|mut stated| {
                            if lane.lane.mask.is_none()
                                && matches!(
                                    verb,
                                    engine::fire::RsVerb::Buffer {
                                        lineage: engine::fire::Lineage::Admitted,
                                        ..
                                    }
                                )
                            {
                                stated.one_run = false;
                            }
                            stated
                        });
            }
            if let Some(&flags) = self.slot_flags.get(row) {
                lane.rs_reset = if flags & crate::engine::RS_FLAG_RESET != 0 {
                    engine::fire::RsReset::Fresh
                } else {
                    engine::fire::RsReset::Held
                };
            }
        }
    }
}

/// Names each lane's slots by the shared pool's shapes, for an engine that
/// states one (`Lane::tables`, `Lane::fixed`, and the rs list slots a
/// group's first lane copies before the fire, `Lane::slot_copies`, where it
/// writes buffered rows into a slot it shares, the kv pages `kv` the fire
/// writes and another set still reads); nothing where `shared` is
/// `None`. The lane's other fields stay as they are. A lane's list table is its
/// translation where one is stated, else its pages (the list shape's slot
/// refs either way). Its fixed records the `[run, cow]`
/// [`PreparedRs::run_cow`] names, each snapshot its destination's full record.
pub fn apply_shared(
    req: &mut crate::engine::FireRequest,
    shared: Option<&crate::store::shared::Shared>,
    rs: Option<&PreparedRs>,
    kv: &super::kv::PageCopies,
) {
    let Some(shared) = shared else {
        debug_assert!(
            rs.is_none_or(|rs| rs.snapshots.is_empty()),
            "snapshots need a shared pool"
        );
        debug_assert!(kv.0.is_empty(), "page copies need a shared pool");
        return;
    };
    let pool = shared.lock().unwrap();
    // The lane that writes each kv page copied: the first of its set's, whose
    // pages name it, or the whole table its program's page indexes address. A
    // page past the rows of its set's lanes, which none names, goes with the
    // one copied before it: a set's go together, its first written by the fire.
    let mut writes: Vec<usize> = Vec::with_capacity(kv.1.len());
    for dst in &kv.1 {
        let named = |lane: &crate::engine::FireLane| {
            lane.pages.contains(dst) || lane.translation.contains(dst)
        };
        let at = req.lanes.iter().position(named);
        let at = at.or(writes.last().copied());
        debug_assert!(
            at.is_some(),
            "a fire copies page {dst}, which no lane of it writes"
        );
        writes.push(at.unwrap_or(0));
    }
    for (row, lane) in req.lanes.iter_mut().enumerate() {
        lane.lane.list = if lane.translation.is_empty() {
            ::engine::ListKind::Pages
        } else {
            ::engine::ListKind::Translation
        };
        let list = if lane.translation.is_empty() {
            &lane.pages
        } else {
            &lane.translation
        };
        lane.tables = pool.lane_tables(list);
        let records = rs.filter(|rs| rs.shared).and_then(|rs| rs.run_cow(row));
        let vm_active = rs.is_some_and(|rs| rs.vm_active);
        // A load that holds state states every lane's record: its pieces,
        // or none. Under shard-autonomous VmPool, emit logical `[run, cow]`
        // record IDs with sentinel `ShapeId(u32::MAX)` for `VmPool::translate_step`.
        lane.record = match records {
            Some((run, cow)) if vm_active => ::engine::LaneRecord::Pieces(vec![(
                ::engine::chunk::ShapeId(u32::MAX),
                vec![[run, cow]],
            )]),
            Some((run, cow)) => ::engine::LaneRecord::Pieces(pool.lane_fixed(run, cow)),
            None if pool.holds_records() => ::engine::LaneRecord::Null,
            None => ::engine::LaneRecord::Unstated,
        };
        lane.slot_copies = rs
            .filter(|rs| rs.shared)
            .zip(pool.buffer_list())
            .map(|(rs, list)| {
                let pairs: Vec<[u32; 2]> = rs
                    .page_copy_lanes
                    .iter()
                    .zip(rs.page_copies.0.iter().zip(&rs.page_copies.1))
                    .filter(|&(&at, _)| at == row)
                    .map(|(_, (&src, &dst))| [src, dst])
                    .collect();
                (list.id, pairs)
            })
            .filter(|(_, pairs)| !pairs.is_empty())
            .into_iter()
            .chain(
                // The kv pages written in a copy, on the lane that writes it.
                pool.list()
                    .map(|list| {
                        let pairs = kv.0.iter().zip(&kv.1).zip(&writes);
                        let own = pairs.filter(|&(_, &at)| at == row);
                        (list.id, own.map(|((&src, &dst), _)| [src, dst]).collect())
                    })
                    .filter(|(_, pairs): &(_, Vec<[u32; 2]>)| !pairs.is_empty()),
            )
            .chain(
                // A hybrid's window-buffer tail copies, under its shape.
                rs.filter(|rs| rs.shared && rs.window_buffer_apart)
                    .zip(pool.window_buffer())
                    .map(|(rs, list)| {
                        let pairs: Vec<[u32; 2]> = rs
                            .wpage_copies
                            .iter()
                            .filter(|&&(at, ..)| at == row)
                            .map(|&(_, src, dst)| [src, dst])
                            .collect();
                        (list.id, pairs)
                    })
                    .filter(|(_, pairs)| !pairs.is_empty()),
            )
            .collect();
        if let Some(buffer) = pool.window_buffer() {
            let table = rs.and_then(|rs| rs.window_tables.get(row).cloned().flatten());
            lower_window(&mut lane.lane, buffer, table, pool.rs_list().is_some());
        }
    }
    // Each snapshot names its record as a lane's is named: every fixed
    // shape's refs, or, under the shard's VmPool, the logical record id
    // under the sentinel shape for `VmPool::translate_step` to resolve.
    if let (Some(rs), [lane]) = (rs, req.lanes.as_mut_slice()) {
        lane.rs_snapshots = rs
            .snapshots
            .iter()
            .map(|snap| engine::fire::RsSnapshot {
                row: snap.row,
                fixed: if rs.vm_active {
                    vec![(::engine::chunk::ShapeId(u32::MAX), vec![snap.slot.0])]
                } else {
                    pool.record_refs(snap.slot.0)
                },
            })
            .collect();
    }
}

/// A lane of a load whose engine serves windowed layers as ring + buffer
/// (CONTRACT-BC 19, 21): the rs store keeps the set's folded window in its
/// record and its unfolded window rows in the window buffer's slots (the
/// pages of a store of windowed layers alone, a pool beside the rs list on
/// a hybrid, [`crate::store::rs::RsStore::shared`]). `table` is the lane's
/// window-buffer table as the fire found it and the row its entry 0 holds
/// ([`PreparedRs::window_tables`]): stated in `Lane::tables`, and with the
/// lane's `fold` and `lineage` (those of its recurrent verb, one fold for
/// both) its `Lane::window`. A lane whose table is empty buffers nothing:
/// its own folded rows' K/V live in the fire, and its base is the folded
/// index after the fire rounded down. A lane of no recurrent layer
/// (`recurrent` false) carries no recurrent verb; a hybrid's keeps its
/// own. A kv-less lane, or one that names no record, states no window.
fn lower_window(
    lane: &mut engine::Lane,
    buffer: crate::store::shared::TokenShape,
    table: Option<(u32, Vec<u32>)>,
    recurrent: bool,
) {
    if lane.kv_less || lane.record == ::engine::LaneRecord::Null {
        lane.window = None;
        return;
    }
    let tokens = buffer.tokens.max(1);
    let (fold, lineage) = match &lane.rs {
        engine::fire::RsVerb::Buffer { fold, lineage, .. } => (*fold, *lineage),
        // Folds every row it writes, from where its set is folded.
        engine::fire::RsVerb::Fold => (
            engine::fire::FoldLen::Host(u32::try_from(lane.tokens.len()).unwrap_or(u32::MAX)),
            engine::fire::Lineage::Set,
        ),
    };
    let after = match fold {
        engine::fire::FoldLen::Host(rows) => lane.kv.folded.saturating_add(rows),
        engine::fire::FoldLen::Device => lane.kv.folded,
    };
    let base = match table {
        Some((base, pages)) if !pages.is_empty() => {
            lane.tables.push((buffer.id, pages));
            base
        }
        // A lane carrying rows earlier fires buffered starts no later than
        // them; one folding all it computes, at the folded index after it.
        _ if lane.kv.held > lane.kv.folded => lane.kv.folded - lane.kv.folded % tokens,
        _ => after - after % tokens,
    };
    lane.window = Some(engine::fire::WindowFold {
        base,
        fold,
        lineage,
    });
    if !recurrent {
        lane.rs = engine::fire::RsVerb::Fold;
    }
}

/// Records every slot the batch hands the engine as read by it, so a
/// slot one of its fires reads outlives that fire however it is dropped.
fn note_reads(store: &mut RsStore, published: &RsPublished, out: &PreparedRs) {
    let Some(&seq) = published.seqs().last() else {
        return;
    };
    let verb_pages = out.verbs.iter().flat_map(|verb| match verb {
        engine::fire::RsVerb::Buffer { pages, .. } => pages.clone(),
        engine::fire::RsVerb::Fold => Vec::new(),
    });
    let live = |&id: &u32| id != 0 && id != crate::store::rs::RS_TRANSLATION_UNMAPPED;
    let slots: Vec<RsSlotId> = out
        .slot_ids
        .iter()
        .chain(&out.buffer_slot_ids)
        .chain(&out.copies.0)
        .copied()
        .filter(live)
        .map(RsSlotId)
        .collect();
    let window_buffer: Vec<RsSlotId> = if out.window_buffer_apart {
        out.window_tables
            .iter()
            .flatten()
            .flat_map(|(_, table)| table.iter().copied())
            .chain(out.wpage_copies.iter().map(|&(_, src, _)| src))
            .filter(live)
            .map(|slot| store.wpage_id(slot))
            .collect()
    } else {
        Vec::new()
    };
    let pages: Vec<RsSlotId> = out
        .page_copies
        .0
        .iter()
        .copied()
        .chain(verb_pages)
        .filter(live)
        .map(|page| store.page_id(page))
        .chain(window_buffer)
        .collect();
    store.note_reads(seq, slots.into_iter().chain(pages));
}

pub fn prepare_many(
    store: &mut RsStore,
    working_sets: &[RsWorkingSetId],
    plan: &RsPlan,
    mut granted: Option<&mut RsGrant>,
) -> Result<PreparedRs, String> {
    if working_sets.is_empty() {
        return Ok(PreparedRs::default());
    }
    let RsPlan::Groups(groups) = plan;
    // The beam groups' sets: their folds keep their buffers (§11.3).
    let beam_sets: Vec<RsWorkingSetId> = groups
        .iter()
        .filter(|group| group.beams)
        .map(|group| working_sets[group.lanes[0]])
        .collect();
    let lanes = working_sets.len();
    let mut out = PreparedRs {
        verbs: vec![engine::fire::RsVerb::Fold; lanes],
        slot_ids: vec![0; lanes],
        slot_flags: vec![0; lanes],
        shared: store.is_shared(),
        vm_active: store.is_vm_attached(),
        bound: vec![false; lanes],
        window_tables: vec![None; lanes],
        window_buffer_apart: store.window_buffer_apart(),
        ..PreparedRs::default()
    };
    let mut prepared: Vec<RsPreparedWrite> = Vec::with_capacity(groups.len());
    for group in groups {
        let ws = working_sets[group.lanes[0]];
        let held = store.folded_slot(ws).map_err(|error| error.to_string())?;
        let write =
            group
                .write(store, ws)
                .and_then(|(write_state, fresh, fold, writes, wwrites)| {
                    let mut write = store
                        .prepare_group_split(
                            ws,
                            write_state,
                            fresh,
                            fold,
                            writes,
                            wwrites,
                            granted.as_deref_mut(),
                        )
                        .map_err(|error| error.to_string())?;
                    // Cache, asked of no grant: kept where a record stands free.
                    if store.checkpoint_room(group.snapshots.len()) {
                        let _ = store.prepare_snapshots(&mut write, &group.snapshots);
                    }
                    Ok(write)
                });
        let write = match write {
            Ok(write) => write,
            Err(error) => {
                store.cancel_batch(prepared);
                return Err(format!("lanes {:?}: {error}", group.lanes));
            }
        };
        // The first lane writes the state; the others read what it held, or
        // the zeros it starts from. In a shared pool a group whose first
        // lane folds writes a fresh record, and every lane names it,
        // `[run, cow]` as the first does (CONTRACT-BC 15), as does a beam
        // group's; the buffered rows are rs list slots apart from the record.
        for (at, &lane) in group.lanes.iter().enumerate() {
            out.bound[lane] = true;
            match (at, write.state(), held) {
                (_, Some(state), None) if at > 0 => {
                    out.slot_ids[lane] = state.slot.0;
                    out.slot_flags[lane] = crate::engine::RS_FLAG_RESET;
                }
                // A beam group's lanes all read the state its fold wrote
                // (`BEAM-PAGE-LISTS.md` §11.3), past which each replays.
                (_, Some(state), Some(_)) if at > 0 && (out.shared || group.beams) => {
                    out.slot_ids[lane] = state.slot.0;
                }
                (0, Some(state), _) => {
                    out.slot_ids[lane] = state.slot.0;
                    if state.reset {
                        out.slot_flags[lane] = crate::engine::RS_FLAG_RESET;
                    }
                    if let Some(src) = state.copy_from {
                        out.copies.0.push(src.0);
                        out.copies.1.push(state.slot.0);
                    }
                }
                (_, _, Some(slot)) => out.slot_ids[lane] = slot.0,
                (_, _, None) => {
                    if let Err(refused) = unrecorded(out.shared, lane) {
                        prepared.push(write);
                        store.cancel_batch(prepared);
                        return Err(refused);
                    }
                    out.bound[lane] = false;
                }
            }
        }
        for target in write.buffer_targets() {
            out.buffer_slot_ids.push(target.dst().0);
            if let crate::store::rs::write::RsBufferTarget::Cow { src, dst, .. } = *target {
                if store.is_window_page(dst) && out.window_buffer_apart {
                    out.wpage_copies.push((
                        group.lanes[0],
                        store.engine_id(src),
                        store.engine_id(dst),
                    ));
                    continue;
                }
                out.page_copies.0.push(store.engine_id(src));
                out.page_copies.1.push(store.engine_id(dst));
                out.page_copy_lanes.push(group.lanes[0]);
            }
        }
        prepared.push(write);
    }
    let (published, folds) = store
        .publish_batch(prepared)
        .map_err(|error| error.to_string())?;
    // The lanes read the buffer as the fire found it, before what it
    // folds on publish drops the pages behind it.
    for group in groups {
        if group.writes.is_none() {
            continue;
        }
        let ws = working_sets[group.lanes[0]];
        let read = (|| {
            Ok::<_, crate::store::rs::RsError>((
                store.buffer_translation(ws)?,
                store.base(ws)?,
                store.frozen(ws)?,
            ))
        })();
        let (pages, base, folded) = match read {
            Ok(read) => read,
            Err(error) => {
                store.commit_folds_keeping(folds, &beam_sets);
                store.settle(published);
                return Err(error.to_string());
            }
        };
        // A lane alone on its set replays every buffered slot of it; lanes
        // sharing a set replay the slots their masks admit, the ancestry
        // they state.
        // A beam group's lanes each replay every buffered slot of their own
        // list (the head step resolves it per beam, §11).
        let lineage = if group.lanes.len() > 1 && !group.beams {
            engine::fire::Lineage::Admitted
        } else {
            engine::fire::Lineage::Set
        };
        // The window buffer's table as the fire found it, where the store
        // buffers windowed layers' rows (CONTRACT-BC 19, 21).
        let window = match store.window_table(ws) {
            Ok(window) => window,
            Err(error) => {
                store.commit_folds(folds);
                store.settle(published);
                return Err(error.to_string());
            }
        };
        for (at, &lane) in group.lanes.iter().enumerate() {
            let fold = match (at, group.fold) {
                (0, GroupFold::Host(count)) => engine::fire::FoldLen::Host(count),
                (0, GroupFold::Device) => engine::fire::FoldLen::Device,
                _ => engine::fire::FoldLen::Host(0),
            };
            out.window_tables[lane] = window.clone();
            out.verbs[lane] = engine::fire::RsVerb::Buffer {
                pages: pages.clone(),
                base,
                folded,
                fold,
                lineage,
            };
        }
    }
    note_reads(store, &published, &out);
    store.commit_folds_keeping(folds, &beam_sets);
    out.snapshots = published.snapshots().to_vec();
    out.txn = Some(RsTxn { published });
    Ok(out)
}

/// A lane of a pass that reads recurrent state, whose working set holds no
/// record and whose fire writes none. In a shared pool (slot refs) it is
/// refused by name: it would name the null record, ref 0, which holds no
/// lane's state (only a lane stated to carry none names it), so it would
/// read and write nothing.
fn unrecorded(shared: bool, lane: usize) -> Result<(), String> {
    if shared {
        return Err(format!(
            "lane {lane} reads recurrent state, but its working set holds no record and its \
             fire writes none: it would name the null record (ref 0), which holds no lane's state"
        ));
    }
    Ok(())
}

/// A fire is one element of a recurrent state's sequence, as a token is an LM's.
pub(super) fn fold_one_plan(ids: &[RsWorkingSetId]) -> RsPlan {
    let mut groups: Vec<GroupPlan> = Vec::new();
    for (lane, id) in ids.iter().enumerate() {
        match groups.iter_mut().find(|group| ids[group.lanes[0]] == *id) {
            Some(group) => group.lanes.push(lane),
            None => groups.push(GroupPlan {
                lanes: vec![lane],
                writes: None,
                fold: GroupFold::Host(1),
                snapshots: Vec::new(),
                beams: false,
            }),
        }
    }
    RsPlan::Groups(groups)
}

/// One slot more is folded on each of `sets`: what a fire whose rows the
/// host counts folds into their recurrent states. Their folded lengths
/// after it.
pub(super) fn fold_one(
    stores: &crate::store::registry::Stores,
    sets: &[crate::store::kv::page_table::WorkingSetId],
) -> Result<Vec<u64>, crate::store::kv::KvStoreError> {
    crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
        sets.iter()
            .map(|&set| {
                let to = kv.folded(set)?.saturating_add(1);
                kv.freeze(set, to)
            })
            .collect()
    })
}

#[cfg(test)]
pub fn prepare(store: &mut RsStore, ws: RsWorkingSetId, rows: u32) -> Result<PreparedRs, String> {
    let plan = RsPlan::Groups(vec![GroupPlan {
        lanes: vec![0],
        writes: None,
        fold: GroupFold::Host(rows),
        snapshots: Vec::new(),
        beams: false,
    }]);
    prepare_many(store, &[ws], &plan, None)
}

pub fn settle(store: &mut RsStore, txn: Option<RsTxn>) {
    let Some(RsTxn { published }) = txn else {
        return;
    };
    store.settle(published);
}

#[cfg(test)]
mod tests {
    use engine::fire::{FoldLen, RsReset, RsVerb};

    use super::*;
    use crate::store::rs::RsGeometry;

    fn geom() -> RsGeometry {
        RsGeometry {
            state_size: 1024,
            buffer_page_tokens: 4,
        }
    }

    fn warm(store: &mut RsStore, rows: u32) -> RsWorkingSetId {
        let ws = store.create_working_set(geom());
        let prepared = prepare(store, ws, rows).unwrap();
        settle(store, prepared.txn);
        ws
    }

    fn group(lanes: Vec<usize>, writes: std::ops::Range<u32>, fold: GroupFold) -> RsPlan {
        RsPlan::Groups(vec![GroupPlan {
            lanes,
            writes: Some(writes),
            fold,
            snapshots: Vec::new(),
            beams: false,
        }])
    }

    fn request(rows: usize) -> crate::engine::FireRequest {
        crate::engine::FireRequest {
            lanes: (0..rows)
                .map(|row| crate::engine::fire::lane_of(row as u32, vec![7], 0, vec![row as u32]))
                .collect(),
            ..crate::engine::FireRequest::default()
        }
    }

    // A lane stated to carry no state names the null record (ref 0), which
    // seats nothing; a lane whose class reads state naming it would read
    // and write nothing, so it is refused by name.
    #[test]
    fn a_lane_reading_state_never_names_the_null_record() {
        let refused = unrecorded(true, 3).unwrap_err();
        assert!(
            refused.contains("lane 3") && refused.contains("null record"),
            "{refused}"
        );
        assert_eq!(unrecorded(false, 3), Ok(()), "a slab's slot 0 is a record");
        // A pass reading no state binds no record: its lanes name the null one.
        assert_eq!(PreparedRs::default().run_cow(0), None);
    }

    fn lowered(prepared: &PreparedRs, rows: usize) -> Vec<(RsVerb, RsReset)> {
        let mut req = request(rows);
        prepared.apply_to(&mut req);
        req.lanes
            .into_iter()
            .map(|lane| (lane.lane.rs, lane.lane.rs_reset))
            .collect()
    }

    /// A lane as the runtime states it from the verb it sends: a decode lane
    /// of a group sharing its set, folded through 34, its row at 38, its mask
    /// admitting the one buffered slot 34 (a parent's): one row replayed, not
    /// one stretch ending at its row (Metal lays such a fire wide). Alone on
    /// its set it replays all four, one stretch.
    #[test]
    fn a_lane_states_its_replay_from_its_verb() {
        let verb = |lineage| RsVerb::Buffer {
            pages: vec![1],
            base: 32,
            folded: 34,
            fold: FoldLen::Host(0),
            lineage,
        };
        let mask = engine::Masking::Extent(engine::Mask::new(vec![0, 1, 3, 1], 5));
        let beam =
            engine::fire::LaneReplay::of(&verb(engine::fire::Lineage::Admitted), Some(&mask), 38);
        assert_eq!(
            beam,
            Some(engine::fire::LaneReplay {
                replayed: 1,
                one_run: false
            })
        );
        let alone = engine::fire::LaneReplay::of(&verb(engine::fire::Lineage::Set), None, 38);
        assert_eq!(
            alone,
            Some(engine::fire::LaneReplay {
                replayed: 4,
                one_run: true
            })
        );
        assert_eq!(engine::fire::LaneReplay::of(&RsVerb::Fold, None, 38), None);
        // The runtime lowers it onto the lane it sends, and a lane sharing
        // its set whose mask the device resolves states no one run.
        let mut store = RsStore::new(8, 8);
        let ws = warm(&mut store, 4);
        let out = prepare_many(
            &mut store,
            &[ws, ws],
            &group(vec![0, 1], 4..6, GroupFold::None),
            None,
        )
        .unwrap();
        let mut req = request(2);
        req.lanes[0].lane.kv.held = 4;
        req.lanes[1].lane.kv.held = 5;
        out.apply_to(&mut req);
        assert!(
            req.lanes
                .iter()
                .all(|lane| lane.replay_stated.is_some_and(|s| !s.one_run))
        );
        settle(&mut store, out.txn);
    }

    #[test]
    fn rs_every_case() {
        first_fire_resets_then_continues_in_place();
        lanes_sharing_a_working_set_read_the_state_one_of_them_folds();
        a_forked_state_lowers_its_copy_as_the_lane_row();
    }

    fn first_fire_resets_then_continues_in_place() {
        let mut store = RsStore::new(4, 4);
        let ws = store.create_working_set(geom());

        let out = prepare(&mut store, ws, 6).unwrap();
        assert_eq!(out.slot_ids.len(), 1);
        assert_eq!(out.slot_flags, vec![crate::engine::RS_FLAG_RESET]);
        assert!(out.copies.0.is_empty() && out.buffer_slot_ids.is_empty());
        assert_eq!(lowered(&out, 1)[0].0, RsVerb::Fold);
        settle(&mut store, out.txn);
        let slot = store.folded_slot(ws).unwrap().unwrap();
        assert_eq!(store.frozen(ws), Ok(6));

        let out = prepare(&mut store, ws, 1).unwrap();
        assert_eq!(out.slot_ids, vec![slot.0]);
        assert_eq!(out.slot_flags, vec![0]);
        settle(&mut store, out.txn);
        assert_eq!(store.frozen(ws), Ok(7));
    }

    fn lanes_sharing_a_working_set_read_the_state_one_of_them_folds() {
        let mut store = RsStore::new(8, 8);
        let ws = warm(&mut store, 4);
        let held = store.folded_slot(ws).unwrap().unwrap();
        let out = prepare_many(
            &mut store,
            &[ws, ws],
            &group(vec![0, 1], 4..6, GroupFold::Host(1)),
            None,
        )
        .unwrap();
        assert_ne!(out.slot_ids[0], held.0, "the folding lane writes a copy");
        assert_eq!(out.copies.0.first(), Some(&held.0));
        assert_eq!(
            out.slot_ids[1], held.0,
            "the other lane reads the state it held"
        );
        let verbs = lowered(&out, 2);
        assert!(matches!(
            verbs[0].0,
            RsVerb::Buffer {
                fold: FoldLen::Host(1),
                ..
            }
        ));
        assert!(matches!(
            verbs[1].0,
            RsVerb::Buffer {
                fold: FoldLen::Host(0),
                ..
            }
        ));
        settle(&mut store, out.txn);
        assert_eq!(
            store.folded_slot(ws).unwrap().map(|slot| slot.0),
            Some(out.slot_ids[0])
        );
    }

    fn a_forked_state_lowers_its_copy_as_the_lane_row() {
        let mut store = RsStore::new(16, 16);
        let parent = warm(&mut store, 2);
        let child = store.fork(parent).unwrap();

        let write = prepare(&mut store, child, 1).unwrap();
        let copy = write.copies.1[0];
        let mut req = request(1);
        req.lanes[0].slot = 9;
        write.apply_to(&mut req);
        assert_eq!(write.slot_ids[0], copy, "not the kv seat");
        settle(&mut store, write.txn);
    }

    fn fire_one(store: &mut RsStore, ids: &[RsWorkingSetId]) -> PreparedRs {
        let mut out = prepare_many(store, ids, &fold_one_plan(ids), None).unwrap();
        settle(store, out.txn.take());
        out
    }

    #[test]
    fn a_fork_decodes_on_from_a_copy_of_its_parents_state() {
        let mut store = RsStore::new(4, 4);
        let parent = store.create_working_set(geom());
        fire_one(&mut store, &[parent]);
        fire_one(&mut store, &[parent]);
        let held = store.folded_slot(parent).unwrap().unwrap().0;
        let child = store.fork(parent).unwrap();
        let next = fire_one(&mut store, &[child]);
        assert_eq!(next.slot_flags, vec![0], "a fork's state is not empty");
        assert_ne!(next.slot_ids[0], held, "it writes a row of its own");
        assert_eq!(next.copies, (vec![held], vec![next.slot_ids[0]]));
        assert_eq!(store.frozen(child), Ok(3));
        let on = fire_one(&mut store, &[parent]);
        assert_eq!(
            (on.slot_ids[0], on.slot_flags[0], on.copies.0.len()),
            (held, 0, 0),
            "the parent goes on in place, its copy taken"
        );
    }
}
