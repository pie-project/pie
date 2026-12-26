use super::*;
use crate::inferlet::host::working_set::Cursor;
use crate::store::kv::KvStoreError;
use crate::store::kv::page_table::{KvTableError, WorkingSetId};
use crate::store::registry::Stores;

fn cursor(reserved: u32) -> CursorCell {
    Arc::new(Mutex::new(Cursor {
        reserved,
        ..Cursor::default()
    }))
}

/// The lanes of a pass, each on a working set folded through `folded`,
/// `exact` when no fold on its way or untold may have moved it further.
fn lanes(folded: u32, exact: bool, cursors: &[&CursorCell]) -> PassLanes {
    PassLanes {
        places: cursors
            .iter()
            .map(|cell| {
                let now = cell.lock().unwrap().clone();
                geometry::Place {
                    folded,
                    folded_exact: exact,
                    tail: now.tail,
                    shared: false,
                    readable: now.readable(),
                    readable_known: now.readable_known(),
                    set: 1,
                    spans: now.spans,
                }
            })
            .collect(),
        cursors: cursors.iter().map(|&cell| cell.clone()).collect(),
        kv: Vec::new(),
    }
}

/// Those lanes as a pass reads them when it starts ([`pass_lanes`]):
/// what their set has folded is its KV working set's.
fn lanes_on(stores: &Stores, ws: WorkingSetId, cursors: &[&CursorCell]) -> PassLanes {
    let (folded, exact) = folded(stores, ws);
    lanes(folded as u32, exact, cursors)
}

/// The set's folded length, and whether that is all it has folded.
fn folded(stores: &Stores, ws: WorkingSetId) -> (u64, bool) {
    let kv = stores.kv.lock();
    (kv.folded(ws).unwrap(), kv.folded_exact(ws).unwrap())
}

fn landing(start: u32, rows: u32) -> geometry::Landing {
    geometry::Landing { start, rows }
}

fn request(lanes: usize) -> crate::engine::FireRequest {
    crate::engine::FireRequest {
        lanes: (0..lanes)
            .map(|_| crate::engine::FireLane::default())
            .collect(),
        ..crate::engine::FireRequest::default()
    }
}

fn rows(held: u32, tokens: &[u32]) -> crate::engine::FireRequest {
    crate::engine::FireRequest {
        lanes: vec![
            ::engine::Lane {
                tokens: tokens.to_vec(),
                kv: ::engine::KvDelta {
                    held,
                    ..Default::default()
                },
                ..::engine::Lane::default()
            }
            .into(),
        ],
        ..crate::engine::FireRequest::default()
    }
}

/// A model of 4-row pages, and a working set of it folded through
/// `folded`.
fn frozen_at(folded: u64) -> (usize, Stores, WorkingSetId) {
    let model = crate::store::registry::register_model(4, &[8], &[1]);
    let stores = crate::store::registry::get(model, 0);
    let ws = {
        let mut kv = stores.kv.lock();
        let ws = kv.create_working_set();
        kv.fold(ws, folded, false).unwrap();
        ws
    };
    (model, stores, ws)
}

fn state_at(stores: &Stores, frozen: u32) -> crate::store::rs::RsWorkingSetId {
    let mut rs = stores.rs.lock().unwrap();
    let ws = rs.create_working_set(crate::store::rs::RsGeometry {
        state_size: 8,
        buffer_page_tokens: 4,
    });
    rs.fold(ws, frozen);
    ws
}

/// The fire's part on one working set, folding it by `by`.
fn part(
    model: usize,
    id: WorkingSetId,
    by: FoldBy,
    tags: Vec<ReportTag>,
) -> (KvWorkingSet, FireWs) {
    let kv = KvWorkingSet::new(model, 0, id, 8);
    let part = FireWs {
        ws: id,
        kvtxn: KvTxnGuard::new(model, 0, None),
        log: None,
        lease: kv.fire_lease().expect("lease the submitted working set"),
        fold: Some(FoldAt { by, decoded: false }),
        reports: tags,
        staged: None,
    };
    (kv, part)
}

/// What a fold placed as its fire is prepared freezes.
fn frozen_as_prepared(by: Option<&FoldBy>) -> Option<u64> {
    match by {
        Some(FoldBy::To(to)) => Some(*to),
        _ => None,
    }
}

fn taken(tags: &[ReportTag]) -> std::collections::HashMap<u64, ::engine::KvWrites> {
    tags.iter()
        .filter_map(|tag| tag.take().map(|written| (tag.0, written)))
        .collect()
}

fn report(tag: u64, fold: u32) -> ::engine::KvWrites {
    ::engine::KvWrites {
        tag,
        fold: Some(fold),
        ..::engine::KvWrites::default()
    }
}

const UNSETTLED: KvStoreError = KvStoreError::Table(KvTableError::FoldUnsettled);

#[test]
fn fold_every_case() {
    a_fold_the_device_counts_leaves_the_folded_length_until_it_settles();
}

/// A fold the device counts is not known when its fire is prepared:
/// the folded length stays where it was, marked a lower bound from the
/// fire's submit, and moves by the reported count when the fire
/// settles.
fn a_fold_the_device_counts_leaves_the_folded_length_until_it_settles() {
    let (model, stores, ws) = frozen_at(4);
    let cell = cursor(12);
    let pass = lanes_on(&stores, ws, &[&cell, &cell]);
    let mut req = request(2);
    let mut tags = Vec::new();
    let by = fold_at(
        &pass,
        &[0, 1],
        &[landing(4, 8), landing(4, 8)],
        &geometry::Fold::Device,
        u64::MAX,
        true,
        None,
        &mut req,
        &mut tags,
    )
    .expect("a device fold is placed when it settles");
    assert!(
        req.lanes[0].reports != 0 && req.lanes[1].reports == 0,
        "the first lane carries the fold"
    );
    assert!(matches!(
        &by,
        FoldBy::Settled {
            count: None,
            reach: 12,
            written: false,
            ..
        }
    ));
    // Its prepare freezes nothing.
    let freeze = frozen_as_prepared(Some(&by));
    assert_eq!(freeze, None);
    begin_piece(&mut stores.kv.lock(), ws, 4, freeze)
        .unwrap()
        .expect("it writes past what is frozen");
    assert_eq!(folded(&stores, ws), (4, true));
    // Its submit.
    let (_set, mut fire) = part(model, ws, by, tags);
    let completion = crate::engine::WorkItemCompletion::deferred_with_guard(None);
    unsettle(&stores, &completion, std::slice::from_mut(&mut fire));
    assert_eq!(folded(&stores, ws), (4, false));
    assert_eq!(stores.kv.lock().unsettled(ws).unwrap(), 1);
    assert_eq!(stores.kv.lock().fork(ws), Err(UNSETTLED));
    // A pass staged meanwhile reads a lower bound, and says so.
    let next = lanes_on(&stores, ws, &[&cell]);
    assert!(next.places[0].folded == 4 && !next.places[0].folded_exact);
    assert!(!appends_folded(&next, &[0]));

    record_kv_writes(vec![report(req.lanes[0].reports, 3)]);
    let reported = taken(&fire.reports);
    let fold = fire.fold.take().unwrap();
    settle_fold(&stores, ws, fold, &reported, None, None);
    assert_eq!(folded(&stores, ws), (7, true));
    assert_eq!(stores.kv.lock().unsettled(ws).unwrap(), 0);
    let child = stores.kv.lock().fork(ws).unwrap();
    assert_eq!(folded(&stores, child), (7, true));
}

/// `tokens` written into `ws` from row 0, 16 rows a page, by a pass
/// whose fires have not landed yet; their rows' hashes.
fn written(
    stores: &Stores,
    ws: WorkingSetId,
    tokens: &[u32],
) -> Vec<crate::store::kv::hash::Hash256> {
    let mut kv = stores.kv.lock();
    kv.set_keeps(true);
    let pages = (tokens.len() as u64).div_ceil(16);
    kv.reserve(ws, pages).unwrap();
    let indexes: Vec<u64> = (0..pages).collect();
    let need = kv.write_demand(ws, &indexes).unwrap();
    let mut granted = kv.reserve_device_pages(need).unwrap();
    let prepared = kv
        .prepare_write_reserved(ws, &indexes, &mut granted)
        .unwrap();
    let commits: Vec<_> = (0..pages)
        .map(|_| crate::store::kv::write::PageCommit {
            token_hashes: Vec::new(),
            page_hash: None,
        })
        .collect();
    let seq = kv.publish_prepared(prepared, &commits).unwrap();
    kv.settle(seq);
    kv.slot_hashes(ws, 0, tokens, 16).unwrap().unwrap()
}

/// [`keyed_pass`] on a set that shares as `ask` says (`None`: private).
fn keyed_pass_as(
    stores: &Stores,
    tokens: &[u32],
    ask: Option<crate::policy::share::ShareAs>,
) -> (WorkingSetId, Vec<crate::store::kv::hash::Hash256>) {
    let mut kv = stores.kv.lock();
    let ws = kv.create_working_set();
    if let Some(ask) = ask {
        kv.share(ws, ask).unwrap();
    }
    let slots = kv.slot_hashes(ws, 0, tokens, 16).unwrap().unwrap();
    (ws, slots)
}

/// Two tenants' identical prompts never share a page: not by a lookup,
/// not by a coalesced claim, not by what a released set leaves kept.
/// One tenant's tenant-scoped sets share all three ways, and a private
/// set with the same prompt shares with no one.
#[tokio::test(flavor = "current_thread")]
async fn tenants_never_share_pages_and_one_tenants_sets_do() {
    use crate::policy::share::tenant_of;
    let model = crate::store::registry::register_model(16, &[64], &[4]);
    let stores = crate::store::registry::get(model, 0);
    stores.kv.lock().set_keeps(true);
    let tokens: Vec<u32> = (0..65).map(|t| 2700 + t).collect();
    let of = |tenant: &str| keyed_pass_as(&stores, &tokens, Some(tenant_of(tenant)));
    let looked = |ws, slots: &[_]| {
        supply(
            &stores,
            ws,
            &rows(0, &tokens),
            &tokens[..].into(),
            slots,
            Attach::Kv,
            65,
            16,
            None,
        )
        .rows
    };
    let (a1, a1_slots) = of("a");
    let claims = crate::pipeline::coalesce::before_pass(&stores, a1, 0, &a1_slots, || {})
        .await
        .expect("a's first claims what it computes");
    // Coalesce: b's identical prompt waits on nothing of a's; a's own
    // second waits on its first.
    let (b1, b1_slots) = of("b");
    assert_ne!(a1_slots, b1_slots, "another tenant keys another chain");
    let b_claims = crate::pipeline::coalesce::before_pass(&stores, b1, 0, &b1_slots, || {}).await;
    assert!(b_claims.is_some(), "b claims its own pages");
    let (a2, a2_slots) = of("a");
    assert_eq!(a1_slots, a2_slots, "one tenant keys one chain");
    let a_waits = {
        let (stores, slots) = (stores.clone(), a2_slots.clone());
        tokio::spawn(async move {
            crate::pipeline::coalesce::before_pass(&stores, a2, 0, &slots, || {}).await
        })
    };
    settle_tasks().await;
    assert!(!a_waits.is_finished(), "a's second waits on a's first");
    written(&stores, a1, &tokens);
    stores.kv.lock().freeze(a1, 65).unwrap();
    SealOnLanding {
        claims,
        stores: stores.clone(),
        ws: a1,
        start: 0,
        slots: a1_slots,
        page_size: 16,
        failure: PipelineFailure::default(),
    }
    .landed(true);
    assert!(
        a_waits.await.unwrap().is_none(),
        "sealed: nothing left to claim"
    );
    // Lookup, while a's first is live: a's second maps it in, b nothing.
    assert_eq!(looked(a2, &a2_slots), 64, "a maps a's four sealed pages");
    let (b2, b2_slots) = of("b");
    assert_eq!(looked(b2, &b2_slots), 0, "b finds none of a's");
    // Keep: a's sets gone, their prefix kept for a alone.
    drop(b_claims);
    {
        let mut kv = stores.kv.lock();
        let epoch = kv.current_epoch();
        for ws in [a1, a2, b1, b2] {
            kv.release_working_set(ws, epoch);
        }
        kv.retire_idle();
        assert!(!kv.cached_runs().is_empty(), "a's prefix is kept");
    }
    let (b3, b3_slots) = of("b");
    assert_eq!(looked(b3, &b3_slots), 0, "b finds nothing a kept");
    let (a3, a3_slots) = of("a");
    assert_eq!(looked(a3, &a3_slots), 64, "a finds what a kept");
    // A private set with a prompt of its own: no one maps it while it
    // lives, it looks nothing up, and it leaves nothing kept.
    let mine: Vec<u32> = (0..65).map(|t| 2900 + t).collect();
    let (p1, p1_slots) = keyed_pass_as(&stores, &mine, None);
    assert_eq!(
        supply(
            &stores,
            p1,
            &rows(0, &mine),
            &mine[..].into(),
            &p1_slots,
            Attach::No,
            65,
            16,
            None
        )
        .rows,
        0,
        "a private set looks nothing up"
    );
    written(&stores, p1, &mine);
    {
        let mut kv = stores.kv.lock();
        kv.freeze(p1, 65).unwrap();
        kv.seal_rows(p1, 0, &p1_slots, 16).unwrap();
        assert!(kv.share(p1, tenant_of("a")).is_err(), "too late to ask");
    }
    let (a4, a4_slots) = keyed_pass_as(&stores, &mine, Some(tenant_of("a")));
    assert_ne!(a4_slots, p1_slots);
    assert_eq!(
        supply(
            &stores,
            a4,
            &rows(0, &mine),
            &mine[..].into(),
            &a4_slots,
            Attach::Kv,
            65,
            16,
            None
        )
        .rows,
        0,
        "a live private set is no one's to map"
    );
    let kept = {
        let mut kv = stores.kv.lock();
        let before = kv.cached_runs().len();
        let epoch = kv.current_epoch();
        kv.release_working_set(p1, epoch);
        kv.retire_idle();
        kv.cached_runs().len() - before
    };
    assert_eq!(kept, 0, "a private set keeps nothing at release");
}

/// A shard drops idle cache on its own, and may between a lookup and the
/// fire that reads what it found, which was then refused ("not resident")
/// and its request failed. What a pass maps is pinned there first: a page
/// gone by then is not mapped, the lookup made again without it, and what
/// the pass maps is what it pinned.
#[tokio::test(flavor = "current_thread")]
async fn a_hit_is_pinned_on_the_shard_before_it_is_mapped() {
    use ::engine::wire::ShardMutation;
    let model = crate::store::registry::register_model(16, &[64], &[4]);
    let stores = crate::store::registry::get(model, 0);
    let tracker = Arc::new(crate::store::vm::VmTracker::new(64));
    {
        let mut kv = stores.kv.lock();
        kv.set_keeps(true);
        kv.attach_vm_tracker(Arc::clone(&tracker));
    }
    let tokens: Vec<u32> = (0..65).map(|t| 3300 + t).collect();
    let share = || Some(crate::policy::share::test_tenant());
    // A long prompt and a short one that is its first half, both kept.
    for upto in [65, 33] {
        let (ws, slots) = keyed_pass_as(&stores, &tokens[..upto], share());
        written(&stores, ws, &tokens[..upto]);
        let mut kv = stores.kv.lock();
        kv.freeze(ws, upto as u64).unwrap();
        kv.seal_landed(ws, 0, &slots, 16).unwrap();
        let epoch = kv.current_epoch();
        kv.release_working_set(ws, epoch);
        kv.retire_idle();
    }
    let (mut engine, _, _) = crate::store::vm::tests::open_mock_vm_group(false);
    tracker.flush_pending_ops(&mut engine).unwrap();

    let (ws, slots) = keyed_pass_as(&stores, &tokens, share());
    let full = rows(0, &tokens);
    let asked = Mutex::new(Vec::new());
    let pin = |ops: Vec<ShardMutation>| {
        let pages: Vec<u32> = (ops.iter())
            .flat_map(|op| match op {
                ShardMutation::PinPages { pages, .. } => pages.clone(),
                op => panic!("{op:?}"),
            })
            .collect();
        let mut asked = asked.lock().unwrap();
        asked.push(pages.clone());
        // The shard dropped the third page of the long prompt.
        let gone = (asked.len() == 1).then(|| ::engine::Error::NotResident {
            kind: "Kv",
            id: pages[2],
        });
        async move { gone.map_or(Ok(()), |gone| Err(gone.into())) }
    };
    let held =
        super::promote::hold_cached(&stores, ws, &full, &slots, Attach::Kv, 65, 16, pin).await;
    let asked = asked.into_inner().unwrap();
    assert_eq!(asked.iter().map(Vec::len).collect::<Vec<_>>(), [4, 2]);
    let supplied = supply(
        &stores,
        ws,
        &full,
        &full.lanes[0].tokens[..].into(),
        &slots,
        Attach::Kv,
        65,
        16,
        Some(held.run()),
    );
    assert_eq!(supplied.rows, 32, "the short prompt's pages");
    let kv = stores.kv.lock();
    let mapped: Vec<u32> = (0..2).map(|at| kv.lookup(ws, at).unwrap().0).collect();
    assert_eq!(mapped, asked[1], "what was pinned");
}

async fn settle_tasks() {
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
}

// A fold the device counts, between its fire's submit and its settle:
// the set is not forked, kept or moved, and what waits for it is woken
// by the fire's end, however it ends.

use super::lifecycle_tests::{TestContext, resolve_test_completion};
use crate::store::rs::RsWorkingSetId;

/// One fire in flight on a pipeline, on a working set frozen at 4 in
/// both stores with 12 slots reserved.
struct Flight {
    stores: Stores,
    fires: PendingFires,
    completion: crate::engine::WorkItemCompletion,
    failure: PipelineFailure,
    kv: KvWorkingSet,
    rs: RsWorkingSetId,
    /// Where the pass's fires are staged from.
    cursor: CursorCell,
    /// What its first lane reports under, where the device counts.
    tag: u64,
}

impl Flight {
    /// The set's one folded length, whether it is all the set has
    /// folded, and the fires on their way that fold it by a count
    /// placed when they settle.
    fn length(&self) -> (u64, bool, u32) {
        let kv = self.stores.kv.lock();
        (
            kv.folded(self.kv.id).unwrap(),
            kv.folded_exact(self.kv.id).unwrap(),
            kv.unsettled(self.kv.id).unwrap(),
        )
    }

    fn context() -> TestContext {
        TestContext {
            id: uuid::Uuid::new_v4(),
            resources: wasmtime::component::ResourceTable::new(),
        }
    }
}

/// `exact` is whether the host knew the folded length when it planned
/// the fold: not while an earlier fire's fold is on its way unplaced.
/// The fire's eight rows land at slot 4.
fn in_flight(fold: &geometry::Fold, exact: bool) -> Flight {
    in_flight_on(fold, exact, true)
}

/// `recurrent` is whether the pass keeps recurrent state: a pass that
/// keeps none folds its set with the recurrent store left out.
fn in_flight_on(fold: &geometry::Fold, exact: bool, recurrent: bool) -> Flight {
    let (model, stores, id) = frozen_at(4);
    let rs = state_at(&stores, 4);
    if !exact {
        stores.kv.lock().unsettle(id).unwrap();
    }
    let cell = cursor(12);
    let kv = KvWorkingSet::new(model, 0, id, 8);
    let failure: PipelineFailure = Arc::new(Mutex::new(None));
    let fires = Arc::new(PendingFireQueue::new());
    let part = recurrent.then_some(rs);
    let (completion, tag) = submit(&kv, part, &cell, &fires, &failure, fold);
    Flight {
        stores,
        fires,
        completion,
        failure,
        kv,
        rs,
        cursor: cell,
        tag,
    }
}

/// A fire of a pass on `kv` and `rs`, submitted: its fold placed on the
/// folded length the set states now (frozen as it is prepared, where
/// the host knows the count), its set marked, queued on `fires` behind
/// the pass's fires in flight. Its eight rows land at slot 4. Its
/// completion, and what its first lane reports under, where the device
/// counts.
fn submit(
    kv: &KvWorkingSet,
    rs: Option<RsWorkingSetId>,
    cursor: &CursorCell,
    fires: &PendingFires,
    failure: &PipelineFailure,
    fold: &geometry::Fold,
) -> (crate::engine::WorkItemCompletion, u64) {
    let (completion, tag, fire, unqueued) = stage(kv, rs, cursor, failure, fold);
    unqueued.queue(fires, fire);
    (completion, tag)
}

/// [`submit`] up to the queue: the fire as the engine took it, its
/// pipeline still to queue it.
fn stage(
    kv: &KvWorkingSet,
    rs: Option<RsWorkingSetId>,
    cursor: &CursorCell,
    failure: &PipelineFailure,
    fold: &geometry::Fold,
) -> (
    crate::engine::WorkItemCompletion,
    u64,
    PendingFire,
    Unqueued,
) {
    let stores = crate::store::registry::get(kv.model, kv.engine);
    let pass = lanes_on(&stores, kv.id, &[cursor]);
    let mut req = request(1);
    let mut tags = Vec::new();
    let by = fold_at(
        &pass,
        &[0],
        &[landing(4, 8)],
        fold,
        u64::MAX,
        true,
        rs,
        &mut req,
        &mut tags,
    )
    .expect("the fire folds");
    // Its prepare: a count the host knows is frozen now, in the
    // recurrent state as the fire is reserved and in the KV with its
    // log begun.
    let freeze = frozen_as_prepared(Some(&by));
    if let (Some(to), Some(rs)) = (freeze, rs) {
        let mut store = stores.rs.lock().unwrap();
        let frozen = u64::from(store.frozen(rs).unwrap());
        store.fold(rs, to.saturating_sub(frozen) as u32);
    }
    let start = stores.kv.lock().folded(kv.id).unwrap();
    begin_piece(&mut stores.kv.lock(), kv.id, start, freeze)
        .unwrap()
        .expect("it writes past what is frozen");
    let completion = crate::engine::WorkItemCompletion::deferred_with_guard(None);
    let mut parts = vec![FireWs {
        ws: kv.id,
        kvtxn: KvTxnGuard::new(kv.model, kv.engine, None),
        log: None,
        lease: kv.fire_lease().expect("lease the submitted working set"),
        fold: Some(FoldAt { by, decoded: false }),
        reports: tags,
        staged: None,
    }];
    // The submit.
    mark_device_folds(&stores, &completion, &mut parts);
    unsettle(&stores, &completion, &mut parts);
    let unqueued = Unfired::new(failure).submitted();
    let fire = PendingFire {
        completion: completion.clone(),
        checkpoints: Vec::new(),
        kv: parts,
        device_geometry: true,
        rstxn: RsTxnsGuard::new(kv.model, kv.engine, None),
        model: kv.model,
        engine: kv.engine,
        fwd_rep: u32::MAX,
        cells: Vec::new(),
        reads: Vec::new(),
        failure: failure.clone(),
        retired: None,
        lane: None,
    };
    // Its rows land where the device says: the cursor no longer knows
    // where they end.
    advance_cursor(cursor, None, None);
    (completion, req.lanes[0].reports, fire, unqueued)
}

/// A process at its end, as the SDK's `run_ahead` leaves it: its
/// pipeline closed with its last fire still in flight, a fire that folds
/// by a count the device computes a set that keeps no recurrent state,
/// frozen at 4 and still in the process's table.
pub(crate) struct Ending {
    resources: wasmtime::component::ResourceTable,
    pub(crate) residency: Arc<Mutex<crate::inferlet::process::ProcessResidency>>,
    /// The set's rep in the table.
    pub(crate) ws: u32,
    /// Its KV working set, whose folded length is the set's.
    kv_id: WorkingSetId,
    pub(crate) stores: crate::store::registry::Stores,
    completion: crate::engine::WorkItemCompletion,
    tag: u64,
    /// Stands where the pass does. A pass dropped with a fire on its way
    /// is handed to its last pending fire ([`retire_pass`]) and keeps
    /// its pipeline's queue until that fire is finalized; no pass can
    /// be bound without an engine.
    _pass: PendingFires,
}

impl Ending {
    /// Its KV working set.
    pub(crate) fn kv_id(&self) -> WorkingSetId {
        self.kv_id
    }

    /// The process's table, as its end hands it to the teardown.
    pub(crate) fn table(&mut self) -> wasmtime::component::ResourceTable {
        std::mem::replace(
            &mut self.resources,
            wasmtime::component::ResourceTable::new(),
        )
    }

    /// The device ran the fire to its end and counted `fold` more
    /// slots frozen.
    pub(crate) fn settle(&self, fold: u32) {
        record_kv_writes(vec![report(self.tag, fold)]);
        resolve_test_completion(&self.completion, false);
    }
}

/// `dropped` is whether the guest dropped its pipeline too, as the end
/// of its `main` does, or only closed it.
pub(crate) async fn ending(dropped: bool) -> Anyhow<Ending> {
    use crate::inferlet::process::residency::ResidentPipeline;
    let model = crate::store::registry::register_model(4, &[8], &[1]);
    let stores = crate::store::registry::get(model, 0);
    let id = {
        let mut kv = stores.kv.lock();
        let id = kv.create_working_set();
        kv.fold(id, 4, false).unwrap();
        id
    };
    let kv = KvWorkingSet::new(model, 0, id, 8);
    let cell = cursor(12);
    let mut ctx = Flight::context();
    let pipeline = ctx.resources.push(Pipeline::new())?;
    let rep = pipeline.rep();
    let (fires, failure, scope) = {
        let pipeline = ctx.resources.get(&pipeline)?;
        (
            pipeline.fires.clone(),
            pipeline.failure.clone(),
            pipeline.scope.clone(),
        )
    };
    // As the host registers a pipeline its guest makes.
    let residency = Arc::new(Mutex::new(
        crate::inferlet::process::ProcessResidency::default(),
    ));
    residency.lock().unwrap().pipelines.push(ResidentPipeline {
        scope: scope.clone(),
        fires: Arc::downgrade(&fires),
    });
    assert_eq!(kv.claim_pipeline_scope(&scope), Ok(()));
    let fold = geometry::Fold::Device;
    let (completion, tag) = submit(&kv, None, &cell, &fires, &failure, &fold);
    pipeline_close(&mut ctx, Resource::new_borrow(rep)).await?;
    if dropped {
        pipeline_drop(&mut ctx, pipeline).await?;
    }
    assert!(
        !fires.lock().unwrap().is_empty() && stores.kv.lock().unsettled(id).unwrap() == 1,
        "a close does not wait for a fire in flight"
    );
    let kv = ctx.resources.push(kv)?.rep();
    let ws = crate::inferlet::host::working_set::WorkingSet {
        kv,
        rs: None,
        cursor: cell.clone(),
    };
    let ws = ctx.resources.push(ws)?.rep();
    Ok(Ending {
        resources: ctx.resources,
        residency,
        ws,
        kv_id: id,
        stores,
        completion,
        tag,
        _pass: fires,
    })
}

/// A fire that fails ends its pipeline and the sets the pipeline owns:
/// closed and drained, it passes none of them to another pipeline, and
/// the refusal names it and its first failure. The cursor the failed
/// fire moved when it was staged is not moved back, which is why: here
/// its fold stays counted as on its way and its tail unknown. A set
/// whose pipeline's fires all served passes on as it did. Neither
/// passes on while its fire, out of the queue, is still being
/// finalized.
#[tokio::test(flavor = "current_thread")]
async fn a_set_of_a_failed_pipeline_fires_on_no_other() -> Anyhow<()> {
    use crate::store::{PipelineScope, ScopeRefusal};
    for failed in [true, false] {
        let flight = in_flight(&geometry::Fold::Device, true);
        let mut ctx = Flight::context();
        let fires = Arc::downgrade(&flight.fires);
        let own = PipelineScope::failing_as(flight.failure.clone(), move || {
            fires.upgrade().is_none_or(|fires| fires.drained())
        });
        let rs = RsWorkingSet::new(
            flight.kv.model,
            0,
            flight.rs,
            crate::store::rs::RsGeometry {
                state_size: 8,
                buffer_page_tokens: 4,
            },
        );
        assert_eq!(flight.kv.claim_pipeline_scope(&own), Ok(()));
        assert_eq!(rs.claim_pipeline_scope(&own), Ok(()));

        // A fire that failed before it ran reports nothing.
        if !failed {
            record_kv_writes(vec![report(flight.tag, 3)]);
        }
        resolve_test_completion(&flight.completion, failed);
        own.close();
        let next = PipelineScope::new(|| true);

        // The fire leaves its pipeline's queue ahead of its failure
        // being written, as every finalizer takes it: under the gate.
        // Until the gate lifts the set is still its pipeline's, however
        // the fire ended.
        {
            let _gate = flight.fires.finalize_guard().await;
            let op = pop_settled(Some(&flight.fires)).expect("the fire settled");
            let finalized = finalize_op_await(op).await;
            assert!(flight.fires.lock().unwrap().is_empty());
            assert_eq!(flight.failure.lock().unwrap().as_ref(), None);
            let held = Err(ScopeRefusal::Held(own.id()));
            assert_eq!(flight.kv.claim_pipeline_scope(&next), held);
            assert_eq!(rs.claim_pipeline_scope(&next), held);
            complete_finalize(&mut ctx, finalized);
        }

        let staged = flight.cursor.lock().unwrap().clone();
        if !failed {
            assert_eq!(flight.length(), (7, true, 0));
            assert_eq!(flight.kv.claim_pipeline_scope(&next), Ok(()));
            assert_eq!(rs.claim_pipeline_scope(&next), Ok(()));
            continue;
        }
        assert!(
            !flight.length().1 && staged.tail.is_none(),
            "the set stands as the failed fire staged it: {staged:?}, {:?}",
            flight.length()
        );
        let reason = flight.failure.lock().unwrap().clone().expect("it failed");
        let refused = ScopeRefusal::Failed {
            owner: own.id(),
            reason,
        };
        assert_eq!(flight.kv.claim_pipeline_scope(&next), Err(refused.clone()));
        assert_eq!(rs.claim_pipeline_scope(&next), Err(refused.clone()));
        let text = refused.to_string();
        assert!(
            text.contains("which failed (pipeline: forward failed") && text.contains("test"),
            "{text}"
        );
    }
    Ok(())
}

// A pass that runs ahead submits a frame's fires one after another, and
// the scheduler dispatches none of them before the frame's last has
// arrived. A fire behind one that folds by a count the device computes
// is therefore staged before that count exists.

/// A prompt read in passes each made while the ones before are on their way:
/// none but the first can be hashed as it is made, starting inside a page
/// no one has logged yet, and all of it seals once they land, keyed as in
/// one pass.
#[test]
fn a_prompt_read_in_passes_ahead_of_each_other_seals_whole() {
    use crate::policy::share::tenant_of;
    use crate::store::kv::hash::Rows;
    let model = crate::store::registry::register_model(16, &[64], &[4]);
    let stores = crate::store::registry::get(model, 0);
    let tokens: Vec<u32> = (0..70).map(|t| 3100 + t).collect();
    let (ws, whole) = keyed_pass_as(&stores, &tokens, Some(tenant_of("a")));
    written(&stores, ws, &tokens);
    let mut kv = stores.kv.lock();
    let passes = [0u64..20, 20..41, 41..70].map(|slots| {
        let of = slots.start as usize..slots.end as usize;
        let named = Rows::holding(&tokens[of], 0, &[]);
        if slots.start > 0 {
            assert!(kv.chain_root(ws, slots.start, 16).unwrap().is_none());
        }
        let Some(LogRows::Known { start, rows }) = known_rows(&named, slots.start, &slots) else {
            panic!("the rows a pass keys are known");
        };
        (kv.log_begin(ws, slots.start).unwrap(), start, rows)
    });
    let keys = crate::store::kv::KvStore::fresh_page_keys(&whole, 16);
    assert_eq!(
        kv.key_at(ws, 3, 16).unwrap(),
        None,
        "no one has logged them"
    );
    for (seq, start, rows) in &passes {
        kv.log_end(ws, *seq, Some((*start, rows))).unwrap();
    }
    // A state kept at a page's end goes by the name a later pass asks for.
    assert_eq!(kv.key_at(ws, 3, 16).unwrap(), Some(keys[2]));
    assert_eq!(kv.fold(ws, 70, false).unwrap(), 4, "every whole page");
    assert_eq!(kv.cached_run(&keys).len(), 4, "keyed as one pass keys them");
}

/// A set maps in what its scope holds of a sequence with a clip in it, up to
/// where another clip, or the same one heard otherwise, stands in its place;
/// a scope that holds none of it, or a set that shares nothing, answers 0.
#[tokio::test(flavor = "current_thread")]
async fn a_set_holds_what_its_scope_heard_and_no_other_clip() {
    use crate::policy::share::tenant_of;
    use crate::store::kv::hash::Rows;
    let model = crate::store::registry::register_model(16, &[64], &[4]);
    let stores = crate::store::registry::get(model, 0);
    stores.kv.lock().set_keeps(true);
    let talk = |clip: u8, how: &[u8]| {
        let name = heard_name("program", &[clip; 32], &[], how);
        let mut rows = Rows::holding(&[5; 16], 0, &[]);
        rows.extend(&Rows::of_run(20, 0, name, 0));
        rows.extend(&Rows::holding(&[6; 30], 0, &[]));
        rows
    };
    let heard = talk(1, b"encode");
    let first = {
        let ws = stores.kv.lock().create_working_set();
        stores.kv.lock().share(ws, tenant_of("a")).unwrap();
        written(&stores, ws, &[0; 66]);
        let mut kv = stores.kv.lock();
        kv.log_rows(ws, 0, &heard).unwrap();
        assert_eq!(kv.fold(ws, 66, false).unwrap(), 4, "its whole pages seal");
        ws
    };
    let mut ctx = super::lifecycle_tests::TestContext {
        id: uuid::Uuid::new_v4(),
        resources: wasmtime::component::ResourceTable::new(),
    };
    let mut held = async |tenant: Option<&str>, rows: &Rows| {
        let id = stores.kv.lock().create_working_set();
        if let Some(tenant) = tenant {
            stores.kv.lock().share(id, tenant_of(tenant)).unwrap();
        }
        let ws = KvWorkingSet::new(model, 0, id, 16);
        let cursor = CursorCell::default();
        let at = uuid::Uuid::new_v4();
        let answered = hold_prefix(&mut ctx, &ws, None, &cursor, at, rows).await;
        let rows = answered.unwrap().unwrap();
        assert_eq!(stores.kv.lock().folded(id).unwrap(), u64::from(rows));
        assert_eq!(cursor.lock().unwrap().tail, Some(rows));
        let again = hold_prefix(&mut ctx, &ws, None, &cursor, at, &talk(1, b"encode")).await;
        assert_eq!(again.unwrap().is_err(), rows > 0, "asked of a fresh set");
        rows
    };
    assert_eq!(held(Some("a"), &heard).await, 64);
    assert_eq!(
        held(Some("a"), &talk(2, b"encode")).await,
        16,
        "another clip"
    );
    assert_eq!(
        held(Some("a"), &talk(1, b"louder")).await,
        16,
        "heard otherwise"
    );
    assert_eq!(held(Some("b"), &heard).await, 0, "another tenant's");
    assert_eq!(held(None, &heard).await, 0, "a set that shares nothing");
    let epoch = stores.kv.lock().current_epoch();
    stores.kv.lock().release_working_set(first, epoch);
}
