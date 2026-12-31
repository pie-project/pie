//! What a program let go behind passes it ran ahead, on a pipeline it closed:
//! back once they land, though its next pass is what waits for it.

use super::lifecycle_tests::resolve_test_completion;
use super::*;
use std::time::Duration;

use crate::engine::WorkItemCompletion;
use crate::inferlet::process::residency::{ProcessResidency, ResidentPipeline, register_residency};
use crate::planner::{Acquired, Demand, RegistryPool, ResidencyPlanner};
use crate::store::kv::page_table::WorkingSetId;
use crate::store::registry::{EngineStores, Stores, get, register_model_with_chunks};
use crate::store::rs::{RsUnits, RsWorkingSetId};
use crate::store::vm::VmTracker;

const PAGE: u32 = 16;

/// A pool of `chunks` for state and kv, its budget all of them but `guest`:
/// seven kv pages a chunk, seventeen pieces of a record of 334, two buffered
/// rows. As a song's model states them at 14 GiB.
fn song(chunks: u32, guest: u32) -> (usize, Stores) {
    use engine::chunk::{
        ChunkFacts, Growth, Reserved, ReservedRun, SegmentFacts, ShapeId, SlotKind, SlotRole,
        SlotShape,
    };
    const CHUNK: u64 = 7 * 17 * 2 * 64;
    let list = |tokens| SlotKind::List {
        tokens,
        rate: 1,
        window: None,
    };
    let shape = |id, kind, slots_per_chunk: u32, role| SlotShape {
        id: ShapeId(id),
        kind,
        slot_bytes: CHUNK / u64::from(slots_per_chunk),
        slots_per_chunk,
        sets_per_working_set: 1,
        rows: Vec::new(),
        pinned: None,
        role,
    };
    let facts = ChunkFacts {
        chunk_bytes: CHUNK,
        total_chunks: chunks + 1,
        segment_chunks: chunks + 1,
        segments: SegmentFacts {
            committed: 1,
            max: 1,
            growth: Growth::Fixed,
        },
        reserved: vec![ReservedRun {
            what: Reserved::Null,
            first: 0,
            chunks: 1,
        }],
        shapes: vec![
            shape(0, list(PAGE), 7, SlotRole::State),
            shape(1, list(1), 2, SlotRole::RsBuffer),
            shape(2, SlotKind::Fixed { pieces: 334 }, 17, SlotRole::State),
        ],
        act_chunks: vec![(1024, 0)],
        act_replay: vec![crate::store::shared::rows_only(1024)],
        record_bytes: 334 * CHUNK / 17,
        ..ChunkFacts::default()
    };
    facts.validate().unwrap();
    let pool = crate::store::shared::SharedPool::new(&facts, 256).unwrap();
    let model = register_model_with_chunks(
        PAGE,
        &[EngineStores {
            pools: crate::store::chunks::StorePools::of(&facts).unwrap(),
            max_context: 256,
            shared: Some(Arc::new(Mutex::new(pool))),
            tiers: crate::store::shared::Tiers::of(&facts).unwrap(),
        }],
    );
    let stores = get(model, 0);
    let tracker = Arc::new(VmTracker::new(1024));
    stores.kv.lock().attach_vm_tracker(Arc::clone(&tracker));
    (stores.rs.lock().unwrap()).attach_vm_tracker(Arc::clone(&tracker));
    tracker.on_capacity(::engine::CapacityUpdate {
        target_capacity_pages: (chunks - guest) * 7,
        guest_chunks: guest,
        guest_open: guest,
        refused_at: None,
        pinned_pages: 0,
        max_fire_tokens: 0,
        pressure: 0.0,
        host_room: None,
    });
    (model, stores)
}

/// A pass still queued on its pipeline: it writes `pages` fresh kv pages of a
/// set of its own, and a state of its own.
struct RanAhead {
    set: WorkingSetId,
    state: RsWorkingSetId,
    op: PendingOp,
    completion: WorkItemCompletion,
}

impl RanAhead {
    fn of(model: usize, stores: &Stores, pages: u64) -> Self {
        let (set, txn) = {
            let mut kv = stores.kv.lock();
            let set = kv.create_working_set();
            kv.reserve(set, pages).unwrap();
            let mut granted = kv.reserve_device_pages(pages as usize).unwrap();
            let written: Vec<u64> = (0..pages).collect();
            let prepared = kv::prepare_explicit_reserved(&mut kv, set, &written, &mut granted);
            (set, prepared.unwrap().1)
        };
        let (state, written) = {
            let mut rs = stores.rs.lock().unwrap();
            let state = rs.create_working_set(GEOMETRY);
            (state, rs::prepare(&mut rs, state, 1).unwrap().txn)
        };
        let completion = WorkItemCompletion::deferred_with_guard(None);
        let mut kvtxn = KvTxnGuard::new(model, 0, Some(txn));
        kvtxn.retire_on(&completion);
        let lease = KvWorkingSet::new(model, 0, set, PAGE).fire_lease().unwrap();
        let op = PendingOp::Fire(PendingFire {
            completion: completion.clone(),
            checkpoints: Vec::new(),
            kv: vec![FireWs {
                ws: set,
                kvtxn,
                log: None,
                lease,
                fold: None,
                reports: Vec::new(),
                staged: None,
            }],
            device_geometry: true,
            rstxn: RsTxnsGuard::new(model, 0, written),
            model,
            engine: 0,
            fwd_rep: u32::MAX,
            cells: Vec::new(),
            reads: Vec::new(),
            failure: Arc::new(Mutex::new(None)),
            retired: None,
            lane: None,
        });
        Self {
            set,
            state,
            op,
            completion,
        }
    }

    /// The guest lets its state go (its kv set it held by the fire's lease
    /// alone).
    fn let_go(self, stores: &Stores) -> (PendingOp, WorkItemCompletion) {
        (stores.rs.lock().unwrap()).release_working_set(self.state);
        (self.op, self.completion)
    }
}

const GEOMETRY: crate::store::rs::RsGeometry = crate::store::rs::RsGeometry {
    state_size: 64,
    buffer_page_tokens: 1,
};

/// A process whose closed pipeline has `passes` still queued.
fn closed_behind(
    planner: &Arc<ResidencyPlanner>,
    passes: Vec<PendingOp>,
) -> (uuid::Uuid, PendingFires, Arc<Mutex<ProcessResidency>>) {
    use futures::FutureExt;
    let fires: PendingFires = Arc::new(PendingFireQueue::from_queue(passes.into()));
    let scope = crate::store::PipelineScope::new(|| false);
    scope.close();
    let residency = Arc::new(Mutex::new(ProcessResidency::default()));
    residency.lock().unwrap().pipelines.push(ResidentPipeline {
        scope,
        fires: Arc::downgrade(&fires),
    });
    let pid = uuid::Uuid::new_v4();
    register_residency(pid, Arc::downgrade(&residency));
    planner.register(pid);
    assert!(planner.admit(pid).now_or_never().is_some());
    planner.note_admitted(pid);
    (pid, fires, residency)
}

fn planner_of_model(model: usize) -> Arc<ResidencyPlanner> {
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RegistryPool::new(
        model, 0, true,
    ))));
    crate::planner::set_test_planner(model, 0, Some(Arc::clone(&planner)));
    planner
}

/// A song at 14 GiB, its figures as the stall said them: 528 chunks, 501 of
/// them the budget's. Its composer ran two passes past the stop, closed, and
/// let its set go: two states and 129 pages. Its words are read (a state, 164
/// buffered rows, eleven pages), its lyrics ask a state, 632 rows and forty
/// pages: two chunks more than stand free, and 57 come back.
#[tokio::test(flavor = "current_thread")]
async fn a_song_s_lyrics_are_read_in_what_its_composer_let_go() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let (model, stores) = song(527, 26);
    let planner = planner_of_model(model);
    let (first, landed) = RanAhead::of(model, &stores, 65).let_go(&stores);
    let (second, on_its_way) = RanAhead::of(model, &stores, 64).let_go(&stores);
    let words = RsUnits {
        slots: 1,
        pages: 164,
        ..RsUnits::default()
    };
    let _words = stores.rs.lock().unwrap().reserve(words).unwrap();
    let _pages = stores.kv.lock().reserve_device_pages(11).unwrap();
    {
        let forty = stores.kv.lock().reserve_device_pages(40).unwrap();
        let free = stores.rs.lock().unwrap().free();
        assert_eq!((free.slots, free.pages), (17, 668), "as the stall said");
        stores.kv.lock().release_device_reservation(forty);
    }
    let (pid, _fires, _residency) = closed_behind(&planner, vec![first, second]);
    resolve_test_completion(&landed, false);

    let lyrics = Demand {
        kv_pages: 40,
        rs: RsUnits {
            slots: 1,
            pages: 632,
            ..RsUnits::default()
        },
    };
    let asked = tokio::time::timeout(
        Duration::from_secs(10),
        acquire_as_fires_settle(&planner, pid, pid, lyrics),
    );
    // (one of them is still on its way as the lyrics ask)
    let (granted, ()) = tokio::join!(asked, async {
        tokio::time::sleep(Duration::from_millis(50)).await;
        resolve_test_completion(&on_its_way, false);
    });
    match granted.expect("not left waiting") {
        Ok(Acquired::Granted(_)) => {}
        Ok(_) => panic!("granted, not asked again"),
        Err(error) => panic!("it fits what comes back: {error}"),
    }
    crate::planner::set_test_planner(model, 0, None);
}

/// What passes on a closed pipeline let go as they settle is their own: a
/// fork of their set and of their state keeps every page and slot it names,
/// and a saved prompt its pages.
#[tokio::test(flavor = "current_thread")]
async fn a_settled_pass_frees_nothing_a_fork_or_a_saved_prompt_names() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let (model, stores) = song(120, 0);
    let planner = planner_of_model(model);
    let pass = RanAhead::of(model, &stores, 14);
    let set = pass.set;
    let fork = stores.kv.lock().fork(set).unwrap();
    let state = stores.rs.lock().unwrap().fork(pass.state).unwrap();
    // A second fork, its rows sealed, is let go: kept as a saved prompt.
    let keys = {
        let mut kv = stores.kv.lock();
        kv.share(set, crate::policy::share::tenant_of("a")).unwrap();
        let tokens: Vec<u32> = (0..14 * PAGE).collect();
        let rows = kv.slot_hashes(set, 0, &tokens, PAGE).unwrap().unwrap();
        assert_eq!(kv.seal_rows(set, 0, &rows, PAGE, &[]).unwrap(), 14);
        let keys = kv.page_keys(set, 0, &rows, PAGE).unwrap().unwrap();
        kv.set_keeps(true);
        let prompt = kv.fork(set).unwrap();
        kv.set_owner(prompt, uuid::Uuid::new_v4()).unwrap();
        let epoch = kv.current_epoch();
        kv.release_working_set(prompt, epoch);
        assert_eq!(kv.cached_working_sets().len(), 1, "saved");
        keys
    };
    let named = || {
        let kv = stores.kv.lock();
        let pages: Vec<_> = (0..14).map(|at| kv.lookup(fork, at).unwrap()).collect();
        let saved: Vec<_> = (kv.cached_run(&keys).into_iter().zip(&keys))
            .map(|(at, &key)| kv.sealed_page_at(at, key))
            .collect();
        (pages, saved, stores.rs.lock().unwrap().held([state]))
    };
    let before = named();
    let whole: Vec<_> = before.0.iter().copied().map(Some).collect();
    assert_eq!(before.1, whole, "the saved prompt names the same pages");
    let (op, completion) = pass.let_go(&stores);
    let (pid, fires, _residency) = closed_behind(&planner, vec![op]);
    let free = stores.kv.lock().available_pages();
    resolve_test_completion(&completion, false);
    settle_process_fires(pid).await;
    assert!(fires.lock().unwrap().is_empty(), "the pass has settled");
    assert!(stores.kv.lock().page_len(set).is_err(), "its set is gone");
    assert_eq!(named(), before, "both name what they named");
    let after = stores.kv.lock().available_pages();
    assert_eq!(after, free, "no page they name came free");
    crate::planner::set_test_planner(model, 0, None);
}
