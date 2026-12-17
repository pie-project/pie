//! A fire's units against a small device pool, through [`reserve`] and
//! the planner's grant as a pass asks it: a unit is one KV working set's
//! lanes, with every page they read and write (what they share counted).
//! Over-demand is served slower; only a unit past the whole device is
//! refused, by name and at once.
use super::lifecycle_tests::TestContext;
use super::*;
use crate::store::kv::page_table::WorkingSetId;
use crate::store::registry::Stores;

const PAGE: u32 = 4;

/// A device of `pages` pages, a planner the test's process asks (on an
/// engine slot of its own, `engine`), and that process.
fn device(engine: usize, pages: usize) -> (usize, Stores, TestContext) {
    let model = crate::store::registry::register_model(PAGE, &[pages], &[1]);
    device_of(engine, model)
}

fn device_of(engine: usize, model: usize) -> (usize, Stores, TestContext) {
    let stores = crate::store::registry::get(model, 0);
    let planner = crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, false),
    ));
    crate::planner::init_planner(0, engine, planner);
    let pid = uuid::Uuid::new_v4();
    crate::planner::place(pid, engine);
    let planner = crate::planner::planner_of(pid).expect("installed");
    planner.register(pid);
    planner.note_admitted(pid);
    let ctx = TestContext {
        id: pid,
        resources: wasmtime::component::ResourceTable::new(),
    };
    (model, stores, ctx)
}

/// A fresh set of `stores` reserving `pages` pages, the first `held`
/// of them written and mapped on the device.
fn set(model: usize, stores: &Stores, pages: u64, held: u64) -> KvWorkingSet {
    let mut kv = stores.kv.lock();
    let ws: WorkingSetId = kv.create_working_set();
    kv.reserve(ws, pages).unwrap();
    if held > 0 {
        let indexes: Vec<u64> = (0..held).collect();
        let need = kv.write_demand(ws, &indexes).unwrap();
        let mut granted = kv.reserve_device_pages(need).unwrap();
        let prepared = kv
            .prepare_write_reserved(ws, &indexes, &mut granted)
            .unwrap();
        let commits: Vec<_> = (0..held)
            .map(|_| crate::store::kv::write::PageCommit {
                token_hashes: Vec::new(),
                page_hash: None,
            })
            .collect();
        let seq = kv.publish_prepared(prepared, &commits).unwrap();
        kv.settle(seq);
    }
    KvWorkingSet::new(model, 0, ws, PAGE)
}

/// One fire writing `spans` (in pages), a set each, as a pass's lanes.
async fn fire(
    ctx: &mut TestContext,
    model: usize,
    stores: &Stores,
    sets: &[(&KvWorkingSet, std::ops::Range<u64>)],
) -> Result<Reserved, String> {
    let sets: Vec<(&KvWorkingSet, Written)> = sets
        .iter()
        .map(|(set, span)| (*set, Written::Span(span.clone())))
        .collect();
    let failure = PipelineFailure::default();
    let none = || Ok(rs::RsPlan::Groups(Vec::new()));
    let (on, id) = ((model, 0), uuid::Uuid::new_v4());
    let asked = reserve(ctx, on, stores, id, &failure, &sets, &[], &[], 0, none);
    tokio::time::timeout(std::time::Duration::from_secs(5), asked)
        .await
        .expect("answered at once, never parked")
}

/// A lane whose rows alone are past the whole device is refused at
/// its submit, by name, and the planner is never asked to hold it.
#[tokio::test(flavor = "current_thread")]
async fn a_lane_past_the_device_alone_is_refused_at_submit() {
    let (model, stores, mut ctx) = device(92, 8);
    let lane = set(model, &stores, 9, 0);
    let refused = fire(&mut ctx, model, &stores, &[(&lane, 0..9)])
        .await
        .err()
        .expect("nine pages of eight");
    assert!(
        refused.contains("device memory can never hold this need: 9 pages")
            && refused.contains("past the whole 8-page device pool"),
        "{refused}"
    );
    let planner = crate::planner::planner_of(ctx.id).unwrap();
    assert!(!planner.demand_waits(), "nothing parked");
}

/// A lane is all it reads beside what it writes: one holding six pages
/// that asks three more of an eight-page device could never fire
/// alone, though its new rows fit what is free. It is refused at once
/// by name, where it parked until the planner failed its process as a
/// hog.
#[tokio::test(flavor = "current_thread")]
async fn a_lane_whose_prefix_and_rows_pass_the_device_is_refused_at_once() {
    let (model, stores, mut ctx) = device(93, 8);
    let lane = set(model, &stores, 9, 6);
    let refused = fire(&mut ctx, model, &stores, &[(&lane, 6..9)])
        .await
        .err()
        .expect("six held and three asked of eight");
    assert!(
        refused.contains("device memory can never hold this need: 9 pages"),
        "{refused}"
    );
    // Asked alone, two of its pages fit beside what it holds.
    let fits = fire(&mut ctx, model, &stores, &[(&lane, 6..8)]).await;
    drop(fits.expect("eight of eight").unfired.submitted());
}

/// A save of 65 chunks inside a reply's fire goes only where no room stands
/// free and no idle save gives it; the reply neither waits nor loses its own.
#[tokio::test(flavor = "current_thread")]
async fn a_save_inside_a_fire_never_holds_up_the_reply() {
    use crate::store::shared::{SharedPool, tests::windowed::windowed_facts};
    use futures::FutureExt;
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    // Chunks past the reply's own, another queued, the idle save, saves kept.
    let cases = [
        (60, false, "none", 0),
        (65, true, "none", 1),
        (65, false, "apart", 1),
        (65, false, "shared", 0),
        (65, false, "read", 0),
    ];
    for (at, (spare, queued, idle, kept)) in cases.into_iter().enumerate() {
        let mut facts = windowed_facts();
        facts.record_bytes = 65 * facts.chunk_bytes;
        (facts.segments.committed, facts.segments.max) = (1, 1);
        facts.weights.clear();
        facts.shapes[1].kind = ::engine::chunk::SlotKind::Fixed { pieces: 65 };
        facts.shapes[1].role = ::engine::chunk::SlotRole::Ring;
        (facts.shapes[1].slots_per_chunk, facts.shapes[1].slot_bytes) = (1, facts.chunk_bytes);
        facts.windowed.truncate(1);
        (facts.windowed[0].window, facts.windowed[0].bytes) = (1024, facts.record_bytes);
        facts.total_chunks = facts.act_chunks_max() + 5 + 65 + spare;
        facts.segment_chunks = facts.total_chunks;
        let held = crate::store::registry::EngineStores {
            shared: Some(Arc::new(Mutex::new(SharedPool::new(&facts, 1024).unwrap()))),
            ..Default::default()
        };
        let model = crate::store::registry::register_model_with_chunks(16, &[held]);
        let (model, stores, mut ctx) = device_of(101 + at, model);
        let lane = set(model, &stores, 64, 59);
        let written = |landed: bool| {
            let mut rs = stores.rs.lock().unwrap();
            let state = rs.create_working_set(crate::store::rs::RsGeometry {
                state_size: facts.record_bytes,
                buffer_page_tokens: 16,
            });
            let first = rs::prepare(&mut rs, state, 944).unwrap();
            rs::settle(&mut rs, first.txn.filter(|_| landed));
            state
        };
        let state = written(true);
        let fork = || (stores.rs.lock().unwrap()).checkpoint_ahead(state).unwrap();
        let keep = |save| (stores.rs.lock().unwrap()).keep(save, Default::default(), None);
        match idle {
            "apart" | "read" => keep(written(idle == "apart")),
            "shared" => keep(fork().unwrap()),
            _ => {}
        }
        let planner = crate::planner::planner_of(ctx.id).unwrap();
        let [mut page, mut ask] = [crate::planner::Demand::default(); 2];
        (page.kv_pages, ask.rs.slots) = (1, 2);
        // A running reply: its own pages never wait behind a newcomer's ask.
        drop(planner.grant_now(ctx.id, page).unwrap());
        let other = uuid::Uuid::new_v4();
        planner.register(other);
        let waiting = &mut Box::pin(planner.acquire(other, other, ask));
        assert!(!queued || waiting.now_or_never().is_none());
        let (on, id, fail) = ((model, 0), ctx.id, PipelineFailure::default());
        let (sets, ids) = ([(&lane, Written::Span(59..64))], [state]);
        let plan = || {
            Ok(rs::RsPlan::Groups(vec![rs::GroupPlan {
                lanes: vec![0],
                writes: None,
                fold: rs::GroupFold::Host(80),
                snapshots: vec![64],
                beams: false,
            }]))
        };
        let ask = reserve(&mut ctx, on, &stores, id, &fail, &sets, &[], &ids, 0, plan);
        let reserved = ask
            .now_or_never()
            .unwrap_or_else(|| panic!("case {at} waits"));
        let reserved = reserved.expect("goes on");
        assert_eq!(reserved.rs.snapshots.len(), kept, "case {at}");
        let stands = stores.rs.lock().unwrap().holds_checkpoints();
        assert_eq!(stands, ["shared", "read"].contains(&idle), "case {at}");
    }
}
