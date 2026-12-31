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
        .map(|(set, span)| (*set, Written::Span(span.clone(), span.end)))
        .collect();
    let failure = PipelineFailure::default();
    let none = || Ok(rs::RsPlan::Groups(Vec::new()));
    let id = uuid::Uuid::new_v4();
    let asked = reserve(ctx, (model, 0), stores, id, &failure, &sets, &[], &[], none);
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

/// A sequence holds its context in tokens: 77 rows of a context of 77 are
/// taken, and the 78th is refused though the last page has room for it.
#[tokio::test(flavor = "current_thread")]
async fn a_context_ends_inside_its_last_page() {
    let (model, mut stores, mut ctx) = device(93, 40);
    stores.context = 77;
    let set = set(model, &stores, 20, 0);
    let mut ask = async |end: u64| {
        let sets = [(&set, Written::Span(0..end.div_ceil(PAGE.into()), end))];
        let failure = PipelineFailure::default();
        let none = || Ok(rs::RsPlan::Groups(Vec::new()));
        let id = uuid::Uuid::new_v4();
        reserve(
            &mut ctx,
            (model, 0),
            &stores,
            id,
            &failure,
            &sets,
            &[],
            &[],
            none,
        )
        .await
        .err()
    };
    assert_eq!(ask(77).await, None);
    let refused = ask(78).await.expect("one past the context");
    assert!(
        refused.contains("[context_length_exceeded]")
            && refused.contains("to 78 tokens, past the 77 tokens one sequence holds"),
        "{refused}"
    );
}

/// A codec's rows, whose class reads no row of the kv list, take none of its
/// pages however many it writes; a body's beside it take theirs.
#[tokio::test]
async fn rows_no_class_of_theirs_reads_back_take_no_pages() {
    const ROWS: u32 = 1000;
    let (model, stores, mut ctx) = device(94, 300);
    let (codec, body) = (
        set(model, &stores, u64::from(ROWS.div_ceil(PAGE)), 0),
        set(model, &stores, u64::from(ROWS.div_ceil(PAGE)), 0),
    );
    let lane = |pageless: bool| crate::engine::FireLane {
        lane: ::engine::Lane {
            tokens: vec![0; ROWS as usize],
            pageless,
            ..::engine::Lane::default()
        },
        ..crate::engine::FireLane::default()
    };
    let req = crate::engine::FireRequest {
        lanes: vec![lane(true), lane(false)],
        ..crate::engine::FireRequest::default()
    };
    let written = |at: usize| {
        let span = submit::written_span_of(&req, &[at], stores.page_rows());
        submit::host_written(&req, &[at], &span)
    };
    let sets = [(&codec, written(0)), (&body, written(1))];
    let failure = PipelineFailure::default();
    let none = || Ok(rs::RsPlan::Groups(Vec::new()));
    let id = uuid::Uuid::new_v4();
    let on = (model, 0);
    let asked = reserve(&mut ctx, on, &stores, id, &failure, &sets, &[], &[], none);
    let taken = tokio::time::timeout(std::time::Duration::from_secs(5), asked).await;
    let _taken = taken.expect("it waits for nothing").expect("both fit");
    let kv = stores.kv.lock();
    assert_eq!(kv.mapped_len(codec.id).unwrap(), 0);
    let pages = u64::from(ROWS.div_ceil(PAGE));
    assert_eq!(kv.mapped_len(body.id).unwrap(), pages);
}

/// What a pass of one lane on `set` is stamped, the lane's reading one that
/// reads no row of the kv list: its rows the host's to place, or the
/// device's (`placed`).
fn stamped(
    ctx: &mut TestContext,
    engine: usize,
    set: &KvWorkingSet,
    rows: u32,
    placed: bool,
) -> crate::engine::FireRequest {
    let _lane = crate::scheduler::worker::test_lane::TestLane::install(engine);
    let program = eta_ir::container::TraceContainer::default().encode();
    let program = crate::pipeline::program::alone(program, Vec::new(), rows).unwrap();
    let bound = ::engine::BoundInstance {
        id: ::engine::InstanceId(1),
        program: ::engine::ProgramId(1),
        geometry: Default::default(),
        standing_guest_bytes: 0,
    };
    let mut pass = ForwardPass::default();
    pass.attach_bound(crate::pipeline::instance::BoundForwardPass {
        bound_instance: crate::engine::BoundInstance::new(&bound, 0),
        scheduler: crate::scheduler::scheduler_handle(engine).unwrap(),
        cells: Vec::new(),
        channel_reps: Vec::new(),
        fires: None,
        lanes: Vec::new(),
        kv_lanes: vec![ctx.resources.push(set.clone()).unwrap().rep()],
        rs_ws: Vec::new(),
        failed: None,
        devgeo: placed.then(|| vec![0, 1]),
        decode_envelope: None,
        host_geometry: None,
        host_shadow: shadow::HostShadow::new(&program.bound, program.shadow_plan(), &[]),
        facts: vec![crate::pipeline::instance::LaneFacts {
            pageless: true,
            ..Default::default()
        }],
        counted: None,
        closed: true,
        instance: crate::pipeline::instance::Instance {
            program: Arc::new(program),
            instance_id: 1,
            seeds: Vec::new(),
        },
    })
    .unwrap();
    let pass = ctx.resources.push(pass).unwrap();
    let mut req = crate::engine::FireRequest {
        lanes: vec![crate::engine::FireLane {
            lane: ::engine::Lane {
                tokens: vec![0; rows as usize],
                ..::engine::Lane::default()
            },
            ..crate::engine::FireLane::default()
        }],
        ..crate::engine::FireRequest::default()
    };
    submit::stamp_lane_facts(ctx, &pass, &mut req)
        .unwrap()
        .unwrap();
    req
}

/// Rows the device places land in the slots its program names, through the
/// set's pages, whatever their reading reads: an engine told they have none
/// would lay them one behind the other.
#[tokio::test]
async fn rows_the_device_places_keep_their_pages() {
    let (model, stores, mut ctx) = device(95, 8);
    let set = set(model, &stores, 2, 0);
    assert!(stamped(&mut ctx, 95, &set, PAGE, false).lanes[0].pageless);
    assert!(!stamped(&mut ctx, 95, &set, PAGE, true).lanes[0].pageless);
}

/// A checkpoint is named by its set's pages, and resumed with them: a set
/// that shares takes pages for rows no reading of theirs reads back.
#[tokio::test]
async fn a_set_that_shares_keeps_the_checkpoint_of_rows_no_reading_takes_back() {
    const PAGES: u32 = 2;
    let (model, stores, mut ctx) = device(96, 8);
    let set = set(model, &stores, PAGES.into(), 0);
    {
        let mut kv = stores.kv.lock();
        (kv.share(set.id, crate::policy::share::test_tenant())).unwrap();
        assert!(kv.shares(set.id));
    }
    let req = stamped(&mut ctx, 96, &set, PAGES * PAGE, false);
    let span = submit::written_span_of(&req, &[0], stores.page_rows());
    let sets = [(&set, submit::host_written(&req, &[0], &span))];
    let failure = PipelineFailure::default();
    let none = || Ok(rs::RsPlan::Groups(Vec::new()));
    let id = uuid::Uuid::new_v4();
    let on = (model, 0);
    let asked = reserve(&mut ctx, on, &stores, id, &failure, &sets, &[], &[], none);
    let _taken = asked.await.expect("they fit");
    let state = {
        let mut rs = stores.rs.lock().unwrap();
        let state = rs.create_working_set(crate::store::rs::RsGeometry {
            state_size: 8,
            buffer_page_tokens: PAGE,
        });
        let write = rs.prepare_group(state, true, false, None, None, None);
        let written = rs.publish_prepared(write.unwrap()).unwrap();
        rs.settle(written);
        state
    };
    let pages = u64::from(PAGES);
    let key = {
        let mut kv = stores.kv.lock();
        assert_eq!(kv.mapped_len(set.id).unwrap(), pages);
        kv.log_rows(set.id, 0, &req.lanes[0].tokens[..].into())
            .unwrap();
        kv.key_at(set.id, pages, PAGE)
            .unwrap()
            .expect("its rows are logged")
    };
    let checkpoint = TakeCheckpoint {
        kv: set.id,
        rs: state,
        snapshot: false,
        declined: false,
        pages,
        page_size: PAGE,
        key: None,
    };
    take_checkpoint(&stores, &checkpoint, true).unwrap();
    assert!(stores.rs.lock().unwrap().has_checkpoint(&key));
}
