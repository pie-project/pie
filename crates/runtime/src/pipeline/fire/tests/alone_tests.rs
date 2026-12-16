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
        .map(|(set, span)| (*set, Written::Span(span.clone())))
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

#[tokio::test(flavor = "current_thread")]
async fn a_waiting_reserve_settles_only_safe_pieces() -> Result<(), String> {
    use super::lifecycle_tests::{Flag, pending_fire_fixture, resolve_test_completion};
    use crate::inferlet::process::residency::{
        ProcessResidency, ResidentPipeline, register_residency,
    };
    use crate::store::rs::RsGeometry;
    use futures::FutureExt;
    use std::future::Future;
    use std::sync::atomic::Ordering;
    use std::task::{Context, Waker};

    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for (engine, failed, deferred, race) in [
        (94, false, false, None),
        (95, true, false, None),
        (96, false, true, None),
        (97, false, false, Some((false, false))),
        (98, false, false, Some((true, false))),
        (99, false, false, Some((false, true))),
        (100, false, true, Some((false, false))),
    ] {
        let (shared, guest_blocked) = race.unwrap_or_default();
        let model = shared.then(|| {
            use crate::planner::budget_tests::{budgeted_model, stated};
            let tracker = Arc::new(crate::store::vm::VmTracker::new(64));
            let model = budgeted_model(&tracker, Some(27));
            tracker.on_capacity(stated(29));
            model
        });
        let (fires, completion, kv, stores, failure) = pending_fire_fixture(Vec::new(), model);
        let model = kv.model;
        let swap_pages = if shared { 4096 } else { 0 };
        let planner = Arc::new(crate::planner::ResidencyPlanner::new(Arc::new(
            crate::planner::RegistryPool::new(model, 0, shared).with_vm_swap_pages(swap_pages),
        )));
        // With no drain task, finalization's wake runs the planner immediately.
        crate::planner::set_test_planner(0, engine, Some(planner.clone()));
        let mut ctx = TestContext {
            id: uuid::Uuid::new_v4(),
            resources: wasmtime::component::ResourceTable::new(),
        };
        let pid = ctx.id;
        crate::planner::place(pid, engine);
        planner.register(pid);
        planner.note_admitted(pid);
        let mut in_flight = Some(planner.fire_in_flight(pid));
        if race.is_some() {
            let epoch = FireEpoch {
                _txn: KvTxnGuard::new(model, 0, Some(kv::begin_fire(&mut stores.kv.lock()))),
                _in_flight: in_flight.take(),
            };
            epoch.retire_on(&completion);
            planner.arm_drain_task();
        }
        let scope = crate::store::PipelineScope::failing_as(failure.clone(), || true);
        let residency = Arc::new(Mutex::new(ProcessResidency::default()));
        residency.lock().unwrap().pipelines.push(ResidentPipeline {
            scope: scope.clone(),
            fires: Arc::downgrade(&fires),
        });
        register_residency(pid, Arc::downgrade(&residency));
        let (snapshot, next) = {
            let mut rs = stores.rs.lock().unwrap();
            let geometry = RsGeometry {
                state_size: 1024,
                buffer_page_tokens: if shared { 16 } else { PAGE },
            };
            let snapshot = rs.create_working_set(geometry);
            let prepared = rs::prepare(&mut rs, snapshot, 1).unwrap();
            rs::settle(&mut rs, prepared.txn);
            (snapshot, rs.create_working_set(geometry))
        };
        if let Some(PendingOp::Fire(fire)) = fires.lock().unwrap().front_mut() {
            if deferred {
                stores.rs.lock().unwrap().fold(next, 4);
                stores.kv.lock().fold(kv.id, 4, false).unwrap();
                let report = ReportTag::new();
                let tag = report.0;
                record_kv_writes(vec![::engine::KvWrites {
                    tag,
                    fold: Some(8),
                    ..Default::default()
                }]);
                fire.kv[0].reports.push(report);
                fire.kv[0].fold = Some(FoldAt {
                    by: FoldBy::Settled {
                        count: None,
                        tags: vec![tag],
                        reach: 12,
                        written: false,
                        rs: Some(RsDeviceFold::planned(next)),
                        unplaced: None,
                    },
                    decoded: false,
                });
                mark_device_folds(&stores, &completion, &mut fire.kv);
            } else {
                fire.checkpoints.push(TakeCheckpoint {
                    kv: kv.id,
                    rs: snapshot,
                    snapshot: true,
                    declined: false,
                    pages: 1,
                    key: [7; 32],
                });
            }
        } else {
            panic!("the fixture has a pending fire");
        }
        let ids = [next];
        let groups = vec![(kv.id, vec![0])];
        let piece = async |ctx: &mut TestContext, start, rows| {
            reserve(
                ctx,
                (model, 0),
                &stores,
                scope.scheduler_id(),
                &failure,
                &[],
                &[],
                &ids,
                || {
                    if deferred {
                        let mut lane = ::engine::Lane::default();
                        lane.kv.held = start;
                        lane.tokens.resize(rows, 0);
                        let mut req = crate::engine::FireRequest::default();
                        req.lanes.push(lane.into());
                        let fold = geometry::Fold::Host(vec![u32::MAX]);
                        host_rs_plan(&stores, &ids, &groups, &req, &fold, &[], None, None)
                    } else {
                        Ok(rs::RsPlan::Groups(vec![rs::GroupPlan {
                            lanes: vec![0],
                            writes: None,
                            fold: rs::GroupFold::Host(1),
                            snapshots: vec![],
                            beams: false,
                        }]))
                    }
                },
            )
            .await
        };
        let mut asked = Box::pin(piece(&mut ctx, 4, 12));
        assert!(
            asked.as_mut().now_or_never().is_none(),
            "the hidden checkpoint holds the record"
        );
        assert_eq!(planner.diagnostics().rs_free.slots, 0);
        if guest_blocked {
            use crate::{planner::budget_tests::is_firing, rt::test_clock};
            test_clock::start();
            for _ in 0..3 {
                test_clock::advance(SEAT_WAIT);
                drop(asked);
                let after_cancel = is_firing(&planner, pid);
                asked = Box::pin(piece(&mut ctx, 4, 12));
                assert!(asked.as_mut().now_or_never().is_none());
                let lapsed = !after_cancel && !is_firing(&planner, pid);
                lapsed.then_some(()).ok_or("lapsed fire revived")?;
            }
        } else {
            resolve_test_completion(&completion, failed);
        }
        let result = if race.is_some() {
            tokio::time::sleep(crate::policy::pressure::AGAIN * 3).await;
            let timeout = std::time::Duration::from_secs(2);
            tokio::time::timeout(timeout, asked.as_mut()).await.ok()
        } else {
            asked.as_mut().now_or_never()
        };
        if guest_blocked || (deferred && race.is_some()) {
            let error = result.expect("the wait ends").err().expect("starved");
            assert!(error.contains("[starved]"), "{error}");
            assert!(!fires.lock().unwrap().is_empty());
            drop(asked);
            if guest_blocked {
                resolve_test_completion(&completion, failed);
                crate::rt::test_clock::stop();
            }
            finalize_all(&mut ctx, &fires, false).await.unwrap();
            crate::planner::release(pid);
            crate::planner::set_test_planner(0, engine, None);
            continue;
        }
        let result = if deferred {
            assert!(result.is_none(), "the landed fold leaves the grant pending");
            assert!(fires.try_finalize_guard().is_some());
            let woke = Arc::new(Flag(Default::default()));
            let waker = Waker::from(woke.clone());
            assert!(
                asked
                    .as_mut()
                    .poll(&mut Context::from_waker(&waker))
                    .is_pending()
            );
            assert!(
                !woke.0.load(Ordering::Acquire),
                "the wait does not wake itself"
            );
            stores.rs.lock().unwrap().release_working_set(snapshot);
            planner.pages_freed();
            let first = asked.now_or_never().expect("the grant arrives").unwrap();
            drop(first.unfired.submitted());
            piece(&mut ctx, 16, 4).now_or_never()
        } else {
            drop(asked);
            result
        };
        let diagnostics = planner.diagnostics();
        let finalized = fires.lock().unwrap().is_empty();
        let result = result.expect("the reserve is answered");
        let result = if failed {
            assert!(
                result
                    .err()
                    .expect("the piece failed")
                    .contains("test callback failure")
            );
            Ok(())
        } else {
            result.map(|reserved| drop(reserved.unfired.submitted()))
        };
        if deferred {
            finalize_all(&mut ctx, &fires, false).await.unwrap();
        }
        drop(in_flight);
        crate::planner::release(pid);
        crate::planner::set_test_planner(0, engine, None);
        result?;
        assert_eq!(finalized, !deferred);
        assert_eq!((diagnostics.parks_total, diagnostics.serves_total), (1, 1));
        assert!(diagnostics.queue.is_empty());
        // When the fire failed, the grant stored during finalization went back.
        assert_eq!(diagnostics.rs_free.slots, u32::from(failed));
    }
    Ok(())
}
