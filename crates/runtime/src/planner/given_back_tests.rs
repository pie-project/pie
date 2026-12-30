//! What a process held is free once it ends, wherever it lay: ended as a
//! guest ends it, by the host calls that let go of its pipeline and its set.

use std::collections::HashSet;

use wasmtime::component::Resource;
use wasmtime_wasi::WasiView;

use super::super::proc::Residency;
use super::*;
use crate::inferlet::host::pie::inferlet::pipeline::HostPipeline;
use crate::inferlet::host::pie::inferlet::working_set::HostWorkingSet;
use crate::inferlet::host::working_set::{Cursor, WorkingSet, adopt};
use crate::inferlet::process::{OutputMode, ProcessCtx};
use crate::inferlet::sandbox::InstancePolicy;
use crate::pipeline::Pipeline;
use crate::store::kv::page_table::WorkingSetId;
use crate::store::kv::working_set::{KvFireLease, KvWorkingSet};
use crate::store::kv::{KvResidencyTxn, KvStore, KvStoreError};

const HELD: u32 = 2 * LIST;

/// Engine `at` of its own, a process on it that holds [`HELD`] pages in one
/// set and has one pipeline open, as its guest holds them.
struct Lone {
    at: usize,
    model: usize,
    planner: Arc<ResidencyPlanner>,
    ctx: ProcessCtx,
    set: KvWorkingSet,
    guest: Option<(Resource<WorkingSet>, Resource<Pipeline>)>,
    free: usize,
}

impl Lone {
    async fn new(at: usize) -> Lone {
        let tracker = Arc::new(VmTracker::new(64));
        let model = budgeted_model(&tracker, None);
        let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
        tracker.on_capacity(stated(12));
        let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
        crate::planner::set_test_planner(0, at, Some(Arc::clone(&planner)));
        let pid = ProcessId::new_v4();
        crate::planner::place(pid, at);
        admitted(&planner, pid);
        let policy = InstancePolicy::deny_all();
        let ctx = ProcessCtx::new(pid, OutputMode::Discard, &policy, None).await;
        let mut ctx = ctx.expect("a context");
        let free = free(model);
        let set = KvWorkingSet::new(model, 0, kv_set(model, 0, u64::from(HELD)), PAGE_TOKENS);
        let rep = adopt(&mut ctx, set.clone(), None, Cursor::default()).expect("its set");
        let on = Pipeline::new();
        ctx.register_pipeline(&on.scope, &on.fires);
        let on = ctx.ctx().table.push(on).expect("its pipeline");
        Lone {
            at,
            model,
            planner,
            guest: Some((Resource::new_own(rep), on)),
            ctx,
            set,
            free,
        }
    }

    fn state(&self) -> Residency {
        let pid = self.ctx.id();
        self.planner.with_inner(|inner| inner.procs[&pid].state)
    }

    /// Its eviction begun, and gone on with while it can.
    async fn put_out(&self) {
        let picked = self.planner.preempt_for_pin_debt(HELD);
        assert_eq!(picked, vec![self.ctx.id()]);
        beats().await;
    }

    /// Its guest ends: it lets go of its set and its pipeline.
    async fn ends(&mut self) {
        let (set, on) = self.guest.take().expect("ends once");
        let ctx = &mut self.ctx;
        let ending = async {
            HostPipeline::close(ctx, Resource::new_borrow(on.rep())).await?;
            HostWorkingSet::drop(ctx, set).await?;
            HostPipeline::drop(ctx, on).await
        };
        let mut ending = std::pin::pin!(ending);
        for _ in 0..4 * PASSES {
            let polled =
                std::future::poll_fn(|cx| std::task::Poll::Ready(ending.as_mut().poll(cx)));
            if let std::task::Poll::Ready(ended) = polled.await {
                return ended.expect("it ends");
            }
            tokio::task::yield_now().await;
        }
        panic!("a process that ends waits for its state to come back to the device");
    }

    /// Nothing of it is left on the device or below.
    fn is_gone(&self) {
        assert_eq!(suspended(self.model), 0, "off the device");
        assert_eq!(free(self.model), self.free, "on the device");
    }
}

impl Drop for Lone {
    fn drop(&mut self) {
        crate::planner::set_test_planner(0, self.at, None);
        crate::planner::release(self.ctx.id());
    }
}

async fn beats() {
    for _ in 0..PASSES {
        tokio::task::yield_now().await;
    }
}

fn suspended(model: usize) -> usize {
    let stores = get(model, 0);
    crate::store::registry::with_kv_lock(&stores.kv, "test-suspended", |kv| kv.vm_suspended_total())
}

fn free(model: usize) -> usize {
    let stores = get(model, 0);
    crate::store::registry::with_kv_lock(&stores.kv, "test-free", |kv| kv.available_pages())
}

/// Its state put out, a process ends: the schedule holding it back, or its
/// seat given to another, is no reason to keep what it held. (A realtime
/// session's room stayed on the host once its client had left: 14 GB after
/// eight of them.)
#[tokio::test(flavor = "current_thread")]
async fn a_process_that_ends_off_the_device_leaves_nothing_there() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for (at, held, seatless) in [
        (9101, false, false),
        (9102, true, false),
        (9103, true, true),
    ] {
        let mut lone = Lone::new(at).await;
        lone.put_out().await;
        assert_eq!(suspended(lone.model), HELD as usize);
        assert!(lone.state() == Residency::Evicted);
        let pid = lone.ctx.id();
        lone.planner.with_inner(|inner| {
            let proc = inner.procs.get_mut(&pid).unwrap();
            (proc.held, proc.seatless) = (held, seatless);
        });
        lone.ends().await;
        lone.is_gone();
    }
}

/// It ends while it is being put out, a fire of its set still on its way:
/// it does not wait for that move, and its pages go once the fire is done
/// with them, no sooner.
#[tokio::test(flavor = "current_thread")]
async fn a_set_let_go_as_it_is_put_out_goes_with_its_last_fire() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let mut lone = Lone::new(9104).await;
    let fire: KvFireLease = lone.set.fire_lease().expect("the set takes a fire");
    lone.put_out().await;
    assert!(lone.state() == Residency::Evicting, "it waits for the fire");
    lone.ends().await;
    assert_eq!(
        free(lone.model),
        lone.free - HELD as usize,
        "the fire reads them"
    );
    drop(fire);
    beats().await;
    lone.is_gone();
}

/// One of its two sets is let go while the other's restore is on its way:
/// the shard, told of the free first, refuses the pins. The restore is asked
/// again for what is left, and the process keeps it.
#[tokio::test(flavor = "current_thread")]
async fn a_set_let_go_under_a_restore_costs_its_process_nothing_else() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let mut lone = Lone::new(9106).await;
    let kept = KvWorkingSet::new(
        lone.model,
        0,
        kv_set(lone.model, 0, u64::from(LIST)),
        PAGE_TOKENS,
    );
    let kept = adopt(&mut lone.ctx, kept, None, Cursor::default()).expect("a second set");
    lone.put_out().await;
    let whole = (HELD + LIST) as usize;
    assert_eq!(suspended(lone.model), whole);

    let mut lane = crate::scheduler::worker::test_lane::TestLane::install(0);
    let (pid, planner) = (lone.ctx.id(), Arc::clone(&lone.planner));
    planner.with_inner(|inner| inner.procs.get_mut(&pid).unwrap().state = Residency::Restoring);
    let stores = get(lone.model, 0);
    let pages = crate::store::registry::with_kv_lock(&stores.kv, "test-grant", |kv| {
        kv.reserve_device_pages(whole).expect("room")
    });
    let (port, returns) = (Arc::clone(&planner.port), Arc::clone(&planner.returns));
    let pages = crate::planner::grant::DevicePageReservation::new(pages, port, returns);
    let slots = crate::planner::grant::RsSlotReservation::empty();
    crate::planner::exec::spawn_restore(Arc::clone(&planner), pid, pages, slots);
    beats().await;
    lone.ends().await;
    let gone = ::engine::Error::NotResident { kind: "kv", id: 0 };
    lane.pins_refused.push_back(gone);
    lane.take(&mut |_| Ok(()));
    beats().await;

    assert!(lane.pins_refused.is_empty(), "the shard was asked");
    // Asked anew, its pins land.
    for _ in 0..PASSES {
        lane.take(&mut |_| Ok(()));
        beats().await;
    }
    planner.with_inner(|inner| assert!(!inner.failed.contains_key(&pid), "it is not failed"));
    assert!(lone.state() == Residency::Resident, "back without it");
    assert_eq!(suspended(lone.model), 0);
    assert_eq!(free(lone.model), lone.free - LIST as usize, "what is left");
    HostWorkingSet::drop(&mut lone.ctx, Resource::new_own(kept))
        .await
        .expect("its second set goes");
    lone.is_gone();
}

/// Two sets share a prefix and are put out together; the guest lets one of
/// them go, whichever it is. What they shared comes back with the other,
/// under the ids it had, and a restore whose pins fail leaves it as it was.
#[test]
fn a_prefix_two_sets_share_comes_back_with_the_one_left() {
    for first_goes in [true, false] {
        let tracker = Arc::new(VmTracker::new(64));
        let model = budgeted_model(&tracker, None);
        tracker.on_capacity(stated(12));
        let first = kv_set(model, 0, u64::from(HELD));
        let stores = get(model, 0);
        crate::store::registry::with_kv_lock(&stores.kv, "test-shared", |kv| {
            let second = kv.fork(first).unwrap();
            let held = kv.available_pages();
            let (goes, stays) = match first_goes {
                true => (first, second),
                false => (second, first),
            };
            let ids = |kv: &crate::store::kv::KvStore| -> Vec<_> {
                let pages = 0..u64::from(HELD);
                pages.map(|page| kv.lookup(stays, page).unwrap()).collect()
            };
            let (before, both) = (ids(kv), HashSet::from([first, second]));
            assert_eq!(kv.vm_suspend(&both), HELD as usize);
            let out = kv.available_pages();
            assert_eq!(out, held + HELD as usize);

            let epoch = kv.retired_through();
            kv.release_working_set(goes, epoch);
            assert_eq!(kv.available_pages(), out, "nothing on the device to give");
            for pins_fail in [true, false] {
                assert_eq!(kv.vm_suspended_total(), HELD as usize, "all of it owed");
                let txn = brought(kv, &both);
                assert_eq!(txn.moved(), HELD as usize, "all of it named to the shard");
                match pins_fail {
                    true => {
                        kv.vm_abort_restore(txn);
                        assert_eq!(kv.available_pages(), out);
                    }
                    false => kv.vm_commit_restore(txn),
                }
            }
            assert_eq!(kv.vm_suspended_total(), 0);
            assert_eq!(kv.available_pages(), held, "each page has its room again");
            assert_eq!(ids(kv), before);
            kv.release_working_set(stays, epoch);
            kv.retire_idle();
            assert_eq!(kv.available_pages(), out);
        });
    }
}

/// A restore of `sets` begun, with the room it asks for.
fn brought(kv: &mut KvStore, sets: &HashSet<WorkingSetId>) -> KvResidencyTxn {
    let need = kv.swapped_page_count(sets).unwrap_or(HELD as usize);
    let mut granted = kv.reserve_device_pages(need).expect("room");
    let (txn, _) = kv.vm_prepare_restore(sets, &mut granted).expect("begun");
    kv.release_device_reservation(granted);
    txn
}

/// Whether every page `ws` maps has room on the device: a fire that names
/// one without is refused.
fn whole(kv: &KvStore, ws: WorkingSetId) -> bool {
    let mut pages = 0..kv.mapped_len(ws).unwrap();
    pages.all(|page| kv.credit_ref(kv.lookup(ws, page).unwrap()).is_some())
}

/// Two processes share a prefix, and one is put out while the other runs, so
/// what they share stays. Whenever the other is put out too (after it, or
/// as the first comes back), the first comes back whole, and so does the
/// other, with no page given twice.
#[test]
fn a_shared_prefix_comes_back_with_whichever_wants_it() {
    let model = budgeted_model(&Arc::new(VmTracker::new(64)), None);
    let stores = get(model, 0);
    crate::store::registry::with_kv_lock(&stores.kv, "test-neighbours", |kv| {
        let all = kv.available_pages();
        for as_it_comes_back in [false, true] {
            let first = kv_set_in(kv, u64::from(HELD));
            let other = kv.fork(first).unwrap();
            let own = LIST as usize;
            kv_grown(kv, first, u64::from(LIST));
            let (one, two) = (HashSet::from([first]), HashSet::from([other]));
            assert_eq!(kv.vm_suspend(&one), own, "the other reads the rest");
            if as_it_comes_back {
                let txn = brought(kv, &one);
                assert_eq!(kv.vm_suspend(&two), 0, "the first is coming back to it");
                kv.vm_commit_restore(txn);
            } else {
                assert_eq!(kv.vm_suspend(&two), HELD as usize);
                let txn = brought(kv, &one);
                assert_eq!(txn.moved(), HELD as usize + own);
                let also = kv.vm_prepare_restore(&two, &mut Vec::new());
                assert!(matches!(also, Err(KvStoreError::MoveInFlight)));
                kv.vm_commit_restore(txn);
            }
            assert!(whole(kv, first));
            let txn = brought(kv, &two);
            assert_eq!(txn.moved(), 0, "it is there already");
            kv.vm_commit_restore(txn);
            assert!(whole(kv, other));
            let epoch = kv.retired_through();
            kv.release_working_set(first, epoch);
            assert!(whole(kv, other));
            kv.release_working_set(other, epoch);
            kv.retire_idle();
            assert_eq!((kv.available_pages(), kv.vm_suspended_total()), (all, 0));
        }
    });
}

/// An eviction that finds all of a process shared leaves it running: what it
/// reads is then no neighbour's to put out.
#[test]
fn what_a_process_left_running_reads_stays() {
    let model = budgeted_model(&Arc::new(VmTracker::new(64)), None);
    let stores = get(model, 0);
    crate::store::registry::with_kv_lock(&stores.kv, "test-left-running", |kv| {
        let first = kv_set_in(kv, u64::from(HELD));
        let other = kv.fork(first).unwrap();
        let (one, two) = (HashSet::from([first]), HashSet::from([other]));
        assert_eq!(kv.vm_suspend(&one), 0);
        assert!(kv.vm_unsuspend(&one));
        assert_eq!(kv.vm_suspend(&two), 0);
        assert!(whole(kv, first));

        assert!(kv.vm_unsuspend(&two));
        assert_eq!(kv.vm_suspend(&one), 0);
        assert_eq!(kv.vm_suspend(&two), HELD as usize);
        assert!(!kv.vm_unsuspend(&one), "a neighbour's took it meanwhile");
    });
}

/// A prompt put out with its set is no hit: the same prompt asked again finds
/// nothing to map, whether the cache keeps it or not, until the set is back.
/// Ended there, however it ended, the set leaves nothing for a hit to find.
#[test]
fn a_prompt_put_out_is_no_hit() {
    let model = budgeted_model(&Arc::new(VmTracker::new(64)), None);
    let stores = get(model, 0);
    let pages = u64::from(LIST);
    let tokens: Vec<u32> = (0..LIST * PAGE_TOKENS).collect();
    crate::store::registry::with_kv_lock(&stores.kv, "test-prompt", |kv| {
        kv.set_keeps(true);
        let all = kv.available_pages();
        for (kept, ended) in [(false, false), (false, true), (true, false), (true, true)] {
            let asked = kv.create_shared_working_set();
            kv_grown(kv, asked, pages);
            let slots = kv.slot_hashes(asked, 0, &tokens, PAGE_TOKENS);
            let slots = slots.unwrap().unwrap();
            kv.seal_rows(asked, 0, &slots, PAGE_TOKENS, &[]).unwrap();
            if kept {
                kv.keep_checkpoint(asked, pages, None);
            }
            let again = kv.create_shared_working_set();
            let keys = kv.page_keys(again, 0, &slots, PAGE_TOKENS);
            let keys = keys.unwrap().unwrap();
            let run = kv.cached_run(&keys);
            assert_eq!(run.len() as u64, pages, "there, it is a hit");

            let sets = HashSet::from([asked]);
            assert_eq!(kv.vm_suspend(&sets), LIST as usize);
            if ended {
                let epoch = kv.retired_through();
                kv.release_working_set(asked, epoch);
            }
            assert!(kv.cached_run(&keys).is_empty());
            assert!(kv.cached_run_any_tier(&keys).is_empty());
            if ended {
                assert_eq!(kv.vm_suspended_total(), 0);
            } else {
                assert!(kv.hold_run(&run).is_none(), "nor one found before");
                let txn = brought(kv, &sets);
                kv.vm_commit_restore(txn);
                assert_eq!(kv.cached_run(&keys), run, "back with its set");
                kv.attach_run(again, &run, pages, |pages| pages).unwrap();
                assert!(whole(kv, again));
                assert_eq!(kv.vm_suspend(&HashSet::from([asked, again])), LIST as usize);
                let epoch = kv.retired_through();
                kv.release_working_set(asked, epoch);
            }
            let epoch = kv.retired_through();
            kv.release_working_set(again, epoch);
            kv.retire_idle();
            assert!(kv.cached_run_any_tier(&keys).is_empty());
            assert_eq!((kv.available_pages(), kv.vm_suspended_total()), (all, 0));
        }
    });
}

/// A set let go while its restore is on its way keeps its pages until that
/// ends, landed or not: they are no one else's meanwhile, and gone after.
#[tokio::test(flavor = "current_thread")]
async fn a_set_let_go_under_its_restore_goes_when_that_ends() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for (at, lands) in [(9105, false), (9107, true)] {
        let mut lone = Lone::new(at).await;
        lone.put_out().await;
        let (stores, sets) = (get(lone.model, 0), HashSet::from([lone.set.id]));
        let begin = |kv: &mut KvStore| brought(kv, &sets);
        let txn = crate::store::registry::with_kv_lock(&stores.kv, "test-restore", begin);
        lone.ends().await;
        assert_eq!(free(lone.model), lone.free - HELD as usize);
        crate::store::registry::with_kv_lock(&stores.kv, "test-end", |kv| match lands {
            true => kv.vm_commit_restore(txn),
            false => kv.vm_abort_restore(txn),
        });
        lone.is_gone();
    }
}

/// A restore whose task dies before it ends is taken back: the next that
/// wants a page of it is not left waiting for its end.
#[test]
fn a_restore_no_one_ends_is_taken_back() {
    let model = budgeted_model(&Arc::new(VmTracker::new(64)), None);
    let stores = get(model, 0);
    let locked = |f: &mut dyn FnMut(&mut KvStore)| {
        crate::store::registry::with_kv_lock(&stores.kv, "test-unended", |kv| f(kv));
    };
    let (mut begun, mut two, mut out) = (None, HashSet::new(), 0);
    locked(&mut |kv| {
        let first = kv_set_in(kv, u64::from(HELD));
        two.insert(kv.fork(first).unwrap());
        let one = HashSet::from([first]);
        kv.vm_suspend(&one);
        assert_eq!(kv.vm_suspend(&two), HELD as usize);
        out = kv.available_pages();
        begun = Some(brought(kv, &one));
    });
    drop(crate::planner::exec::VmRestoreGuard {
        model,
        engine: 0,
        kv: begun,
        rs: None,
    });
    locked(&mut |kv| {
        assert_eq!(kv.available_pages(), out, "its room went back");
        let txn = brought(kv, &two);
        assert_eq!(txn.moved(), HELD as usize);
        kv.vm_commit_restore(txn);
        assert!(two.iter().all(|&ws| whole(kv, ws)));
    });
}
