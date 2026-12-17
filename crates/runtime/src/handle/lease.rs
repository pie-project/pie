//! Handles on their way into a process, in it, and back.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use client::{HandleKind, HandleName, Handles};

use super::HandleError;
use super::held::{Held, Parts};
use super::table::{Landing, Slot};
use crate::inferlet::host::frames::{Frames, Pcm};
use crate::inferlet::host::grammar::{self, Matcher};
use crate::inferlet::host::working_set::{self, WorkingSet};
use crate::inferlet::process::ProcessResidency;
use crate::inferlet::{ProcessCtx, ProcessId};
use crate::planner::Demand;
use crate::server::ClientId;
use crate::store::kv::working_set::KvWorkingSet;
use crate::store::registry as store_registry;
use crate::store::rs::working_set::RsWorkingSet;

/// One handle a launch moves in.
#[derive(Debug)]
pub(super) struct Bound {
    /// The name its guest takes it by.
    pub(super) slot: String,
    /// The name its session knows it by.
    pub(super) name: HandleName,
    pub(super) handle: Slot,
}

/// A launch's handles on their way into its process. Dropped unbound, which
/// is a process that never ran, each goes back as it came.
#[derive(Debug)]
pub(crate) struct Lease {
    pub(super) session: ClientId,
    pub(super) bound: Vec<Bound>,
    /// Each name's holder id, which what lands on it rests under.
    pub(super) ids: HashMap<HandleName, ProcessId>,
    pub(super) returns: Handles,
}

impl Lease {
    /// The engine its handles are on, if one is made yet.
    pub(crate) fn engine(&self) -> Option<usize> {
        self.parked().next().map(|held| held.parts().kv.engine)
    }

    fn parked(&self) -> impl Iterator<Item = &Held> {
        self.bound.iter().filter_map(|bound| match &bound.handle {
            Slot::Parked(held) => Some(held.as_ref()),
            _ => None,
        })
    }

    fn back(&self) -> HashSet<HandleName> {
        self.bound.iter().map(|bound| bound.name).collect()
    }

    /// Does what can fail on what a client wrote before anything moves: a
    /// grammar that does not compile, or bytes that decode to nothing, is
    /// lost for that reason, and the rest go back as they came.
    pub(crate) fn prepare(&mut self) -> Result<(), String> {
        for Bound { slot, handle, .. } in &mut self.bound {
            let made = match handle {
                Slot::Unborn(HandleKind::Matcher(source)) => grammar::compile_matcher(source)
                    .map(|matcher| Slot::Matcher(Box::new(Mutex::new(matcher))))
                    .map_err(|error| error.to_string()),
                Slot::Unborn(HandleKind::Frames(bytes)) => {
                    Frames::decode(bytes).map(|frames| Slot::Frames(Box::new(frames)))
                }
                _ => continue,
            };
            match made {
                Ok(made) => *handle = made,
                Err(why) => {
                    *handle = Slot::Dead(format!("binding `{slot}`: {why}"));
                    return Err(why);
                }
            }
        }
        Ok(())
    }

    /// Whether what it moves in can ever share the device.
    fn fits(&self) -> Result<(), HandleError> {
        let sets: HashSet<_> = self.parked().map(|held| held.parts().kv.id).collect();
        let Some(first) = self.parked().next() else {
            return Ok(());
        };
        let kv = &first.parts().kv;
        let stores = store_registry::get(kv.model, kv.engine);
        let capacity = stores
            .shared
            .as_ref()
            .and_then(|_| crate::planner::planner_for(kv.model, kv.engine))
            .map(|planner| planner.device_pages_most());
        store_registry::with_kv_lock(&stores.kv, "handle-fits", |store| {
            // One count over all of them: forks share pages.
            let need = store.held_page_count(&sets).unwrap_or(0);
            let capacity = capacity.unwrap_or_else(|| store.page_pool().raw_capacity()) as usize;
            if need > capacity {
                return Err(HandleError::quota(format!(
                    "these handles map {need} pages and the device holds {capacity}"
                )));
            }
            Ok(())
        })
    }

    /// Readies each handle to leave its holder.
    pub(crate) async fn claim(&self) -> Result<(), String> {
        self.fits()?;
        for held in self.parked() {
            held.claim().await?;
        }
        Ok(())
    }

    /// Puts each handle in `ctx`, under the name its guest takes it by. One
    /// that fails stops here: it is lost for that reason, and the rest go
    /// back as they came.
    pub(crate) fn bind(mut self, ctx: &mut ProcessCtx) -> (Bag, anyhow::Result<()>) {
        let mut bag = Bag {
            session: self.session,
            taken: HashMap::new(),
            lent: Vec::new(),
            lost: Vec::new(),
            given: Vec::new(),
            returns: std::mem::take(&mut self.returns),
            ids: std::mem::take(&mut self.ids),
        };
        while let Some(Bound { slot, name, handle }) = self.bound.pop() {
            match bind_one(ctx, handle) {
                Ok(moved) => {
                    bag.taken.insert(slot, (moved, name));
                    bag.lent.push(name);
                }
                Err(error) => {
                    bag.lost.push((name, format!("binding `{slot}`: {error}")));
                    // What is left goes back as it came, and lands no other way.
                    let back = self.back();
                    bag.returns.retain(|_, name| !back.contains(name));
                    return (bag, Err(error));
                }
            }
        }
        (bag, Ok(()))
    }
}

/// Brings what `ctx` was bound to the device, as one ask of the planner: a
/// process that holds some of it while waiting for the rest would wedge, and a
/// failure here is the process's own, ending it like any restore's.
pub(crate) async fn enter(process: ProcessId) -> Result<(), String> {
    let Some(planner) = crate::planner::planner_of(process) else {
        return Ok(());
    };
    let (model, engine) = planner.locus();
    use crate::inferlet::process::residency;
    let sets = residency::kv_working_set_ids(process, model, engine);
    let states = residency::rs_working_set_ids(process, model, engine);
    let stores = store_registry::get(model, engine);
    // A move ending (kv or state) is the event it waits on: no clock, no
    // deadline.
    let (kv_ended, rs_ended) = (
        store_registry::with_kv_lock(&stores.kv, "handle-enter", |store| store.moves_ended()),
        stores.rs.lock().unwrap().moves_ended(),
    );
    let demand = loop {
        let kv_moved = kv_ended.notified();
        let rs_moved = rs_ended.notified();
        let mut kv_moved = std::pin::pin!(kv_moved);
        let mut rs_moved = std::pin::pin!(rs_moved);
        kv_moved.as_mut().enable();
        rs_moved.as_mut().enable();
        // Reading what is owed and waking the sets is one step: running
        // readers, they cannot lose another page to a peer's eviction.
        let kv_pages = store_registry::with_kv_lock(&stores.kv, "handle-enter", |store| {
            if store.in_move(&sets)? {
                return Ok(None);
            }
            for &set in &sets {
                store.set_parked(set, false);
            }
            Ok(Some(store.swapped_page_count(&sets)? as u32))
        })
        .map_err(|error: crate::store::kv::KvStoreError| format!("its handles: {error}"))?;
        let rs = {
            let store = stores.rs.lock().unwrap();
            (!states.iter().any(|&id| store.in_move(id))).then(|| store.swapped_units(&states))
        };
        if let (Some(kv_pages), Some(rs)) = (kv_pages, rs) {
            break Demand { kv_pages, rs };
        }
        tokio::select! {
            () = &mut kv_moved => {}
            () = &mut rs_moved => {}
        }
    };
    if demand.is_zero() {
        // An eviction that found no page left its fence up.
        for handle in residency::kv_suspend_handles(process, model, engine) {
            handle.unfence();
        }
        return Ok(());
    }
    planner.owe(process, demand);
    planner
        .wait_resident(process)
        .await
        .map_err(|error| format!("restoring its handles: {error}"))
}

fn bind_one(ctx: &mut ProcessCtx, handle: Slot) -> anyhow::Result<Moved> {
    use wasmtime_wasi::WasiView;
    let (kind, rep) = match handle {
        Slot::Parked(held) => {
            let Parts { kv, rs, cursor } = held.into_parts();
            (Kind::WorkingSet, working_set::adopt(ctx, kv, rs, cursor)?)
        }
        Slot::Matcher(matcher) => {
            let matcher = matcher.into_inner().unwrap();
            (Kind::Matcher, ctx.ctx().table.push(matcher)?.rep())
        }
        Slot::Frames(frames) => (Kind::Frames, ctx.ctx().table.push(*frames)?.rep()),
        Slot::Pcm(pcm) => (Kind::Pcm, ctx.ctx().table.push(*pcm)?.rep()),
        Slot::Unborn(HandleKind::WorkingSet) => (Kind::WorkingSet, working_set::materialize(ctx)?),
        // `lend` and `prepare` stand between a client and each of these.
        Slot::Unborn(_) | Slot::Lent | Slot::Dead(_) => {
            anyhow::bail!("a handle that cannot bind reached a process")
        }
    };
    Ok(Moved { kind, rep })
}

impl Drop for Lease {
    fn drop(&mut self) {
        if self.bound.is_empty() && self.returns.is_empty() {
            return;
        }
        self.parked().for_each(Held::unclaim);
        let back = self.back();
        let mut settled: Vec<(HandleName, Landing)> = self
            .returns
            .values()
            .filter(|name| !back.contains(name))
            .map(|&name| (name, Landing::Gone))
            .collect();
        settled.extend(
            self.bound
                .drain(..)
                .map(|bound| (bound.name, Landing::At(bound.handle))),
        );
        crate::server::handles_settled(self.session, settled);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    WorkingSet,
    Matcher,
    Frames,
    Pcm,
}

/// A handle in a process's table, by its table rep.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Moved {
    pub(crate) kind: Kind,
    pub(crate) rep: u32,
}

/// A running process's handles.
#[derive(Debug)]
pub(crate) struct Bag {
    session: ClientId,
    /// Not taken by the guest yet, by name.
    taken: HashMap<String, (Moved, HandleName)>,
    lent: Vec<HandleName>,
    /// What binding lost, and why.
    lost: Vec<(HandleName, String)>,
    given: Vec<(String, Moved)>,
    returns: Handles,
    ids: HashMap<HandleName, ProcessId>,
}

impl Bag {
    /// Teardown could not finish: nothing the process held comes back.
    pub(crate) fn abandon(self) {
        let why = || Landing::At(Slot::Dead("its process could not be torn down".to_string()));
        let settled = self
            .lent
            .iter()
            .chain(self.returns.values())
            .map(|&name| (name, why()))
            .collect();
        crate::server::handles_settled(self.session, settled);
    }

    /// The table rep of what the launch moved in under `name`, once.
    pub(crate) fn take(&mut self, name: &str, kind: Kind) -> Option<u32> {
        let (moved, _) = self.taken.get(name)?;
        if moved.kind != kind {
            return None;
        }
        let rep = moved.rep;
        self.taken.remove(name);
        Some(rep)
    }

    /// Whether `name` is one the launch said to expect.
    pub(crate) fn expects(&self, name: &str) -> bool {
        self.returns.contains_key(name) && !self.given.iter().any(|(given, _)| given == name)
    }

    pub(crate) fn give(&mut self, name: String, moved: Moved) {
        self.given.push((name, moved));
    }

    /// Takes what the guest gave out of `resources`, and tells the session
    /// where everything landed. Runs once every fire has settled.
    pub(crate) fn settle(
        self,
        resources: &mut wasmtime::component::ResourceTable,
        residency: &Mutex<ProcessResidency>,
    ) {
        let mut settled: HashMap<HandleName, Landing> = self
            .lent
            .iter()
            .map(|&name| (name, Landing::Gone))
            .collect();
        for (slot, &name) in &self.returns {
            settled.insert(
                name,
                Landing::At(Slot::Dead(format!(
                    "the process did not give `{slot}` back"
                ))),
            );
        }
        for (name, why) in self.lost {
            settled.insert(name, Landing::At(Slot::Dead(why)));
        }
        for (slot, moved) in self.given {
            let Some(&name) = self.returns.get(&slot) else {
                continue;
            };
            let landed = match take_out(resources, residency, moved, self.ids[&name]) {
                Ok(landed) => landed,
                Err(error) => Slot::Dead(format!("taking `{slot}` from its process: {error}")),
            };
            settled.insert(name, Landing::At(landed));
        }
        // What the guest never took is as it came, whatever became of the guest.
        for (slot, (moved, name)) in self.taken {
            let landed = match take_out(resources, residency, moved, self.ids[&name]) {
                Ok(landed) => landed,
                Err(error) => Slot::Dead(format!("taking `{slot}` from its process: {error}")),
            };
            settled.insert(name, Landing::At(landed));
        }
        crate::server::handles_settled(self.session, settled.into_iter().collect());
    }
}

fn take_out(
    resources: &mut wasmtime::component::ResourceTable,
    residency: &Mutex<ProcessResidency>,
    moved: Moved,
    holder: ProcessId,
) -> anyhow::Result<Slot> {
    use wasmtime::component::Resource;
    let rep = moved.rep;
    match moved.kind {
        Kind::Matcher => {
            let matcher = resources.delete(Resource::<Matcher>::new_own(rep))?;
            return Ok(Slot::Matcher(Box::new(Mutex::new(matcher))));
        }
        Kind::Frames => {
            let frames = resources.delete(Resource::<Frames>::new_own(rep))?;
            return Ok(Slot::Frames(Box::new(frames)));
        }
        Kind::Pcm => {
            let pcm = resources.delete(Resource::<Pcm>::new_own(rep))?;
            return Ok(Slot::Pcm(Box::new(pcm)));
        }
        Kind::WorkingSet => {}
    }
    let ws = resources.delete(Resource::<WorkingSet>::new_own(rep))?;
    let cursor = ws.cursor();
    let kv = resources.delete(Resource::<KvWorkingSet>::new_own(ws.kv))?;
    let rs = match ws.rs {
        Some(rep) => Some(resources.delete(Resource::<RsWorkingSet>::new_own(rep))?),
        None => None,
    };
    {
        let mut held = residency.lock().unwrap();
        held.kv_working_sets.remove(&(kv.model, kv.engine, kv.id));
        if let Some(rs) = &rs {
            held.rs_working_sets.remove(&(rs.model, rs.engine, rs.id));
        }
    }
    // What a failed pipeline's fires folded is frozen, and they did not run.
    if let Some(why) = kv.pipeline_failure() {
        kv.release();
        if let Some(rs) = rs {
            rs.release();
        }
        return Ok(Slot::Dead(format!("its pipeline failed: {why}")));
    }
    Ok(Slot::Parked(Box::new(Held::park(holder, kv, rs, cursor))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle::snapshot;
    use crate::pipeline::fire::fold_tests::ending;

    #[tokio::test(flavor = "current_thread")]
    async fn a_saved_chat_can_be_claimed_at_zero_room_and_restored_when_room_returns() {
        use std::sync::Arc;

        use crate::planner::{RegistryPool, ResidencyPlanner};
        use crate::scheduler::worker::test_lane::TestLane;
        use crate::store::vm::VmTracker;

        let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
        let model = store_registry::register_model(16, &[8], &[0]);
        let stores = store_registry::get(model, 0);
        let tracker = Arc::new(VmTracker::new(64));
        let set = store_registry::with_kv_lock(&stores.kv, "test-saved-chat", |kv| {
            kv.attach_vm_tracker(Arc::clone(&tracker));
            let set = kv.create_working_set();
            kv.reserve(set, 1).unwrap();
            let mut pages = kv.reserve_device_pages(1).unwrap();
            kv.ensure_backed_reserved(set, 1, &mut pages).unwrap();
            assert_eq!(kv.vm_suspend(&HashSet::from([set])), 1);
            set
        });
        let planner = Arc::new(ResidencyPlanner::new(Arc::new(RegistryPool::new(
            model, 0, true,
        ))));
        crate::planner::set_test_planner(model, 0, Some(Arc::clone(&planner)));
        let held = Held::park(
            ProcessId::new_v4(),
            KvWorkingSet::new(model, 0, set, 16),
            None,
            Default::default(),
        );
        let mut lease = Lease {
            session: 0,
            bound: vec![Bound {
                slot: "chat".to_owned(),
                name: 1,
                handle: Slot::Parked(Box::new(held)),
            }],
            ids: HashMap::new(),
            returns: Handles::default(),
        };
        tracker.on_capacity(::engine::CapacityUpdate::default());
        lease.claim().await.unwrap();
        let Slot::Parked(held) = lease.bound.pop().unwrap().handle else {
            panic!("the chat was lost while claiming it");
        };
        let Parts { kv, .. } = held.into_parts();
        let pid = ProcessId::new_v4();
        let residency = Arc::new(Mutex::new(ProcessResidency::default()));
        crate::inferlet::process::residency::register_residency(pid, Arc::downgrade(&residency));
        planner.register(pid);
        planner.register_kv_working_set(pid, &residency, &kv);
        let mut lane = TestLane::install(0);
        tracker.on_capacity(::engine::CapacityUpdate {
            target_capacity_pages: 8,
            ..Default::default()
        });
        planner.owe(
            pid,
            Demand {
                kv_pages: 1,
                rs: Default::default(),
            },
        );
        for _ in 0..8 {
            lane.take(&mut |_| Ok(()));
            tokio::task::yield_now().await;
        }
        assert!(planner.is_resident(pid));
        assert_eq!(stores.kv.lock().vm_suspended_total(), 0);
        crate::planner::set_test_planner(model, 0, None);
        crate::inferlet::process::residency::unregister_residency(pid);
    }

    /// What the session heard of `name`: a set parked.
    fn parked(settled: Vec<(HandleName, Landing)>, name: HandleName) -> Box<Held> {
        let landed = settled.into_iter().find(|(landed, _)| *landed == name);
        let (_, landing) = landed.expect("the session hears of what the process gave");
        match landing {
            Landing::At(Slot::Parked(held)) => held,
            Landing::At(Slot::Dead(why)) => panic!("the set is lost: {why}"),
            _ => panic!("the set did not come back"),
        }
    }

    /// The ordinary end of a guest that folds by a count the device
    /// computes: the SDK's `run_ahead` closes the pipeline once its budget
    /// is submitted, the guest gives its set and ends, and the last fire is
    /// still in flight. A close does not wait, so the cursor is not at rest
    /// when the process ends; its teardown runs every fire to its end before
    /// it takes what the guest gave. The session hears of the set only then,
    /// at the length the fold left, and a fork and a save of it are taken
    /// there: neither is refused as a set whose frozen length is not known.
    #[tokio::test(flavor = "current_thread")]
    async fn a_set_given_with_its_last_fold_in_flight_lands_at_the_length_the_fold_leaves()
    -> anyhow::Result<()> {
        let kept = std::env::temp_dir().join(format!("pie-snapshots-{}", uuid::Uuid::new_v4()));
        snapshot::configure(kept.clone(), u64::MAX)?;
        for dropped in [false, true] {
            let mut ending = ending(dropped).await?;
            let session = uuid::Uuid::new_v4().as_u128() as ClientId;
            let name: HandleName = 7;
            let mut hears = crate::server::hear_handles_settled(session);
            let bag = Bag {
                session,
                taken: HashMap::new(),
                lent: vec![name],
                lost: Vec::new(),
                given: vec![(
                    "ws".to_string(),
                    Moved {
                        kind: Kind::WorkingSet,
                        rep: ending.ws,
                    },
                )],
                returns: Handles::from([("ws".to_string(), name)]),
                ids: HashMap::from([(name, ProcessId::new_v4())]),
            };
            crate::inferlet::process::teardown::defer_resource_teardown(
                ProcessId::new_v4(),
                ending.table(),
                ending.residency.clone(),
                None,
                None,
                None,
                Some(bag),
                None,
            );
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            if let Ok(early) = hears.try_recv() {
                let held = parked(early, name);
                let fork = held.fork(ProcessId::new_v4()).await.err();
                let save = snapshot::save(&held, "tenant", "early").await;
                panic!(
                    "the set landed with its last fire in flight ({dropped}): {:?}; its fork: \
                     {fork:?}; its save: {:?}",
                    held.parts().cursor,
                    save.err().map(|refused| refused.message),
                );
            }
            let unsettled = ending.stores.kv.lock().unsettled(ending.kv_id());
            assert_eq!(unsettled.unwrap(), 1, "{dropped}: the fold is on its way");

            ending.settle(3);
            let landed = tokio::time::timeout(std::time::Duration::from_secs(5), hears.recv());
            let landed = landed.await.expect("the process's end gets to its handles");
            let held = parked(landed.expect("the session hears"), name);
            let kv = &held.parts().kv;
            let length = {
                let store = ending.stores.kv.lock();
                (
                    store.folded(kv.id).unwrap(),
                    store.folded_exact(kv.id).unwrap(),
                    store.unsettled(kv.id).unwrap(),
                )
            };
            assert_eq!(length, (7, true, 0), "{dropped}");
            let child = held.fork(ProcessId::new_v4()).await;
            let child = child.expect("a set at rest forks");
            let pages = ending.stores.kv.lock().folded(child.parts().kv.id);
            assert_eq!(pages.unwrap(), 7, "{dropped}");
            let label = format!("ordinary-{dropped}");
            let saved = snapshot::save(&held, "tenant", &label).await;
            let saved = saved.unwrap_or_else(|refused| panic!("{dropped}: {}", refused.message));
            assert_eq!(saved["tokens"], 7, "{dropped}: {saved}");
            snapshot::delete("tenant", &label)
                .await
                .unwrap_or_else(|refused| panic!("{dropped}: {}", refused.message));
        }
        let _ = std::fs::remove_dir_all(kept);
        Ok(())
    }
}
