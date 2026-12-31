use crate::rt::Instant;
use std::collections::HashSet;
use std::sync::Arc;

use super::{ProcessId, ResidencyPlanner};

use crate::inferlet::process::{admission_gates, take_seat};
use crate::store::kv::page_table::WorkingSetId;
use crate::store::kv::working_set::KvSuspendHandle;
use crate::store::kv::{KvResidencyTxn, KvStoreError};

fn spawn_watched(
    planner: Arc<ResidencyPlanner>,
    pid: ProcessId,
    label: &'static str,
    task: impl std::future::Future<Output = ()> + Send + 'static,
    on_fail: impl FnOnce(&Arc<ResidencyPlanner>, ProcessId) + Send + 'static,
) -> bool {
    if !crate::rt::has_runtime() {
        return false;
    };
    let handle = crate::rt::spawn(task);
    crate::rt::spawn(async move {
        if let Err(join_error) = handle.await {
            tracing::error!(%pid, label, "planner task died: {join_error}");
            on_fail(&planner, pid);
        }
    });
    true
}

pub(super) fn spawn_evict(planner: Arc<ResidencyPlanner>, pid: ProcessId) {
    let task = evict(planner.clone(), pid);
    let spawned = spawn_watched(planner.clone(), pid, "evict", task, |planner, pid| {
        planner.eviction_failed(pid)
    });
    if !spawned {
        planner.eviction_failed(pid);
    }
}

pub(super) fn spawn_reseat(planner: Arc<ResidencyPlanner>, pid: ProcessId) {
    let task = {
        let planner = planner.clone();
        async move {
            if let Some(seat) = take_seat(pid, Some(&planner), None, admission_gates()).await {
                planner.reseated(pid, seat);
            }
        }
    };
    let spawned = spawn_watched(planner.clone(), pid, "reseat", task, |planner, pid| {
        planner.reseat_failed(pid)
    });
    if !spawned {
        planner.reseat_failed(pid);
    }
}

pub(super) fn spawn_restore(
    planner: Arc<ResidencyPlanner>,
    pid: ProcessId,
    pages: super::grant::DevicePageReservation,
    slots: super::grant::RsSlotReservation,
) {
    let task = restore(planner.clone(), pid, pages, slots);
    let spawned = spawn_watched(planner.clone(), pid, "restore", task, |planner, pid| {
        planner.restore_failed(pid, "restore executor died")
    });
    if !spawned {
        planner.restore_faulted(pid, "no tokio runtime for the restore executor");
    }
}

struct FenceGuard {
    handles: Vec<KvSuspendHandle>,
    /// Whose sets: an eviction rolled back unfences every set its process
    /// holds then, one born fenced meanwhile included.
    pid: ProcessId,
    locus: (usize, usize),
    armed: bool,
}

impl FenceGuard {
    fn raise(handles: Vec<KvSuspendHandle>, pid: ProcessId, locus: (usize, usize)) -> Self {
        for handle in &handles {
            handle.fence();
        }
        Self {
            handles,
            pid,
            locus,
            armed: true,
        }
    }

    fn keep_raised(&mut self) {
        self.armed = false;
    }
}

impl Drop for FenceGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let (model, engine) = self.locus;
        for handle in
            crate::inferlet::process::residency::kv_suspend_handles(self.pid, model, engine)
        {
            handle.unfence();
        }
    }
}

async fn drain_detachable(pid: ProcessId) {
    let pipelines = crate::inferlet::process::residency::pipelines_of(pid);
    for fires in pipelines {
        let Some(_finalize_guard) = fires.try_finalize_guard() else {
            continue;
        };
        loop {
            let op = {
                let mut queue = fires.lock().unwrap();
                match queue.front() {
                    Some(op) if op.is_preemption_detachable() && op.is_settled() => {
                        queue.pop_front()
                    }
                    _ => None,
                }
            };
            let Some(op) = op else {
                break;
            };
            if let Err(error) = crate::pipeline::fire::finalize_op_detached(op).await {
                tracing::warn!(pid = %pid, %error, "planner: detachable finalize failed");
                break;
            }
        }
    }
}

pub(super) async fn evict(planner: Arc<ResidencyPlanner>, pid: ProcessId) {
    let (model, engine) = planner.locus();
    let handles = crate::inferlet::process::residency::kv_suspend_handles(pid, model, engine);
    let working_sets: HashSet<WorkingSetId> =
        crate::inferlet::process::residency::kv_working_set_ids(pid, model, engine);
    let rs_working_sets =
        crate::inferlet::process::residency::rs_working_set_ids(pid, model, engine);
    if working_sets.is_empty() && rs_working_sets.is_empty() {
        // Nothing to move now is nothing to move on the next pass either:
        // it is no victim again until the room changes (a restore clears
        // the blocks), or the plan picked it again at once, forever.
        tracing::debug!(pid = %pid, "planner: eviction found no working set");
        planner.eviction_found_nothing(pid);
        return;
    }
    let began = Instant::now();
    let mut fence = FenceGuard::raise(handles, pid, (model, engine));
    crate::scheduler::worker::notify_process_suspend(pid);
    // Each wait of the prelude said as it begins: an eviction that never
    // reports done names the wait it sits in.
    tracing::debug!(%pid, "planner: an eviction drains its detachable fires");
    drain_detachable(pid).await;
    let drained = began.elapsed();
    // What it waits on, said as it begins: the fires holding its sets'
    // leases (submitted, or admitted and held in an unsealed frame).
    tracing::debug!(
        %pid,
        sets = fence.handles.len(),
        leases = fence.handles.iter().map(KvSuspendHandle::active_leases).sum::<usize>(),
        "planner: an eviction waits for its sets' fires"
    );
    for handle in fence.handles.iter() {
        // A fire of its held short of device room lands only once room
        // comes, which this eviction is to give: waited on, neither would
        // ever end. The eviction is taken back instead, its sets unfenced,
        // and the process is no victim while that fire is held.
        if !planner.quiesce_unless_held(pid, handle.quiesce()).await {
            tracing::debug!(
                %pid,
                "planner: an eviction is taken back: a fire of its waits for device room"
            );
            drop(fence);
            planner.eviction_failed(pid);
            return;
        }
    }
    tracing::debug!(%pid, "planner: an eviction waits for its state's device folds");
    let stores = crate::store::registry::get(model, engine);
    // A set a fire still folds by a count the device computes keeps its
    // state where the engine holds the record, whose length is the engine's
    // alone until that fold settles: the suspend waits for it, as it waits
    // for the fires themselves, and every way a fire ends wakes it.
    let rs_sets: Vec<_> = rs_working_sets.iter().copied().collect();
    crate::store::rs::device_folds_settled(&stores.rs, &rs_sets).await;
    let quiesced = began.elapsed();
    // Shard-autonomous VM eviction (`Unpin(Preserve)`): release runtime device
    // credits while retaining logical IDs so `VmPool` swaps to HostPinned/LocalDisk
    // autonomously with zero `Tiers` calls from runtime.
    let live = |kv: &crate::store::kv::KvStore| -> HashSet<WorkingSetId> {
        let sets = working_sets.iter().copied();
        sets.filter(|&ws| kv.page_len(ws).is_ok()).collect()
    };
    let freed = crate::store::registry::with_kv_lock(&stores.kv, "planner-vm-evict", |kv| {
        let live = live(kv);
        if live.is_empty() {
            0
        } else {
            kv.vm_suspend(&live)
        }
    });
    let rs_freed = if rs_working_sets.is_empty() {
        Default::default()
    } else {
        stores.rs.lock().unwrap().vm_suspend(&rs_working_sets)
    };
    if freed == 0
        && rs_freed.is_zero()
        && crate::store::registry::with_kv_lock(&stores.kv, "planner-vm-evict", |kv| {
            let live = live(kv);
            kv.vm_unsuspend(&live)
        })
    {
        tracing::debug!(pid = %pid, "planner: vm eviction found nothing reclaimable");
        planner.eviction_found_nothing(pid);
        return;
    }
    if let Err(error) = crate::scheduler::flush_vm(engine).await {
        tracing::warn!(pid = %pid, %error, "planner: vm eviction flush failed");
    }
    fence.keep_raised();
    tracing::debug!(
        "vm-evict pid={} drained_ms={} quiesced_ms={} done_ms={} freed={}",
        pid,
        drained.as_millis(),
        quiesced.as_millis(),
        began.elapsed().as_millis(),
        freed
    );
    planner.report_evicted(pid, freed as u32, rs_freed);
}

/// Whether a pin named a page the shard no longer holds.
fn not_resident(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<::engine::Error>(),
            Some(::engine::Error::NotResident { .. })
        )
    })
}

/// Whether a set of these is gone.
fn any_let_go(
    stores: &crate::store::registry::Stores,
    kv: &HashSet<WorkingSetId>,
    rs: &HashSet<crate::store::rs::RsWorkingSetId>,
) -> bool {
    crate::store::registry::with_kv_lock(&stores.kv, "planner-let-go", |store| {
        kv.iter().any(|&ws| store.page_len(ws).is_err())
    }) || {
        let store = stores.rs.lock().unwrap();
        rs.iter().any(|&ws| !store.holds(ws))
    }
}

/// A restore a shard brings back, on its way: dropped before it commits, it
/// is taken back. Left open where its task died, its pages would be in a move
/// for good, and every other restore that wants one would wait for its end.
pub(super) struct VmRestoreGuard {
    pub(super) model: usize,
    pub(super) engine: usize,
    pub(super) kv: Option<KvResidencyTxn>,
    pub(super) rs: Option<crate::store::rs::RsGrant>,
}

impl VmRestoreGuard {
    fn commit(mut self) {
        let stores = crate::store::registry::get(self.model, self.engine);
        if let Some(txn) = self.kv.take() {
            crate::store::registry::with_kv_lock(&stores.kv, "planner-vm-commit", |kv| {
                kv.vm_commit_restore(txn);
            });
        }
        if let Some(given) = self.rs.take() {
            stores.rs.lock().unwrap().vm_commit_restore(given);
        }
    }
}

impl Drop for VmRestoreGuard {
    fn drop(&mut self) {
        let (kv, rs) = (self.kv.take(), self.rs.take());
        if kv.is_none() && rs.is_none() {
            return;
        }
        let stores = crate::store::registry::get(self.model, self.engine);
        if let Some(txn) = kv {
            crate::store::registry::with_kv_lock(&stores.kv, "planner-vm-abort", |kv| {
                kv.vm_abort_restore(txn);
            });
        }
        if let Some(given) = rs {
            stores.rs.lock().unwrap().vm_abort_restore(given);
        }
    }
}

async fn restore(
    planner: Arc<ResidencyPlanner>,
    pid: ProcessId,
    mut pages: super::grant::DevicePageReservation,
    mut slots: super::grant::RsSlotReservation,
) {
    let (model, engine) = planner.locus();
    let working_sets: HashSet<WorkingSetId> =
        crate::inferlet::process::residency::kv_working_set_ids(pid, model, engine);
    let rs_working_sets =
        crate::inferlet::process::residency::rs_working_set_ids(pid, model, engine);
    let stores = crate::store::registry::get(model, engine);
    let began = Instant::now();
    // Shard-autonomous VM restore (`PinPages` / `PinRecords`): transfer granted
    // device credits back onto the victim's saved logical IDs and pin them in
    // `VmPool` without any `Tiers` calls from runtime.
    let mut pin_ops = Vec::new();
    let mut resumed = VmRestoreGuard {
        model,
        engine,
        kv: None,
        rs: None,
    };
    if !working_sets.is_empty() {
        let ended = crate::store::registry::with_kv_lock(&stores.kv, "planner-vm-restore", |kv| {
            kv.moves_ended()
        });
        loop {
            let notified = ended.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            let prepared =
                crate::store::registry::with_kv_lock(&stores.kv, "planner-vm-restore", |kv| {
                    kv.vm_prepare_restore(&working_sets, pages.lend())
                });
            match prepared {
                Ok((txn, ops)) => {
                    pin_ops.extend(ops);
                    resumed.kv = Some(txn);
                    break;
                }
                // Another restore brings pages it shares: it waits for
                // that one to end.
                Err(KvStoreError::MoveInFlight) => notified.await,
                Err(KvStoreError::GrantMismatch { .. }) => {
                    planner.requeue_restore(pid);
                    return;
                }
                Err(error) => {
                    planner.restore_faulted(pid, &format!("kv vm restore prepare: {error}"));
                    return;
                }
            }
        }
    }
    drop(pages);
    if !rs_working_sets.is_empty() {
        use crate::store::rs::RsError;
        let ended = stores.rs.lock().unwrap().moves_ended();
        loop {
            let notified = ended.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            let prepared = stores
                .rs
                .lock()
                .unwrap()
                .vm_prepare_restore(&rs_working_sets, slots.lend());
            match prepared {
                Ok((given, ops)) => {
                    pin_ops.extend(ops);
                    resumed.rs = Some(given);
                    break;
                }
                // That one has all it wants, and waits for no one.
                Err(RsError::MoveInFlight) => notified.await,
                Err(error) => {
                    drop(resumed);
                    if matches!(error, RsError::GrantMismatch { .. }) {
                        planner.requeue_restore(pid);
                    } else {
                        let why = format!("rs vm restore prepare: {error}");
                        planner.restore_faulted(pid, &why);
                    }
                    return;
                }
            }
        }
    }
    drop(slots);
    if !pin_ops.is_empty()
        && let Err(error) = crate::scheduler::pin_vm(engine, pin_ops).await
    {
        let pages = resumed.kv.as_ref().map_or(0, KvResidencyTxn::moved);
        drop(resumed);
        let is_exhausted = error.chain().any(|cause| {
            matches!(
                cause.downcast_ref::<::engine::Error>(),
                Some(::engine::Error::Exhausted { .. })
            )
        });
        if is_exhausted {
            let needed = (pages as u32).max(1);
            tracing::warn!(
                pid = %pid,
                %error,
                needed,
                "planner: vm restore pin exhausted; preempting victim and backing off"
            );
            // Where nobody but those whose fires are held for room could go,
            // one of them gives way, or the restore would be tried for ever.
            if planner.preempt_for_pin_debt(needed).is_empty()
                && planner.with_inner(|inner| inner.evicting.is_empty())
            {
                planner.give_way(Some(pid));
            }
            crate::scheduler::flush_vm_nonblocking(engine);
            planner.requeue_restore_after_pin_exhausted(pid);
        } else if not_resident(&error) && any_let_go(&stores, &working_sets, &rs_working_sets) {
            // Let go since its pages were named here, a set's went to
            // the shard ahead of the pins: the rest is asked anew. Each
            // such try has a set fewer.
            tracing::debug!(%pid, %error, "planner: a restore's set was let go under it");
            planner.requeue_restore(pid);
        } else {
            tracing::error!(pid = %pid, %error, "planner: vm restore pin fatal error; faulting restore");
            planner.restore_faulted(pid, &format!("vm restore pin: {error}"));
        }
        return;
    }
    resumed.commit();
    tracing::debug!(
        "vm-restore-done pid={} ms={}",
        pid,
        began.elapsed().as_millis()
    );
    planner.report_restored(pid);
    crate::scheduler::nudge(engine);
}
