//! Promoting a pass: sealing pages on landing, supplying what it reads, promoting and resuming it.

use super::*;

pub(super) static SEALED_PAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a keyed pass claimed to compute, and the rows it computes: passes
/// whose first pages it claimed wait for its fires to land. Landed whole,
/// the rows it froze seal there and then, and the waiters map them in;
/// otherwise (failed, refused, dropped) the claims go unsealed, and a waiter
/// computes the pages itself. Never waits on anything: it runs where the
/// pass's last fire resolves, or goes as the pass does.
pub(super) struct SealOnLanding {
    pub(super) claims: crate::pipeline::coalesce::ClaimGuard,
    pub(super) stores: crate::store::registry::Stores,
    pub(super) ws: crate::store::kv::page_table::WorkingSetId,
    pub(super) start: u64,
    pub(super) slots: Vec<crate::store::kv::hash::Hash256>,
    pub(super) page_size: u32,
    pub(super) failure: PipelineFailure,
}

impl SealOnLanding {
    /// Seals once every one of the pass's `fires` has settled, whatever
    /// order they land in, if each landed; a hook never run (its fire gone
    /// unresolved, or the runtime with it) counts as not landed, or drops
    /// the claims as the last hook goes.
    pub(super) fn on_landing(self, fires: &[crate::engine::WorkItemCompletion]) {
        struct Countdown {
            left: std::sync::atomic::AtomicUsize,
            whole: std::sync::atomic::AtomicBool,
            sealing: Mutex<Option<SealOnLanding>>,
        }
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        let countdown = Arc::new(Countdown {
            left: std::sync::atomic::AtomicUsize::new(fires.len()),
            whole: std::sync::atomic::AtomicBool::new(true),
            sealing: Mutex::new(Some(self)),
        });
        for fire in fires {
            let countdown = Arc::clone(&countdown);
            fire.on_settled_landed(move |landed| {
                if !landed {
                    countdown.whole.store(false, Release);
                }
                if countdown.left.fetch_sub(1, AcqRel) == 1
                    && let Some(sealing) = countdown.sealing.lock().unwrap().take()
                {
                    sealing.landed(countdown.whole.load(Acquire));
                }
            });
        }
    }

    pub(super) fn landed(self, landed: bool) {
        if landed && pipeline_failed(&self.failure).is_none() {
            let sealed =
                crate::store::registry::with_kv_lock(&self.stores.kv, "host-other", |kv| {
                    kv.seal_landed(self.ws, self.start, &self.slots, self.page_size)
                });
            match sealed {
                Ok(pages) => {
                    SEALED_PAGES.fetch_add(u64::from(pages), std::sync::atomic::Ordering::Relaxed);
                }
                Err(error) => tracing::debug!(%error, "kv supply: sealing what a pass landed"),
            }
        }
        drop(self.claims);
    }
}

pub(super) struct SupplyCounts {
    pub(super) passes: std::sync::atomic::AtomicU64,
    pub(super) tokens: std::sync::atomic::AtomicU64,
    pub(super) held: std::sync::atomic::AtomicU64,
    pub(super) found: std::sync::atomic::AtomicU64,
    pub(super) mapped: std::sync::atomic::AtomicU64,
}

/// Every count back to none, for the next boot.
pub(super) fn reset() {
    use std::sync::atomic::Ordering::Relaxed;
    for count in [
        &SEALED_PAGES,
        &SUPPLIED.passes,
        &SUPPLIED.tokens,
        &SUPPLIED.held,
        &SUPPLIED.found,
        &SUPPLIED.mapped,
    ] {
        count.store(0, Relaxed);
    }
}

pub(super) static SUPPLIED: SupplyCounts = SupplyCounts {
    passes: std::sync::atomic::AtomicU64::new(0),
    tokens: std::sync::atomic::AtomicU64::new(0),
    held: std::sync::atomic::AtomicU64::new(0),
    found: std::sync::atomic::AtomicU64::new(0),
    mapped: std::sync::atomic::AtomicU64::new(0),
};

#[derive(Clone, Copy)]
pub(super) enum Attach {
    No,
    Kv,
    /// KV pages on a fresh state would read as another sequence.
    Checkpoint(crate::store::rs::RsWorkingSetId),
}

/// Whether a pass from `held` rows that keys `keyed` more ends no page past
/// the held rows while starting inside one: it can map, claim or bring up
/// nothing, no whole page of it being keyed beyond what the set holds.
pub(super) fn ends_no_page(held: u64, keyed: u64, page_size: u32) -> bool {
    let page = u64::from(page_size.max(1));
    !held.is_multiple_of(page) && (held + keyed) / page == held / page
}

/// What a pass that `may` map takes from the cache: nothing on an engine
/// whose lanes each take a shared page's room
/// ([`::engine::Capabilities::pages_per_lane`]), its rows computed again into
/// pages of its own; else KV pages, or a window's checkpoint (`state`).
pub(super) fn attach_of(
    may: bool,
    pages_per_lane: bool,
    kv_only: bool,
    state: Option<crate::store::rs::RsWorkingSetId>,
) -> Attach {
    match state {
        _ if !may || pages_per_lane => Attach::No,
        _ if kv_only => Attach::Kv,
        Some(rs) => Attach::Checkpoint(rs),
        None => Attach::No,
    }
}

/// Whether a pass reads its keys ([`supply`]): one that may map, or one
/// that keeps recurrent state (its checkpoints are named by them).
pub(super) fn takes_supply(attach: Attach, keeps_state: bool) -> bool {
    !matches!(attach, Attach::No) || keeps_state
}

#[derive(Default)]
pub(super) struct Supplied {
    pub(super) rows: u32,
    pub(super) keys: Vec<crate::store::kv::hash::Hash256>,
}

/// Maps in the sealed pages holding a keyed pass's first rows, short of its
/// last row's page, which is read out so always computed. Mapping freezes
/// nothing: what the set has folded is what its passes state. A recurrent
/// state is folded through the checkpoint it resumes from, so it resumes no
/// further than the `folds` rows the pass folds.
/// Async variant of [`supply`] used on the live fire path: when adopting an RS
/// checkpoint whose droppable unpin was already flushed to a VM shard, runs
/// `scheduler::pin_vm` synchronously BEFORE mapping KV pages, rolling back cleanly
/// to a full prefill if the shard evicted the record before the pin landed.
pub(super) async fn supply_async(
    engine: usize,
    stores: &crate::store::registry::Stores,
    ws: crate::store::kv::page_table::WorkingSetId,
    full: &crate::engine::FireRequest,
    slots: &[crate::store::kv::hash::Hash256],
    attach: Attach,
    folds: u64,
    page_size: u32,
) -> Supplied {
    supply_async_with_pin(
        stores,
        ws,
        full,
        slots,
        attach,
        folds,
        page_size,
        |pin_ops| async move { crate::scheduler::pin_vm(engine, pin_ops).await },
    )
    .await
}

async fn supply_async_with_pin<F, Fut>(
    stores: &crate::store::registry::Stores,
    ws: crate::store::kv::page_table::WorkingSetId,
    full: &crate::engine::FireRequest,
    slots: &[crate::store::kv::hash::Hash256],
    attach: Attach,
    folds: u64,
    page_size: u32,
    pin_fn: F,
) -> Supplied
where
    F: FnOnce(Vec<::engine::wire::ShardMutation>) -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<()>>,
{
    if !matches!(attach, Attach::Checkpoint(_)) {
        return supply(stores, ws, full, slots, attach, folds, page_size);
    }
    let Attach::Checkpoint(rs) = attach else {
        unreachable!()
    };
    use std::sync::atomic::Ordering::Relaxed;
    if slots.is_empty() {
        return Supplied::default();
    }
    let held = u64::from(full.lanes[0].kv.held);
    let rows = slots.len() as u64;
    let page = u64::from(page_size.max(1));
    let limit = (held + rows - 1) / page;
    let tokens_of = |pages: u64| &full.lanes[0].tokens[..((pages * page) - held) as usize];
    let fresh = (held == 0).then(|| crate::store::kv::KvStore::fresh_page_keys(slots, page_size));
    let looked = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
        let keys = match fresh {
            Some(keys) => keys,
            None => {
                let Some(keys) = kv.page_keys(ws, held, slots, page_size)? else {
                    return Ok(None);
                };
                keys
            }
        };
        let run = kv.cached_run(&keys);
        let clean = held.is_multiple_of(page) && kv.mapped_len(ws)? == held / page;
        Ok::<_, crate::store::kv::KvStoreError>(Some((run, keys, clean)))
    });
    let (run, keys, clean) = match looked {
        Ok(Some(found)) => found,
        Ok(None) => return Supplied::default(),
        Err(error) => {
            tracing::warn!(%error, "kv supply: the lookup failed; the pass computes all it writes");
            return Supplied::default();
        }
    };
    let mut mapped = 0u64;
    if clean && held == 0 {
        let reach = run.len().min((limit.min(folds / page)) as usize);
        mapped = resume_async_with_pin(stores, ws, rs, &keys, reach, page_size, pin_fn).await;
        if mapped > 0 {
            let logged = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
                kv.log_rows(ws, 0, tokens_of(mapped))
            });
            if let Err(error) = logged {
                tracing::debug!(%error, "kv supply: logging what was mapped in");
            }
        }
    }
    let total = held + rows;
    let found = (run.len() as u64).min(limit) * page;
    let mapped_rows = mapped * page;
    let passes = SUPPLIED.passes.fetch_add(1, Relaxed) + 1;
    let tokens = SUPPLIED.tokens.fetch_add(total, Relaxed) + total;
    let held = SUPPLIED.held.fetch_add(held, Relaxed) + held;
    let found = SUPPLIED.found.fetch_add(found, Relaxed) + found;
    let mapped_total = SUPPLIED.mapped.fetch_add(mapped_rows, Relaxed) + mapped_rows;
    if passes.is_multiple_of(256) {
        tracing::info!(
            passes,
            tokens,
            held,
            found,
            mapped = mapped_total,
            sealed_pages = SEALED_PAGES.load(Relaxed),
            "kv supply: over keyed passes, what sealed pages held and what was mapped in"
        );
    }
    Supplied {
        rows: u32::try_from(mapped_rows).unwrap_or(0),
        keys,
    }
}

fn is_vm_not_resident(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(|cause| matches!(cause.downcast_ref::<::engine::Error>(), Some(::engine::Error::NotResident { .. })))
}

async fn resume_async_with_pin<F, Fut>(
    stores: &crate::store::registry::Stores,
    ws: crate::store::kv::page_table::WorkingSetId,
    rs: crate::store::rs::RsWorkingSetId,
    keys: &[crate::store::kv::hash::Hash256],
    reach: usize,
    page_size: u32,
    pin_fn: F,
) -> u64
where
    F: FnOnce(Vec<::engine::wire::ShardMutation>) -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<()>>,
{
    let adopted = {
        let mut store = stores.rs.lock().unwrap();
        let mut found = None;
        for pages in (1..=reach).rev() {
            let key = &keys[pages - 1];
            if store.has_checkpoint(key)
                && let Ok((true, pin_ops)) = store.adopt_checkpoint_checked(rs, key)
            {
                found = Some((pages, pin_ops));
                break;
            }
        }
        found
    };
    let Some((pages, pin_ops)) = adopted else {
        return 0;
    };
    if !pin_ops.is_empty()
        && let Err(error) = pin_fn(pin_ops.clone()).await
    {
        let evicted = is_vm_not_resident(&error);
        tracing::debug!(
            %error,
            evicted,
            "kv supply: rs checkpoint pin_vm failed; falling back to prefill"
        );
        let mut store = stores.rs.lock().unwrap();
        let _ = store.forget_state(rs);
        // Only invalidate cached checkpoints when the shard explicitly reported
        // NotResident (evicted/unallocated). Transient capacity errors such as
        // Exhausted on swap-in leave the shard's record intact and must NOT
        // drop the runtime's record tracking.
        if evicted {
            for op in &pin_ops {
                if let ::engine::wire::ShardMutation::PinPages { kind, pages } = op {
                    let _ = store.on_vm_evicted(*kind, pages);
                }
            }
        }
        return 0;
    }
    let pages = pages as u64;
    let mapped = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
        let run = kv.cached_run(&keys[..pages as usize]);
        if run.len() as u64 != pages {
            return Ok(0);
        }
        let mapped = kv.attach_run(ws, &run, pages)?;
        if mapped == pages {
            kv.freeze(ws, pages * u64::from(page_size.max(1)))?;
        }
        Ok::<_, crate::store::kv::KvStoreError>(mapped)
    });
    match mapped {
        Ok(mapped) if mapped == pages => pages,
        outcome => {
            if let Err(error) = outcome {
                tracing::debug!(%error, "kv supply: mapping a checkpoint's pages in");
            }
            if let Err(error) = stores.rs.lock().unwrap().forget_state(rs) {
                tracing::debug!(%error, "kv supply: dropping a state not resumed");
            }
            0
        }
    }
}

pub(super) fn supply(
    stores: &crate::store::registry::Stores,
    ws: crate::store::kv::page_table::WorkingSetId,
    full: &crate::engine::FireRequest,
    slots: &[crate::store::kv::hash::Hash256],
    attach: Attach,
    folds: u64,
    page_size: u32,
) -> Supplied {
    use std::sync::atomic::Ordering::Relaxed;
    let held = u64::from(full.lanes[0].kv.held);
    let rows = slots.len() as u64;
    let page = u64::from(page_size.max(1));
    let limit = (held + rows - 1) / page;
    let tokens_of = |pages: u64| &full.lanes[0].tokens[..((pages * page) - held) as usize];
    let fresh = (held == 0).then(|| crate::store::kv::KvStore::fresh_page_keys(slots, page_size));
    let looked = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
        let keys = match fresh {
            Some(keys) => keys,
            None => {
                let Some(keys) = kv.page_keys(ws, held, slots, page_size)? else {
                    return Ok(None);
                };
                keys
            }
        };
        // A pass that may map nothing in looks nothing up.
        let run = match attach {
            Attach::No => Vec::new(),
            _ => kv.cached_run(&keys),
        };
        let clean = held.is_multiple_of(page) && kv.mapped_len(ws)? == held / page;
        let mapped = match attach {
            Attach::Kv if clean && kv.keeps() => {
                let mapped = kv.attach_run(ws, &run, limit)?;
                kv.log_rows(ws, held, tokens_of(held / page + mapped))?;
                mapped
            }
            Attach::Kv if !run.is_empty() => {
                tracing::debug!(
                    target: "pie::kv",
                    found = run.len(),
                    held,
                    why = if kv.keeps() {
                        "the set's rows end inside a page or past what it maps"
                    } else {
                        "the store keeps nothing"
                    },
                    "attach: found pages not mapped"
                );
                0
            }
            _ => 0,
        };
        Ok::<_, crate::store::kv::KvStoreError>(Some((run, keys, mapped, clean)))
    });
    let (run, keys, mut mapped, clean) = match looked {
        Ok(Some(found)) => found,
        Ok(None) => return Supplied::default(),
        Err(error) => {
            tracing::warn!(%error, "kv supply: the lookup failed; the pass computes all it writes");
            return Supplied::default();
        }
    };
    if let Attach::Checkpoint(rs) = attach
        && clean
        && held == 0
    {
        mapped = resume(
            stores,
            ws,
            rs,
            &keys,
            run.len().min((limit.min(folds / page)) as usize),
            page_size,
        );
        if mapped > 0 {
            let logged = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
                kv.log_rows(ws, 0, tokens_of(mapped))
            });
            if let Err(error) = logged {
                tracing::debug!(%error, "kv supply: logging what was mapped in");
            }
        }
    }
    let total = held + rows;
    // As far as it could map: whole pages short of the last row's.
    let found = (run.len() as u64).min(limit) * page;
    let mapped_rows = mapped * page;
    let passes = SUPPLIED.passes.fetch_add(1, Relaxed) + 1;
    let tokens = SUPPLIED.tokens.fetch_add(total, Relaxed) + total;
    let held = SUPPLIED.held.fetch_add(held, Relaxed) + held;
    let found = SUPPLIED.found.fetch_add(found, Relaxed) + found;
    let mapped_total = SUPPLIED.mapped.fetch_add(mapped_rows, Relaxed) + mapped_rows;
    if passes.is_multiple_of(256) {
        tracing::info!(
            passes,
            tokens,
            held,
            found,
            mapped = mapped_total,
            sealed_pages = SEALED_PAGES.load(Relaxed),
            "kv supply: over keyed passes, what sealed pages held and what was mapped in"
        );
    }
    Supplied {
        rows: u32::try_from(mapped_rows).unwrap_or(0),
        keys,
    }
}

/// Runs under a fire lease, so its own process is not suspended under it; the
/// run stays held until mapped in.
pub(super) async fn promote<C: FireContext>(
    ctx: &mut C,
    stores: &crate::store::registry::Stores,
    ws: &KvWorkingSet,
    full: &crate::engine::FireRequest,
    slots: &[crate::store::kv::hash::Hash256],
    pipeline_id: uuid::Uuid,
) -> Result<Option<Promoted>, String> {
    let (engine, page_size) = (ws.engine, stores.kv_page_size);
    let held = u64::from(full.lanes[0].kv.held);
    let page = u64::from(page_size.max(1));
    let limit = ((held + slots.len() as u64 - 1) / page) as usize;
    let fresh = (held == 0).then(|| crate::store::kv::KvStore::fresh_page_keys(slots, page_size));
    let found = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
        let keys = match fresh {
            Some(keys) => keys,
            None => {
                let Some(keys) = kv.page_keys(ws.id, held, slots, page_size)? else {
                    return Ok::<_, crate::store::kv::KvStoreError>(None);
                };
                keys
            }
        };
        let mut run = kv.cached_run_any_tier(&keys);
        run.truncate(limit);
        let below = kv.below_device(&run);
        Ok((below > 0).then_some((run, below)))
    })
    .map_err(|error| error.to_string())?;
    let Some((run, below)) = found else {
        return Ok(None);
    };
    let demand = crate::planner::Demand {
        kv_pages: u32::try_from(below).unwrap_or(u32::MAX),
        rs: Default::default(),
    };
    let Some(mut grant) = acquire_grant(ctx, pipeline_id, demand, || Ok(Vec::new())).await? else {
        return Ok(None);
    };
    let Ok(lease) = ws.fire_lease() else {
        return Ok(None);
    };
    let prepared = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
        kv.prepare_promote(&run, grant.lend_kv())
    })
    .map_err(|error| error.to_string())?;
    let Some(txn) = prepared else {
        return Ok(None);
    };
    let mut guard = PromoteGuard {
        stores: stores.clone(),
        engine,
        txn: Some(txn),
        in_flight: Vec::new(),
        submitted: false,
    };
    let (kind, plans) = guard.txn.as_ref().map_or_else(
        || (crate::scheduler::TierKind::Kv, Vec::new()),
        |txn| {
            (
                crate::scheduler::TierKind::kv(txn.shape()),
                txn.copy_plans(),
            )
        },
    );
    for (tier, device, slots) in plans {
        let copy = crate::scheduler::TierMove {
            kind,
            tier,
            out: false,
            device,
            slots,
            source: None,
        };
        let completion = crate::scheduler::copy_tier_tracked(engine, &copy)
            .map_err(|error| format!("{error:#}"))?;
        guard.submitted = true;
        guard.in_flight.push(completion.clone());
        completion.wait().await.map_err(|error| error.to_string())?;
    }
    guard.in_flight.clear();
    let txn = guard.txn.take().expect("taken once");
    let pin =
        crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| kv.commit_promote(txn))
            .map_err(|error| error.to_string())?;
    Ok(Some(Promoted {
        pages: below as u64,
        stores: stores.clone(),
        pin: Some(pin),
        _lease: lease,
    }))
}

/// Dropped before it commits, it gives back what it took once any copy it
/// started has landed: written its destinations, not only settled.
pub(super) struct PromoteGuard {
    pub(super) stores: crate::store::registry::Stores,
    pub(super) engine: usize,
    pub(super) txn: Option<crate::store::kv::KvResidencyTxn>,
    pub(super) in_flight: Vec<crate::scheduler::ControlCompletion>,
    /// A copy of the promote was handed to the engine.
    pub(super) submitted: bool,
}

impl Drop for PromoteGuard {
    fn drop(&mut self) {
        let Some(txn) = self.txn.take() else {
            return;
        };
        let stores = self.stores.clone();
        let in_flight = std::mem::take(&mut self.in_flight);
        let abort = move || {
            crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
                kv.abort_restore(txn);
            });
            for planner in crate::planner::planners() {
                planner.pages_freed();
            }
        };
        if !self.submitted {
            abort();
            return;
        }
        if !crate::rt::has_runtime() {
            tracing::error!(
                "a promote dropped with a copy handed to the engine and no runtime; \
                 preserving its pages to avoid reuse under the copy"
            );
            return;
        }
        let engine = self.engine;
        crate::rt::spawn(async move {
            let settled = crate::scheduler::settle_copies(engine);
            if let Err(error) = crate::scheduler::abort_once_landed(in_flight, settled, abort).await
            {
                tracing::error!(
                    engine,
                    %error,
                    "a promote's copies did not settle; preserving its pages to avoid reuse \
                     under a copy"
                );
            }
        });
    }
}

pub(super) struct Promoted {
    /// Pages of the run that came up from below the device.
    pub(super) pages: u64,
    pub(super) stores: crate::store::registry::Stores,
    pub(super) pin: Option<crate::store::kv::ReaderPin>,
    pub(super) _lease: crate::store::kv::working_set::KvFireLease,
}

impl Drop for Promoted {
    fn drop(&mut self) {
        if let Some(pin) = self.pin.take() {
            crate::store::registry::with_kv_lock(&self.stores.kv, "host-other", |kv| {
                kv.release_reader(pin);
            });
        }
    }
}

/// Resumes a hybrid pass from its furthest checkpoint within `reach` pages,
/// which both halves are then folded through; none when either half is gone
/// by then, and `rs` holds no state again, the set having folded nothing.
pub(crate) fn resume(
    stores: &crate::store::registry::Stores,
    ws: crate::store::kv::page_table::WorkingSetId,
    rs: crate::store::rs::RsWorkingSetId,
    keys: &[crate::store::kv::hash::Hash256],
    reach: usize,
    page_size: u32,
) -> u64 {
    let adopted = {
        let mut store = stores.rs.lock().unwrap();
        (1..=reach).rev().find(|&pages| {
            let key = &keys[pages - 1];
            store.has_checkpoint(key) && store.adopt_checkpoint(rs, key).unwrap_or(false)
        })
    };
    let Some(pages) = adopted else {
        return 0;
    };
    let pages = pages as u64;
    let mapped = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
        let run = kv.cached_run(&keys[..pages as usize]);
        if run.len() as u64 != pages {
            return Ok(0);
        }
        let mapped = kv.attach_run(ws, &run, pages)?;
        if mapped == pages {
            kv.freeze(ws, pages * u64::from(page_size.max(1)))?;
        }
        Ok::<_, crate::store::kv::KvStoreError>(mapped)
    });
    match mapped {
        Ok(mapped) if mapped == pages => pages,
        outcome => {
            if let Err(error) = outcome {
                tracing::debug!(%error, "kv supply: mapping a checkpoint's pages in");
            }
            if let Err(error) = stores.rs.lock().unwrap().forget_state(rs) {
                tracing::debug!(%error, "kv supply: dropping a state not resumed");
            }
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A decode step inside a page ends none and maps nothing; the step that
    /// ends a page, one starting on a page, and a prefill are still keyed.
    #[test]
    fn a_pass_inside_a_page_ends_none_and_one_ending_a_page_is_keyed() {
        assert!(ends_no_page(33, 1, 16), "mid-page decode");
        assert!(
            ends_no_page(17, 14, 16),
            "up to the page's last row but one"
        );
        assert!(!ends_no_page(47, 1, 16), "ends its page");
        assert!(!ends_no_page(32, 1, 16), "starts on a page");
        assert!(!ends_no_page(0, 300, 16), "a prefill");
        assert!(!ends_no_page(20, 40, 16), "crosses pages");
    }

    /// A pass that maps nothing and keeps no recurrent state reads no keys;
    /// one that keeps state, or may map, does.
    #[test]
    fn a_pass_that_maps_nothing_and_keeps_no_state_reads_no_keys() {
        assert!(!takes_supply(Attach::No, false));
        assert!(
            takes_supply(Attach::No, true),
            "its checkpoints are named by them"
        );
        assert!(takes_supply(Attach::Kv, false));
    }

    fn make_hybrid_stores_with_checkpoint() -> (
        crate::store::registry::Stores,
        crate::store::kv::hash::Hash256,
        crate::store::kv::page_table::WorkingSetId,
        crate::store::rs::RsWorkingSetId,
        Vec<u32>,
    ) {
        use ::engine::chunk::{
            ChunkFacts, Growth, Reserved, ReservedRun, SegmentFacts, ShapeId, SlotKind, SlotRole,
            SlotShape,
        };
        use crate::store::chunks::Seats;
        use crate::store::kv::{KvStore, PageCommit};
        use crate::store::rs::{RsGeometry, RsStore};
        use crate::store::shared::SharedPool;
        use crate::store::vm::VmTracker;
        use std::sync::{Arc, Mutex};

        let facts = ChunkFacts {
            chunk_bytes: 1024,
            total_chunks: 10,
            segment_chunks: 10,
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
                SlotShape {
                    id: ShapeId(0),
                    kind: SlotKind::List {
                        tokens: 16,
                        rate: 1,
                        window: None,
                    },
                    slot_bytes: 512,
                    slots_per_chunk: 2,
                    sets_per_working_set: 1,
                    rows: Vec::new(),
                    pinned: None,
                    role: SlotRole::State,
                },
                SlotShape {
                    id: ShapeId(1),
                    kind: SlotKind::Fixed { pieces: 1 },
                    slot_bytes: 1024,
                    slots_per_chunk: 1,
                    sets_per_working_set: 1,
                    rows: Vec::new(),
                    pinned: None,
                    role: SlotRole::State,
                },
            ],
            ..ChunkFacts::default()
        };
        let shared = Arc::new(Mutex::new(SharedPool::new(&facts, 256).unwrap()));
        let vm = Arc::new(VmTracker::new(4096));
        let mut kv = KvStore::new_with_swap(16, 16, 0, [7u8; 32]);
        let ws_src = kv.create_shared_working_set();
        kv.reserve(ws_src, 1).unwrap();
        let need = kv.write_demand(ws_src, &[0]).unwrap();
        let mut grant = kv.reserve_device_pages(need).unwrap();
        let prepared = kv.prepare_write_reserved(ws_src, &[0], &mut grant).unwrap();
        let seq = kv
            .publish_prepared(
                prepared,
                &[PageCommit {
                    token_hashes: Vec::new(),
                    page_hash: None,
                }],
            )
            .unwrap();
        kv.settle(seq);
        let tokens: Vec<u32> = (10..26).collect();
        let slots = kv.slot_hashes(ws_src, 0, &tokens, 16).unwrap().unwrap();
        let keys = KvStore::fresh_page_keys(&slots, 16);
        kv.seal_rows(ws_src, 0, &slots, 16).unwrap();
        kv.keep_checkpoint(ws_src, 1, None);
        kv.release_working_set(ws_src, 1);

        let geom = RsGeometry {
            state_size: 4096,
            buffer_page_tokens: 4,
        };
        let mut rs = RsStore::shared(&shared, None);
        rs.attach_vm_tracker(Arc::clone(&vm));
        let rs_src = rs.create_working_set(geom);
        let rs_prep = rs
            .prepare_group(rs_src, true, false, None, None, None)
            .unwrap();
        let rs_pub = rs.publish_prepared(rs_prep).unwrap();
        rs.settle(rs_pub);
        let key = keys[0];
        assert!(rs.checkpoint(rs_src, key, None).unwrap());
        rs.release_working_set(rs_src);
        // Simulate the shard having received the idle Droppable unpin so adopt_checkpoint_checked
        // must synchronously re-pin via pin_vm.
        vm.clear_pending_for_test();

        let ws_dst = kv.create_shared_working_set();
        let rs_dst = rs.create_working_set(geom);

        let stores = crate::store::registry::Stores {
            kv: Arc::new(parking_lot::Mutex::new(kv)),
            rs: Arc::new(Mutex::new(rs)),
            seats: Arc::new(Mutex::new(Seats::new(8))),
            kv_page_size: 16,
            context_pages: 16,
            shared: Some(shared),
            host: None,
            roles: None,
        };
        (stores, key, ws_dst, rs_dst, tokens)
    }

    #[tokio::test]
    async fn resume_async_drops_checkpoint_only_on_typed_not_resident() {
        use std::sync::atomic::{AtomicBool, Ordering};
        // Case 1: shard returns typed NotResident -> fallback to 0 AND evict checkpoint.
        let (stores, key, ws, rs, _) = make_hybrid_stores_with_checkpoint();
        let called1 = std::sync::Arc::new(AtomicBool::new(false));
        let c1 = called1.clone();
        let mapped = resume_async_with_pin(&stores, ws, rs, &[key], 1, 16, move |ops| async move {
            assert!(!ops.is_empty(), "must issue PinPages op for flushed checkpoint");
            c1.store(true, Ordering::SeqCst);
            Err(anyhow::Error::new(::engine::Error::NotResident {
                kind: "Record",
                id: 0,
            }))
        })
        .await;
        assert!(called1.load(Ordering::SeqCst));
        assert_eq!(mapped, 0);
        assert!(
            !stores.rs.lock().unwrap().has_checkpoint(&key),
            "typed NotResident pin failure must invalidate the evicted checkpoint"
        );

        // Case 2: shard returns Exhausted (transient swap-in pressure) -> fallback to 0
        // but MUST keep the checkpoint because the shard still holds the record.
        let (stores2, key2, ws2, rs2, _) = make_hybrid_stores_with_checkpoint();
        let called2 = std::sync::Arc::new(AtomicBool::new(false));
        let c2 = called2.clone();
        let mapped2 = resume_async_with_pin(&stores2, ws2, rs2, &[key2], 1, 16, move |ops| async move {
            assert!(!ops.is_empty(), "must issue PinPages op for flushed checkpoint");
            c2.store(true, Ordering::SeqCst);
            Err(anyhow::Error::new(::engine::Error::Exhausted {
                resource: "chunks",
                wanted: 1,
                available: 0,
            }))
        })
        .await;
        assert!(called2.load(Ordering::SeqCst));
        assert_eq!(mapped2, 0);
        assert!(
            stores2.rs.lock().unwrap().has_checkpoint(&key2),
            "transient Exhausted pin failure must NOT drop records the shard still holds"
        );
    }

    /// Regression: adopt a checkpoint whose RS record was evicted inside
    /// a real `shard::vm_pool::VmPool` under KV pressure, then drive `supply_async_with_pin`
    /// through `VmPool::pin_records`. The real `VmPool` returns typed `NotResident`, causing
    /// `supply_async` to fall back cleanly to 0 mapped rows and invalidate the checkpoint.
    #[tokio::test]
    async fn supply_async_rolls_back_and_invalidates_checkpoint_on_real_vm_pool_eviction() {
        use ::engine::chunk::{
            ChunkFacts, ChunkTable, Evacuation, Growth, Reserved, ReservedRun, SegmentFacts,
            ShapeId, SlotCopy, SlotKind, SlotRole, SlotShape, WeightResidency,
        };
        use ::engine::transfer::{DeviceReach, KvCopy, MemoryDomain};
        use ::engine::driver::{DeviceDriver, DriverLoaded};
        use ::engine::fire::{FrameId, FrameSubmission, FrameTicket};
        use ::engine::load::LoadRequest;
        use ::engine::wire::{PageKind, ShardMutation, UnpinMode};
        use ::shard::vm_pool::VmPool;
        use std::sync::{Arc, Mutex};

        struct MiniDriver {
            table: ChunkTable,
        }
        impl DeviceDriver for MiniDriver {
            fn kind(&self) -> &'static str { "mini" }
            fn load(&mut self, _: LoadRequest) -> ::engine::Result<DriverLoaded> {
                Err(::engine::Error::unsupported("mini", "load"))
            }
            fn submit(&mut self, _: FrameId, _: &FrameSubmission) -> ::engine::Result<FrameTicket> {
                Err(::engine::Error::unsupported("mini", "submit"))
            }
            fn chunk_table(&mut self) -> ::engine::Result<ChunkTable> { Ok(self.table.clone()) }
            fn commit_segments(&mut self, _: u32) -> ::engine::Result<()> { Ok(()) }
            fn release_segments(&mut self, _: u32) -> ::engine::Result<()> { Ok(()) }
            fn set_rung(&mut self, _: u32, _: u32) -> ::engine::Result<()> { Ok(()) }
            fn evacuate(&mut self, ev: &Evacuation) -> ::engine::Result<()> { self.table.apply(ev) }
            fn copy_slots(&mut self, _: &SlotCopy) -> ::engine::Result<()> { Ok(()) }
            fn copy_kv(&mut self, _: &KvCopy) -> ::engine::Result<()> { Ok(()) }
            fn settle_copies(&mut self) -> ::engine::Result<()> { Ok(()) }
            fn set_weight_residency(&mut self, _: &WeightResidency) -> ::engine::Result<u64> { Ok(0) }
        }

        let (stores, key, ws, rs, mut tokens) = make_hybrid_stores_with_checkpoint();
        // Append one extra token past the sealed page so `limit = (0 + 17 - 1) / 16 = 1`
        // and `supply_async_with_pin` attempts to resume the 1-page checkpoint.
        tokens.push(99);
        let slots = stores
            .kv
            .lock()
            .slot_hashes(ws, 0, &tokens, 16)
            .unwrap()
            .unwrap();
        let req = crate::engine::FireRequest::one(::engine::fire::Lane {
            tokens: tokens.clone(),
            ..Default::default()
        });

        // Construct a real 1-usable-chunk VmPool, allocate the checkpoint's record id (0),
        // unpin it Droppable, and evict it by allocating a KV page under pressure.
        let facts = ChunkFacts {
            chunk_bytes: 1024,
            total_chunks: 2, // 1 null + 1 usable chunk
            segment_chunks: 2,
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
                SlotShape {
                    id: ShapeId(0),
                    kind: SlotKind::List {
                        tokens: 16,
                        rate: 1,
                        window: None,
                    },
                    slot_bytes: 512,
                    slots_per_chunk: 2,
                    sets_per_working_set: 1,
                    rows: Vec::new(),
                    pinned: None,
                    role: SlotRole::State,
                },
                SlotShape {
                    id: ShapeId(1),
                    kind: SlotKind::Fixed { pieces: 1 },
                    slot_bytes: 512,
                    slots_per_chunk: 1,
                    sets_per_working_set: 1,
                    rows: Vec::new(),
                    pinned: None,
                    role: SlotRole::State,
                },
            ],
            ..ChunkFacts::default()
        };
        let mut drv = MiniDriver {
            table: ChunkTable::identity(2),
        };
        let mut pool = VmPool::new();
        pool.init(
            &facts,
            MemoryDomain::Device {
                ordinal: 0,
                reach: DeviceReach::Peer,
            },
            Some(drv.table.clone()),
        );
        let mut ev = Vec::new();
        let rec_id = stores.rs.lock().unwrap().checkpoint_record_id(&key).unwrap();
        pool.alloc_record(&mut drv, rec_id, &mut ev).unwrap();
        pool.unpin_records(&mut drv, &[rec_id], UnpinMode::Droppable, &mut ev)
            .unwrap();
        // Force eviction of the droppable RS record inside the real VmPool.
        pool.alloc_pages(&mut drv, PageKind::Kv, &[1], &mut ev)
            .unwrap();

        let shared_pool = Arc::new(Mutex::new((pool, drv)));
        let pool_ref = Arc::clone(&shared_pool);
        let supplied = supply_async_with_pin(
            &stores,
            ws,
            &req,
            &slots,
            Attach::Checkpoint(rs),
            16,
            16,
            move |ops| async move {
                let mut guard = pool_ref.lock().unwrap();
                let (ref mut pool, ref mut drv) = *guard;
                let mut ev = Vec::new();
                for op in ops {
                    if let ShardMutation::PinPages {
                        kind: PageKind::Record,
                        pages,
                    } = op
                    {
                        pool.pin_records(drv, &pages, &mut ev)
                            .map_err(anyhow::Error::new)?;
                    }
                }
                Ok(())
            },
        )
        .await;
        assert_eq!(supplied.rows, 0, "evicted record must roll back to full prefill");
        assert!(
            !stores.rs.lock().unwrap().has_checkpoint(&key),
            "real VmPool NotResident error must invalidate the evicted checkpoint"
        );
    }
}
