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
    /// The rows its media runs end before.
    pub(super) ends: Vec<u64>,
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
                    kv.seal_landed(self.ws, self.start, &self.slots, self.page_size, &self.ends)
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

/// Cached pages a pass may map in, from token 0: whole, or as far as a media
/// run that ends inside the last of them, before row `end`.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Found {
    pub(super) run: Vec<crate::store::kv::page_table::TriePageLocation>,
    pub(super) end: Option<u64>,
}

/// What a keyed pass looks its cached pages up by.
#[derive(Clone, Copy)]
pub(super) struct Lookup<'a> {
    /// The rows the pass's set holds.
    pub(super) held: u64,
    pub(super) named: &'a Rows,
    pub(super) slots: &'a [crate::store::kv::hash::Hash256],
    /// Its pages' keys, from token 0.
    pub(super) keys: &'a [crate::store::kv::hash::Hash256],
    pub(super) page: u64,
    /// The rows a recurrent state resumed is folded through at most.
    pub(super) folds: u64,
}

impl Lookup<'_> {
    /// The whole pages cached, short of the last row's, and the ends of media
    /// runs, furthest first: on the device alone (`resident`), or in any tier.
    /// Those past the pages alone, but where a state is resumed (`states`):
    /// none may be kept as far as the pages go.
    fn cached(
        &self,
        kv: &crate::store::kv::KvStore,
        resident: bool,
        states: bool,
    ) -> (Found, Vec<Found>) {
        let last = self.held + self.slots.len() as u64 - 1;
        let mut run = if resident {
            kv.cached_run(self.keys)
        } else {
            kv.cached_run_any_tier(self.keys)
        };
        run.truncate((last / self.page) as usize);
        let mut ends = Vec::new();
        // A set that holds rows goes on from them.
        if self.held == 0 {
            let past = self.named.whole(0, run.len() as u64 * self.page, self.page);
            for end in self.named.run_ends().rev() {
                if end <= past && !states {
                    break;
                }
                if end > last || end.is_multiple_of(self.page) {
                    continue;
                }
                let before = &self.keys[..(end / self.page) as usize];
                let run = kv.cached_run_end(before, &self.slots[end as usize - 1], resident);
                if !run.is_empty() {
                    ends.push(Found {
                        run,
                        end: Some(end),
                    });
                }
            }
        }
        (Found { run, end: None }, ends)
    }

    /// The furthest of what is cached that the pass resumes from: a hybrid
    /// from a checkpoint alone (`kept` by its key), mapping no page past it.
    fn furthest(
        &self,
        (mut whole, ends): (Found, Vec<Found>),
        kept: Option<&dyn Fn(&crate::store::kv::hash::Hash256) -> bool>,
    ) -> Found {
        let Some(kept) = kept else {
            return ends.into_iter().next().unwrap_or(whole);
        };
        let reach = whole.run.len().min((self.folds / self.page) as usize);
        let pages = (1..=reach).rev().find(|&pages| kept(&self.keys[pages - 1]));
        whole.run.truncate(pages.unwrap_or(0));
        let past = whole.run.len() as u64 * self.page;
        let at = |end: u64| past < end && end <= self.folds && kept(&self.slots[end as usize - 1]);
        (ends.into_iter())
            .find(|found| found.end.is_some_and(at))
            .unwrap_or(whole)
    }

    /// The key a state kept where `found` ends goes by.
    fn key_of(&self, found: &Found) -> Option<crate::store::kv::hash::Hash256> {
        match found.end {
            Some(end) => self.slots.get(end as usize - 1).copied(),
            None => self.keys.get(found.run.len().checked_sub(1)?).copied(),
        }
    }
}

/// The cached pages a pass maps in, held until it has.
pub(super) struct HeldRun {
    stores: crate::store::registry::Stores,
    found: Found,
    pin: Option<crate::store::kv::ReaderPin>,
}

impl HeldRun {
    pub(super) fn found(&self) -> &Found {
        &self.found
    }
}

impl Drop for HeldRun {
    fn drop(&mut self) {
        if let Some(pin) = self.pin.take() {
            crate::store::registry::with_kv_lock(&self.stores.kv, "host-other", |kv| {
                kv.put_down(pin);
            });
        }
    }
}

/// The cached pages a keyed pass may map in on an engine whose shards drop
/// idle cache on their own, pinned there before any is mapped: found and
/// mapped alone, one could be dropped before the fire that reads it, which
/// was then refused. Where one is gone the lookup is made again without it,
/// and the pass maps what is held here and no other: nothing, where none is.
#[allow(clippy::too_many_arguments)]
pub(super) async fn hold_cached<F, Fut>(
    stores: &crate::store::registry::Stores,
    ws: crate::store::kv::page_table::WorkingSetId,
    full: &crate::engine::FireRequest,
    named: &Rows,
    slots: &[crate::store::kv::hash::Hash256],
    attach: Attach,
    folds: u64,
    page_size: u32,
    pin_fn: F,
) -> HeldRun
where
    F: Fn(Vec<::engine::wire::ShardMutation>) -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<()>>,
{
    let mut held = HeldRun {
        stores: stores.clone(),
        found: Found::default(),
        pin: None,
    };
    let rows = u64::from(full.lanes[0].kv.held);
    if slots.is_empty() || (rows != 0 && matches!(attach, Attach::Checkpoint(_))) {
        return held;
    }
    let keys = if rows == 0 {
        crate::store::kv::KvStore::fresh_page_keys(slots, page_size)
    } else {
        let keys = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
            kv.page_keys(ws, rows, slots, page_size)
        });
        let Ok(Some(keys)) = keys else {
            return held;
        };
        keys
    };
    let lookup = Lookup {
        held: rows,
        named,
        slots,
        keys: &keys,
        page: u64::from(page_size.max(1)),
        folds,
    };
    let mut refused = Found::default();
    loop {
        let cached = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
            lookup.cached(kv, true, matches!(attach, Attach::Checkpoint(_)))
        });
        let found = if matches!(attach, Attach::Checkpoint(_)) {
            let store = stores.rs.lock().unwrap();
            lookup.furthest(cached, Some(&|key| store.has_checkpoint(key)))
        } else {
            lookup.furthest(cached, None)
        };
        // Refused again, it would be refused for good.
        if found == refused {
            return held;
        }
        let taken = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
            kv.hold_run(&found.run)
        });
        let Some((pin, pins)) = taken else {
            return held;
        };
        held.pin = Some(pin);
        if pins.is_empty() {
            held.found = found;
            return held;
        }
        let Err(error) = pin_fn(pins).await else {
            held.found = found;
            return held;
        };
        tracing::debug!(%error, "kv supply: cached pages the shard could not pin");
        let pin = held.pin.take().expect("held just above");
        crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
            kv.put_down(pin);
            if let Some(gone) = not_resident(&error) {
                kv.on_vm_evicted_pages(&[gone]);
            }
        });
        refused = found;
    }
}

/// Maps in the sealed pages holding a keyed pass's first rows, short of its
/// last row's page, which is read out so always computed; or, where a media
/// run ends past them, the rows up to that end. Mapping freezes nothing: what the set has folded is what its passes state. A recurrent
/// state is folded through the checkpoint it resumes from, so it resumes no
/// further than the `folds` rows the pass folds.
/// Async variant of [`supply`] used on the live fire path: when adopting an RS
/// checkpoint whose droppable unpin was already flushed to a VM shard, runs
/// `scheduler::pin_vm` synchronously BEFORE mapping KV pages, rolling back cleanly
/// to a full prefill if the shard evicted the record before the pin landed.
#[allow(clippy::too_many_arguments)]
pub(super) async fn supply_async(
    engine: usize,
    stores: &crate::store::registry::Stores,
    ws: crate::store::kv::page_table::WorkingSetId,
    full: &crate::engine::FireRequest,
    named: &Rows,
    slots: &[crate::store::kv::hash::Hash256],
    attach: Attach,
    folds: u64,
    page_size: u32,
    held: Option<&Found>,
) -> Supplied {
    supply_async_with_pin(
        stores,
        ws,
        full,
        named,
        slots,
        attach,
        folds,
        page_size,
        held,
        |pin_ops| async move { crate::scheduler::pin_vm(engine, pin_ops).await },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn supply_async_with_pin<F, Fut>(
    stores: &crate::store::registry::Stores,
    ws: crate::store::kv::page_table::WorkingSetId,
    full: &crate::engine::FireRequest,
    named: &Rows,
    slots: &[crate::store::kv::hash::Hash256],
    attach: Attach,
    folds: u64,
    page_size: u32,
    cached: Option<&Found>,
    pin_fn: F,
) -> Supplied
where
    F: FnOnce(Vec<::engine::wire::ShardMutation>) -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<()>>,
{
    if !matches!(attach, Attach::Checkpoint(_)) {
        return supply(
            stores, ws, full, named, slots, attach, folds, page_size, cached,
        );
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
    // What is mapped in ends inside no picture: the pass starts there.
    let whole =
        |pages: u64| (held + named.whole(held, (pages * page).saturating_sub(held), page)) / page;
    let limit = whole((held + rows - 1) / page);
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
        let found = match cached {
            Some(Found { run, end: None }) => (
                Found {
                    run: run.clone(),
                    end: None,
                },
                Vec::new(),
            ),
            Some(end) => (Found::default(), vec![end.clone()]),
            None => Lookup {
                held,
                named,
                slots,
                keys: &keys,
                page,
                folds,
            }
            .cached(kv, true, true),
        };
        let clean = held.is_multiple_of(page) && kv.mapped_len(ws)? == held / page;
        Ok::<_, crate::store::kv::KvStoreError>(Some((found, keys, clean)))
    });
    let ((mut whole_run, ends), keys, clean) = match looked {
        Ok(Some(found)) => found,
        Ok(None) => return Supplied::default(),
        Err(error) => {
            tracing::warn!(%error, "kv supply: the lookup failed; the pass computes all it writes");
            return Supplied::default();
        }
    };
    let mut mapped_rows = 0u64;
    let ended = ends.first().and_then(|found| found.end).unwrap_or(0);
    let found_rows = ended.max((whole_run.run.len() as u64).min(limit) * page);
    if clean && held == 0 {
        whole_run.run.truncate(limit as usize);
        let lookup = Lookup {
            held,
            named,
            slots,
            keys: &keys,
            page,
            folds,
        };
        mapped_rows =
            resume_async_with_pin(stores, ws, rs, &lookup, (whole_run, ends), pin_fn).await;
        if mapped_rows > 0 {
            let logged = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
                kv.log_rows(ws, 0, &named.cut(0, mapped_rows as usize))
            });
            if let Err(error) = logged {
                tracing::debug!(%error, "kv supply: logging what was mapped in");
            }
        }
    }
    let total = held + rows;
    let found = found_rows;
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

/// The page a shard no longer has, where that is why it refused.
fn not_resident(error: &anyhow::Error) -> Option<u32> {
    error
        .chain()
        .find_map(|cause| match cause.downcast_ref::<::engine::Error>() {
            Some(&::engine::Error::NotResident { id, .. }) => Some(id),
            _ => None,
        })
}

async fn resume_async_with_pin<F, Fut>(
    stores: &crate::store::registry::Stores,
    ws: crate::store::kv::page_table::WorkingSetId,
    rs: crate::store::rs::RsWorkingSetId,
    lookup: &Lookup<'_>,
    cached: (Found, Vec<Found>),
    pin_fn: F,
) -> u64
where
    F: FnOnce(Vec<::engine::wire::ShardMutation>) -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<()>>,
{
    let adopted = {
        let mut store = stores.rs.lock().unwrap();
        let found = lookup.furthest(cached, Some(&|key| store.has_checkpoint(key)));
        lookup
            .key_of(&found)
            .and_then(|key| match store.adopt_checkpoint_checked(rs, &key) {
                Ok((true, pin_ops)) => Some((found, pin_ops)),
                _ => None,
            })
    };
    let Some((found, pin_ops)) = adopted else {
        return 0;
    };
    if !pin_ops.is_empty()
        && let Err(error) = pin_fn(pin_ops.clone()).await
    {
        let evicted = not_resident(&error).is_some();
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
    let pages = found.run.len() as u64;
    let rows = found.end.unwrap_or(pages * lookup.page);
    let mapped = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
        let mapped = match found.end {
            Some(end) => kv.attach_run_end(ws, &found.run, end)?,
            None => kv.attach_run(ws, &found.run, pages, |pages| pages)? == pages,
        };
        if mapped {
            kv.freeze(ws, rows)?;
        }
        Ok::<_, crate::store::kv::KvStoreError>(mapped)
    });
    match mapped {
        Ok(true) => rows,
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

#[allow(clippy::too_many_arguments)]
pub(super) fn supply(
    stores: &crate::store::registry::Stores,
    ws: crate::store::kv::page_table::WorkingSetId,
    full: &crate::engine::FireRequest,
    named: &Rows,
    slots: &[crate::store::kv::hash::Hash256],
    attach: Attach,
    folds: u64,
    page_size: u32,
    cached: Option<&Found>,
) -> Supplied {
    use std::sync::atomic::Ordering::Relaxed;
    let held = u64::from(full.lanes[0].kv.held);
    let rows = slots.len() as u64;
    let page = u64::from(page_size.max(1));
    // What is mapped in ends inside no picture: the pass starts there.
    let whole =
        |pages: u64| (held + named.whole(held, (pages * page).saturating_sub(held), page)) / page;
    let limit = whole((held + rows - 1) / page);
    let rows_of = |pages: u64| named.cut(0, ((pages * page) - held) as usize);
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
        let found = match (attach, cached) {
            (Attach::No, _) => Found::default(),
            (_, Some(cached)) => cached.clone(),
            _ => {
                let lookup = Lookup {
                    held,
                    named,
                    slots,
                    keys: &keys,
                    page,
                    folds,
                };
                lookup.furthest(lookup.cached(kv, true, false), None)
            }
        };
        let clean = held.is_multiple_of(page) && kv.mapped_len(ws)? == held / page;
        if let Some(end) = found.end
            && matches!(attach, Attach::Kv)
            && clean
            && kv.keeps()
            && kv.attach_run_end(ws, &found.run, end)?
        {
            kv.log_rows(ws, held, &named.cut(0, end as usize))?;
            return Ok(Some((found, keys, end, clean)));
        }
        // Not mapped up to that end, whole pages are.
        let run = &found.run[..found.run.len() - usize::from(found.end.is_some())];
        let mapped = match attach {
            Attach::Kv if clean && kv.keeps() => {
                let mapped = kv.attach_run(ws, run, limit, whole)?;
                kv.log_rows(ws, held, &rows_of(held / page + mapped))?;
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
        Ok::<_, crate::store::kv::KvStoreError>(Some((found, keys, mapped * page, clean)))
    });
    let (found, keys, mut mapped_rows, clean) = match looked {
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
        let mapped = resume(
            stores,
            ws,
            rs,
            &keys,
            found.run.len().min((limit.min(folds / page)) as usize),
            page_size,
        );
        mapped_rows = mapped * page;
        if mapped > 0 {
            let logged = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
                kv.log_rows(ws, 0, &rows_of(mapped))
            });
            if let Err(error) = logged {
                tracing::debug!(%error, "kv supply: logging what was mapped in");
            }
        }
    }
    let total = held + rows;
    // As far as it could map: whole pages short of the last row's, or the
    // end of a media run.
    let found = (found.end).unwrap_or((found.run.len() as u64).min(limit) * page);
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

/// Takes room for what a keyed pass is about to map in and was set aside
/// without any, on an engine whose shards keep their own tiers: asked of the
/// planner as any fire's is, nothing held while it waits. The run is held
/// from then until it is mapped ([`hold_cached`] pins it on the shard).
/// `None` where nothing of it is set aside.
#[allow(clippy::too_many_arguments)]
pub(super) async fn take_up<C: FireContext>(
    ctx: &mut C,
    stores: &crate::store::registry::Stores,
    ws: &KvWorkingSet,
    full: &crate::engine::FireRequest,
    named: &Rows,
    slots: &[crate::store::kv::hash::Hash256],
    attach: Attach,
    folds: u64,
    pipeline_id: uuid::Uuid,
) -> Result<Option<Promoted>, String> {
    let held = u64::from(full.lanes[0].kv.held);
    if slots.is_empty() || (held != 0 && matches!(attach, Attach::Checkpoint(_))) {
        return Ok(None);
    }
    let keys = if held == 0 {
        crate::store::kv::KvStore::fresh_page_keys(slots, stores.kv_page_size)
    } else {
        let keys = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
            kv.page_keys(ws.id, held, slots, stores.kv_page_size)
        });
        match keys.map_err(|error| error.to_string())? {
            Some(keys) => keys,
            None => return Ok(None),
        }
    };
    let locked = |f: &mut dyn FnMut(&mut crate::store::kv::KvStore)| {
        crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| f(kv));
    };
    let lookup = Lookup {
        held,
        named,
        slots,
        keys: &keys,
        page: u64::from(stores.kv_page_size.max(1)),
        folds,
    };
    let (mut cached, mut below) = (Default::default(), 0);
    locked(&mut |kv| cached = lookup.cached(kv, false, matches!(attach, Attach::Checkpoint(_))));
    let mut rs = Default::default();
    let mut state = None;
    let run = if matches!(attach, Attach::Checkpoint(_)) {
        let store = stores.rs.lock().unwrap();
        let found = lookup.furthest(cached, Some(&|key| store.keeps_checkpoint(key)));
        state = lookup.key_of(&found);
        rs = state.map_or_else(Default::default, |key| store.aside_units(&key));
        found.run
    } else {
        lookup.furthest(cached, None).run
    };
    locked(&mut |kv| below = kv.below_device(&run));
    let demand = crate::planner::Demand {
        kv_pages: u32::try_from(below).unwrap_or(u32::MAX),
        rs,
    };
    if run.is_empty() || demand.is_zero() {
        return Ok(None);
    }
    let granted = acquire_grant(ctx, pipeline_id, demand, || Ok(vec![demand])).await?;
    let Some(mut grant) = granted else {
        return Ok(None);
    };
    let Ok(lease) = ws.fire_lease() else {
        return Ok(None);
    };
    let mut taken = Ok(None);
    locked(&mut |kv| taken = kv.take_up(&run, grant.lend_kv()));
    let Some(pin) = taken.map_err(|error| error.to_string())? else {
        return Ok(None);
    };
    let promoted = Promoted {
        pages: below as u64,
        stores: stores.clone(),
        pin: Some(pin),
        _lease: lease,
    };
    if let Some(key) = state {
        let mut store = stores.rs.lock().unwrap();
        if !store.take_up(&key, grant.lend_rs()) {
            return Ok(None);
        }
    }
    Ok(Some(promoted))
}

/// Runs under a fire lease, so its own process is not suspended under it; the
/// run stays held until mapped in.
pub(super) async fn promote<C: FireContext>(
    ctx: &mut C,
    stores: &crate::store::registry::Stores,
    ws: &KvWorkingSet,
    full: &crate::engine::FireRequest,
    named: &Rows,
    slots: &[crate::store::kv::hash::Hash256],
    pipeline_id: uuid::Uuid,
) -> Result<Option<Promoted>, String> {
    let (engine, page_size) = (ws.engine, stores.kv_page_size);
    let held = u64::from(full.lanes[0].kv.held);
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
        let lookup = Lookup {
            held,
            named,
            slots,
            keys: &keys,
            page: u64::from(page_size.max(1)),
            folds: u64::MAX,
        };
        let run = lookup.furthest(lookup.cached(kv, false, false), None).run;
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
                kv.put_down(pin);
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
        let mapped = kv.attach_run(ws, &run, pages, |pages| pages)?;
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
