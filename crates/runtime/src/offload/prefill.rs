//! A pass prefilled on another worker, its pages carried by a pool.
//!
//! Home: before a pass fires, if its uncached rows are many, a pool serves
//! the cluster and the cluster names a helper, the home sends the helper its
//! tokens. The helper's shards leave the pages they computed in the pool, and
//! the home's shards fetch them from it, laid out as their own: no page's
//! bytes pass a runtime. The pages are filed as a cache entry, and the pass
//! then runs as it always does: it finds those pages and maps them in. The
//! page holding the pass's last row is never one of them, so the home
//! computes it, epilogue and all.
//!
//! Helper: [`serve`] prefills with the built-in `prefill` program, which
//! leaves its pages sealed in this worker's cache, and exports them.
//!
//! Both workers hash under one model identity, so a page's key names the
//! same prefix on both.

use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use futures::future::BoxFuture;

use crate::store::kv::hash::{self, Hash256};
use crate::store::registry::{Stores, with_kv_lock};

/// The pages a helper prefilled and left in the pool: `count` from token
/// `start` (a page boundary).
#[derive(Debug, Clone)]
pub struct RemotePages {
    pub start: u64,
    pub page_tokens: u32,
    pub count: usize,
    /// How each of the helper's shards laid its part out.
    pub shard_layouts: Vec<state::ShardLayout>,
}

/// The worker a pass is offloaded to: the link layer's.
pub trait PrefillPeer: Send + Sync {
    /// Prefills on the peer, its pages from `from_page` on left in the pool
    /// at `pool`. The tokens are keyed under `domain`, the asking set's
    /// ([`crate::policy::share`]).
    fn prefill(
        &self,
        domain: Hash256,
        tokens: Vec<u32>,
        from_page: u32,
        pool: String,
    ) -> BoxFuture<'static, Result<RemotePages>>;
}

/// Tokens per kv page on this worker's engine, once one serves a model.
pub fn page_tokens() -> Option<u32> {
    crate::store::registry::try_get(0, 0).map(|stores| stores.kv_page_size)
}

/// A pass's pages `[first, limit)` (the page holding its last row is the
/// home's), of which those before `have` this worker holds; and the tokens
/// up to `limit`.
struct Pass {
    first: u64,
    limit: u64,
    have: u64,
    /// The asking set's domain, which its keys chain from.
    domain: Hash256,
    tokens: Vec<u32>,
    keys: Vec<Hash256>,
    token_hashes: Vec<Vec<Option<Hash256>>>,
}

impl Pass {
    fn at(&self, page: u64) -> usize {
        (page - self.first) as usize
    }
}

/// Before a keyed, single-lane pass of a set that shares, keyed under
/// `domain`, for what its rows reach that this worker holds nowhere: when
/// enough of it is left, a helper's prefill of it. Any failure leaves the
/// pass to run here.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn before_pass(
    pid: crate::inferlet::process::ProcessId,
    stores: &Stores,
    engine: usize,
    domain: Hash256,
    ws: crate::store::kv::page_table::WorkingSetId,
    held: u64,
    rows: &[u32],
    slots: &[Hash256],
) {
    let Some(min_tokens) = super::prefill_min_suffix_tokens() else {
        return;
    };
    let Some(pass) = plan(stores, domain, ws, held, rows, slots) else {
        return;
    };
    let page = u64::from(stores.kv_page_size);
    if (pass.limit - pass.have) * page < min_tokens as u64 {
        return;
    }
    let Some(pool) = super::pool_to_carry() else {
        return;
    };
    // Best first; one that cannot take the pass gives way to the next, and
    // when none can, it runs here.
    let mut last = None;
    for (executor, peer) in super::executors::candidates(pid).await {
        let started = crate::rt::wall::Instant::now();
        match take(pid, stores, engine, peer, &pass, &pool).await {
            Ok(pages) => {
                tracing::info!(
                    target: "pie::offload",
                    pages,
                    ms = started.elapsed().as_millis() as u64,
                    "a pass's pages were prefilled on the peer"
                );
                crate::policy::report(crate::policy::Event::Offloaded(
                    pid,
                    executor,
                    u32::try_from(pages).unwrap_or(u32::MAX) * stores.kv_page_size,
                ));
                return;
            }
            Err(error) => {
                tracing::debug!(target: "pie::offload", %error, "a peer could not prefill a pass");
                last = Some(error);
            }
        }
    }
    if let Some(error) = last {
        tracing::warn!(
            target: "pie::offload",
            %error,
            "no peer could prefill a pass; it runs here"
        );
        crate::policy::report(crate::policy::Event::OffloadFailed(
            pid,
            format!("{error:#}"),
        ));
    }
}

fn plan(
    stores: &Stores,
    domain: Hash256,
    ws: crate::store::kv::page_table::WorkingSetId,
    held: u64,
    rows: &[u32],
    slots: &[Hash256],
) -> Option<Pass> {
    let page = u64::from(stores.kv_page_size.max(1));
    if !held.is_multiple_of(page) || rows.is_empty() || slots.len() != rows.len() {
        return None;
    }
    let limit = (held + rows.len() as u64 - 1) / page;
    let first = held / page;
    if limit <= first {
        return None;
    }
    let fresh =
        (held == 0).then(|| crate::store::kv::KvStore::fresh_page_keys(slots, stores.kv_page_size));
    with_kv_lock(&stores.kv, "offload-plan", |kv| {
        let keys = match fresh {
            Some(keys) => keys,
            None => kv.page_keys(ws, held, slots, stores.kv_page_size).ok()??,
        };
        // The run is counted from token 0, as the keys are.
        let have = (kv.cached_run_any_tier(&keys).len() as u64).max(first);
        if have >= limit {
            return None;
        }
        // A peer is told a prompt by its tokens.
        let mut tokens = kv.logged_text(ws, held).ok()??;
        tokens.extend_from_slice(&rows[..(limit * page - held) as usize]);
        let local = |p: u64| ((p - first) * page) as usize;
        Some(Pass {
            first,
            limit,
            have,
            domain,
            tokens,
            keys: keys[first as usize..limit as usize].to_vec(),
            token_hashes: (first..limit)
                .map(|p| {
                    slots[local(p)..local(p + 1)]
                        .iter()
                        .map(|h| Some(*h))
                        .collect()
                })
                .collect(),
        })
    })
}

/// Has `peer` prefill the pass's pages into `pool` and brings them into this
/// worker's shards; how many.
async fn take(
    pid: crate::inferlet::process::ProcessId,
    stores: &Stores,
    engine: usize,
    peer: Arc<dyn PrefillPeer>,
    pass: &Pass,
    pool: &str,
) -> Result<usize> {
    let t0 = crate::rt::wall::Instant::now();
    let pages = peer
        .prefill(
            pass.domain,
            pass.tokens.clone(),
            u32::try_from(pass.have)?,
            pool.to_string(),
        )
        .await?;
    let t_rpc = t0.elapsed();
    let page = u64::from(stores.kv_page_size);
    let want = (pass.limit - pass.have) as usize;
    if pages.page_tokens != stores.kv_page_size || pages.start != pass.have * page {
        bail!(
            "the peer answered pages of {} tokens from {}; this worker asked for {} from {}",
            pages.page_tokens,
            pages.start,
            stores.kv_page_size,
            pass.have * page
        );
    }
    if pages.count != want {
        bail!("the peer prefilled {} pages of {want}", pages.count);
    }
    let have = pass.at(pass.have);
    import_from_pool(pid, stores, engine, pass, have, pool, &pages.shard_layouts).await?;
    tracing::info!(
        target: "pie::offload",
        role = "decode",
        pages = want,
        %pool,
        rpc_ms = t_rpc.as_millis() as u64,
        import_ms = (t0.elapsed() - t_rpc).as_millis() as u64,
        shard_data_plane_kv_bytes = super::shard_data_plane_kv_bytes(),
        "imported resharded KV pages directly from pool into shard(s)"
    );
    Ok(want)
}

/// Imports and reshards KV pages directly from a TCP `pie-pool` into
/// this worker's shard(s) via `ShardMutation::ImportKvFromPool` (zero KV bytes
/// routed through the Runtime process), and files them in `KvStore` as resident.
#[allow(clippy::too_many_arguments)]
async fn import_from_pool(
    pid: crate::inferlet::process::ProcessId,
    stores: &Stores,
    engine: usize,
    pass: &Pass,
    have: usize,
    pool_addr: &str,
    src_layouts: &[state::ShardLayout],
) -> Result<()> {
    let want = pass.keys.len().saturating_sub(have);
    let planner = crate::planner::planner().ok_or_else(|| anyhow!("no kv planner here"))?;
    let demand = crate::planner::Demand {
        kv_pages: u32::try_from(want)?,
        ..crate::planner::Demand::default()
    };
    let crate::planner::Acquired::Granted(mut grant) =
        planner.acquire(pid, pid, demand).await.map_err(|error| {
            anyhow::Error::new(error).context("reserving device pages for pool reshard import")
        })?
    else {
        bail!("the planner asked the pass to yield before its pool pages were imported");
    };
    let local: Vec<_> = grant.lend_kv().drain(..want).collect();
    drop(grant);
    let local_ids: Vec<u32> = local.iter().map(|page| page.0).collect();
    // Flush queued `VmTracker` `AllocPages` mutations to the shard's `VmPool` before
    // `ImportKvFromPool` translates `local_ids` to physical device pages.
    if let Err(error) = crate::scheduler::flush_vm(engine).await {
        with_kv_lock(&stores.kv, "offload-pool-import", |kv| {
            kv.release_device_reservation(local)
        });
        return Err(error);
    }
    let import_res = crate::scheduler::import_kv_from_pool(
        engine,
        pool_addr.to_string(),
        src_layouts.to_vec(),
        pass.keys[have..].to_vec(),
        local_ids,
    )
    .await;
    let transferred = match import_res {
        Ok(bytes) => bytes,
        Err(error) => {
            with_kv_lock(&stores.kv, "offload-pool-import", |kv| {
                kv.release_device_reservation(local)
            });
            return Err(error);
        }
    };
    super::record_shard_data_plane_kv(transferred);
    let filed = with_kv_lock(&stores.kv, "offload-pool-import", |kv| {
        kv.import_cached_at(
            &pass.keys[..have],
            pass.token_hashes[have..].to_vec(),
            pass.keys[have..].to_vec(),
            local
                .into_iter()
                .map(crate::store::kv::page_table::KvPageBacking::Resident)
                .collect(),
        )
    });
    if !filed {
        bail!("the prefix the pages extend went while they were imported from pool");
    }
    Ok(())
}

/// The key of each whole page of `tokens` from token 0, under `domain`.
fn page_keys(stores: &Stores, domain: &Hash256, tokens: &[u32]) -> Vec<Hash256> {
    let page = stores.kv_page_size.max(1) as usize;
    let whole = tokens.len() / page * page;
    hash::chain_slots(domain, None, 0, &tokens[..whole])
        .chunks_exact(page)
        .map(|page| hash::page_hash(&page.iter().map(|h| Some(*h)).collect::<Vec<_>>()))
        .collect()
}

/// Prefills `tokens`, keyed under the asker's `domain`, here, and leaves the
/// pages from `from_page` that the run fills completely in the pool at
/// `pool`.
pub async fn serve(
    domain: Hash256,
    tokens: Vec<u32>,
    from_page: u32,
    pool: String,
) -> Result<RemotePages> {
    let stores = crate::store::registry::try_get(0, 0)
        .ok_or_else(|| anyhow!("no engine serves a model here"))?;
    let engine = 0usize;
    let page = u64::from(stores.kv_page_size.max(1));
    let from = from_page as usize;
    let keys = page_keys(&stores, &domain, &tokens);
    let mut answer = RemotePages {
        start: u64::from(from_page) * page,
        page_tokens: stores.kv_page_size,
        count: keys.len().saturating_sub(from),
        shard_layouts: Vec::new(),
    };
    if answer.count == 0 {
        return Ok(answer);
    }
    let t0 = crate::rt::wall::Instant::now();
    let departure = run_prefill(domain, &tokens[..keys.len() * page as usize]).await?;
    // The program has exited; its working set's pages are kept as it is
    // released, which may land just after. Pages joining the cache and the
    // program's full departure (every set released) are the events: once
    // gone with the pages not all cached, they never will be.
    let cached_event = with_kv_lock(&stores.kv, "offload-serve", |kv| kv.cached());
    loop {
        let joined = cached_event.notified();
        let gone = crate::planner::DepartureWatch::next();
        let mut joined = std::pin::pin!(joined);
        let mut gone = std::pin::pin!(gone);
        joined.as_mut().enable();
        gone.as_mut().enable();
        let kept = with_kv_lock(&stores.kv, "offload-serve", |kv| {
            kv.cached_run_any_tier(&keys).len() == keys.len()
        });
        if kept {
            break;
        }
        if departure.gone() {
            bail!("the prefill's pages are not all cached here");
        }
        tokio::select! {
            () = &mut joined => {}
            () = &mut gone => {}
        }
    }
    let pinned = with_kv_lock(&stores.kv, "offload-pool-export", |kv| {
        let run = kv.cached_run_any_tier(&keys);
        (run.len() == keys.len())
            .then(|| kv.pin_resident(&run[from..]))
            .flatten()
    });
    let (pin, device_pages) =
        pinned.ok_or_else(|| anyhow!("prefilled pages are not resident for pool export"))?;
    let exported = async {
        crate::scheduler::flush_vm(engine).await?;
        crate::scheduler::export_kv_to_pool(
            engine,
            pool.clone(),
            keys[from..].to_vec(),
            device_pages.into_iter().map(|page| page.0).collect(),
        )
        .await
    }
    .await;
    with_kv_lock(&stores.kv, "offload-pool-export", |kv| {
        kv.release_reader(pin)
    });
    let (bytes, shard_layouts) = exported?;
    super::record_shard_data_plane_kv(bytes);
    tracing::info!(
        target: "pie::offload",
        role = "prefill",
        pages = answer.count,
        shards = shard_layouts.len(),
        %pool,
        ms = t0.elapsed().as_millis() as u64,
        shard_data_plane_kv_bytes = super::shard_data_plane_kv_bytes(),
        "exported KV pages directly from shard(s) to pool"
    );
    answer.shard_layouts = shard_layouts;
    Ok(answer)
}

/// The built-in program [`serve`] runs; no HTTP route serves it.
pub const PROGRAM: &str = "prefill";

/// Runs the built-in `prefill` program over `tokens`, its set keyed under
/// the asker's `domain` (whatever scope the program asks); answers a watch on
/// its full departure, taken while it runs.
async fn run_prefill(domain: Hash256, tokens: &[u32]) -> Result<crate::planner::DepartureWatch> {
    use crate::inferlet::program;
    let reference = program::ProgramRef::parse(PROGRAM)?;
    let name = program::resolve(None, &reference)
        .await
        .map_err(|why| anyhow!("the built-in `prefill` program: {why}"))?;
    program::load(&name).await?;
    let (tx, rx) = tokio::sync::oneshot::channel();
    let input = serde_json::json!({ "tokens": tokens }).to_string();
    let (_, departure) = crate::inferlet::process::spawn_watched(
        "pie".into(),
        name,
        input,
        Default::default(),
        None,
        false,
        Some(tx),
        None,
        crate::policy::Arrival {
            keys_under: Some(domain),
            ..Default::default()
        },
        Vec::new(),
    )?;
    rx.await
        .map_err(|_| anyhow!("the prefill program went away"))?
        .map_err(|why| anyhow!("the prefill program failed: {why}"))?;
    Ok(departure)
}
