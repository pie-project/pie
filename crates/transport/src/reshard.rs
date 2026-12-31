//! Shard ↔ Pool asymmetric KV & hybrid-state resharding over live TCP or
//! 1-sided NIXL RDMA (`transport::tcp` + `state::reshard::plan`, Rev 7 §4.1).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use state::reshard::{ReshardPlan, plan};
use state::shard_layout::{ElementEncoding, LayerKind, LayerLayout, PageAxisOrder, ShardLayout};

use crate::tcp::{Key, Pages};

/// Pluggable 1-sided RDMA byte-range data mover between a Shard's host/device
/// buffer and a Pool's registered pinned-DRAM slab.
///
/// Production builds with `--features nixl` supply `NixlByteMover`; tests can
/// supply an in-process raw-memory mover against a real `Pool` RDMA slab.
pub trait RdmaByteMover: Send + Sync {
    /// Issues a blocking 1-sided RDMA `WRITE` of `local_bytes` into the remote
    /// Pool's registered DRAM slab at `remote_addr`.
    fn rdma_write(
        &self,
        remote_metadata: &[u8],
        local_bytes: &[u8],
        remote_addr: u64,
    ) -> Result<(), String>;

    /// Issues a blocking 1-sided RDMA `READ` from the remote Pool's registered
    /// DRAM slab at `remote_addr` into `local_dst`.
    fn rdma_read(
        &self,
        remote_metadata: &[u8],
        remote_addr: u64,
        local_dst: &mut [u8],
    ) -> Result<(), String>;
}

/// Returns the process-wide NIXL RDMA mover when built with `--features nixl`
/// and UCX/NIXL initializes cleanly; `None` otherwise.
#[must_use]
pub fn default_rdma_mover() -> Option<&'static dyn RdmaByteMover> {
    #[cfg(feature = "nixl")]
    {
        crate::backends::nixl::NixlByteMover::global().map(|m| m as &'static dyn RdmaByteMover)
    }
    #[cfg(not(feature = "nixl"))]
    {
        None
    }
}

/// Coalesces consecutive page offsets inside a Pool RDMA slab into minimal
/// `(local_byte_offset, remote_byte_offset, byte_len)` transfer runs.
fn coalesce_rdma_runs(offsets: &[u64], page_bytes: usize) -> Vec<(usize, u64, usize)> {
    let mut runs: Vec<(usize, u64, usize)> = Vec::new();
    if page_bytes == 0 {
        return runs;
    }
    let pb = page_bytes as u64;
    for (idx, &remote_off) in offsets.iter().enumerate() {
        let local_off = idx * page_bytes;
        if let Some((_, prev_remote, prev_len)) = runs.last_mut()
            && prev_remote.checked_add(*prev_len as u64) == Some(remote_off)
        {
            *prev_len += page_bytes;
        } else {
            runs.push((local_off, remote_off, page_bytes));
        }
        let _ = pb;
    }
    runs
}

/// Derives the content-addressed pool key for `(logical_page_key, shard_id)`.
#[must_use]
pub fn shard_page_key(logical_key: Key, shard_id: u32) -> Key {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"pie-shard-page-v1");
    hasher.update(&logical_key);
    hasher.update(&shard_id.to_le_bytes());
    *hasher.finalize().as_bytes()
}

/// The key the record of a run of pages lies under, beside them: what a
/// sequence holds beyond its pages (a recurrent state, a window's rows) where
/// the run ends, named for its last page. `None` for no pages.
#[must_use]
pub fn record_key(logical_keys: &[Key]) -> Option<Key> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"pie-run-record-v1");
    hasher.update(logical_keys.last()?);
    Some(*hasher.finalize().as_bytes())
}

/// `pieces` as one run of bytes, each piece's length ahead of them all.
#[must_use]
pub fn packed(pieces: &[Vec<u8>]) -> Vec<u8> {
    let lengths = pieces.iter().map(|piece| piece.len() as u64);
    (std::iter::once(pieces.len() as u64).chain(lengths))
        .flat_map(u64::to_le_bytes)
        .chain(pieces.iter().flatten().copied())
        .collect()
}

/// The pieces [`packed`] made `bytes` of; `None` where it did not.
#[must_use]
pub fn unpacked(bytes: &[u8]) -> Option<Vec<Vec<u8>>> {
    fn count(bytes: &mut &[u8]) -> Option<usize> {
        let (head, rest) = bytes.split_first_chunk::<8>()?;
        *bytes = rest;
        usize::try_from(u64::from_le_bytes(*head)).ok()
    }
    let mut rest = bytes;
    let pieces = count(&mut rest)?;
    if pieces > rest.len() / 8 {
        return None;
    }
    let lengths: Vec<usize> = (0..pieces)
        .map(|_| count(&mut rest))
        .collect::<Option<_>>()?;
    let made = (lengths.into_iter())
        .map(|length| {
            let (piece, after) = rest.split_at_checked(length)?;
            rest = after;
            Some(piece.to_vec())
        })
        .collect::<Option<Vec<_>>>()?;
    rest.is_empty().then_some(made)
}

/// Byte width of one `(head, token)` vector row for `layer`.
#[must_use]
pub fn token_head_vec_bytes(layer: &LayerLayout) -> usize {
    match layer.encoding {
        ElementEncoding::Dense { dtype_bits } => {
            (u64::from(layer.head_dim) * u64::from(dtype_bits)).div_ceil(8) as usize
        }
        ElementEncoding::BlockScaled(fmt) => fmt.row_bytes() as usize,
    }
}

/// Byte size of one layer's contribution to one page on its owning shard.
#[must_use]
pub fn layer_page_bytes(page_tokens: u32, layer: &LayerLayout) -> usize {
    match layer.kind {
        LayerKind::Recurrent { state_bytes } => state_bytes as usize,
        LayerKind::FullKv | LayerKind::WindowedKv { .. } | LayerKind::Latent { .. } => {
            let planes = layer.planes as usize;
            let heads = layer.heads.local_heads() as usize;
            let tokens = page_tokens as usize;
            planes * heads * tokens * token_head_vec_bytes(layer)
        }
    }
}

/// `(layer_id -> (byte_offset, LayerLayout), total_page_bytes)` for one shard.
pub type ShardOffsetTable = (BTreeMap<u32, (usize, LayerLayout)>, usize);

/// Deterministic layer byte offsets inside a single shard page (ordered by `layer.layer`).
#[must_use]
pub fn shard_layer_offsets(layout: &ShardLayout) -> ShardOffsetTable {
    let mut sorted = layout.layers.clone();
    sorted.sort_by_key(|l| l.layer);
    let mut offsets = BTreeMap::new();
    let mut cursor = 0usize;
    for layer in sorted {
        let len = layer_page_bytes(layout.page_tokens, &layer);
        offsets.insert(layer.layer, (cursor, layer));
        cursor += len;
    }
    (offsets, cursor)
}

/// Pushes one source shard's KV/hybrid pages to a running TCP `pie-pool`.
///
/// Stores the serialized [`ShardLayout`] inside `Pages.meta` so destination
/// shards can validate exact layout compatibility before applying `reshard::plan`.
pub async fn push_shard_to_pool_tcp(
    pool_addr: &str,
    layout: &ShardLayout,
    logical_keys: &[Key],
    data: Vec<u8>,
) -> Result<(), String> {
    let (_, expected_page_bytes) = shard_layer_offsets(layout);
    let expected_total = expected_page_bytes * logical_keys.len();
    if data.len() != expected_total {
        return Err(format!(
            "shard {} payload length {} != expected {} ({} pages × {} B)",
            layout.shard_id,
            data.len(),
            expected_total,
            logical_keys.len(),
            expected_page_bytes
        ));
    }
    let meta = serde_json::to_vec(layout).map_err(|e| format!("encode shard layout: {e}"))?;
    let shard_keys: Vec<Key> = logical_keys
        .iter()
        .map(|k| shard_page_key(*k, layout.shard_id))
        .collect();
    let pages = Pages {
        data,
        count: logical_keys.len(),
        meta,
        slots: Vec::new(),
    };
    crate::tcp::put(pool_addr, &shard_keys, 0, &pages).await
}

/// Executes an asymmetric `Shard -> Pool -> Shard` reshard transfer over live TCP.
pub async fn fetch_resharded_from_pool_tcp(
    pool_addr: &str,
    src_layouts: &[ShardLayout],
    dst_layouts: &[ShardLayout],
    logical_keys: &[Key],
) -> Result<(ReshardPlan, BTreeMap<u32, Vec<u8>>, u64), String> {
    let reshard_plan = plan(src_layouts, dst_layouts).map_err(|e| e.to_string())?;

    let mut needed_src_shards: BTreeSet<u32> = BTreeSet::new();
    for op in &reshard_plan.ops {
        needed_src_shards.insert(op.src_shard);
    }
    for op in &reshard_plan.hybrid_ops {
        needed_src_shards.insert(op.src_shard);
    }

    let src_map: HashMap<u32, &ShardLayout> = src_layouts.iter().map(|s| (s.shard_id, s)).collect();
    let mut fetched_src: HashMap<u32, Pages> = HashMap::new();
    let mut fetched_bytes = 0u64;
    for src_id in needed_src_shards {
        let shard_keys: Vec<Key> = logical_keys
            .iter()
            .map(|k| shard_page_key(*k, src_id))
            .collect();
        let pages = crate::tcp::fetch(pool_addr, &shard_keys, 0).await?;
        fetched_bytes = fetched_bytes.saturating_add(pages.data.len() as u64);
        let wire_layout: ShardLayout = serde_json::from_slice(&pages.meta)
            .map_err(|e| format!("decode pool meta for shard {src_id}: {e}"))?;
        let expected = src_map
            .get(&src_id)
            .ok_or_else(|| format!("missing source layout {src_id}"))?;
        if wire_layout != **expected {
            return Err(format!("pool layout mismatch for source shard {src_id}"));
        }
        fetched_src.insert(src_id, pages);
    }

    let dst_buffers = apply_reshard_plan(
        &reshard_plan,
        src_layouts,
        dst_layouts,
        &fetched_src,
        logical_keys.len(),
    );
    Ok((reshard_plan, dst_buffers, fetched_bytes))
}

/// Pushes one source shard's KV/hybrid pages directly into a Pool's pinned-DRAM
/// slab via 1-sided RDMA `WRITE` (`PIER` reserve → RDMA `WRITE` → `PIER` commit).
/// Zero KV payload bytes traverse TCP.
pub async fn push_shard_to_pool_rdma(
    pool_addr: &str,
    layout: &ShardLayout,
    logical_keys: &[Key],
    data: &[u8],
    mover: &dyn RdmaByteMover,
) -> Result<u64, String> {
    let (_, expected_page_bytes) = shard_layer_offsets(layout);
    let expected_total = expected_page_bytes * logical_keys.len();
    if data.len() != expected_total {
        return Err(format!(
            "shard {} payload length {} != expected {} ({} pages × {} B)",
            layout.shard_id,
            data.len(),
            expected_total,
            logical_keys.len(),
            expected_page_bytes
        ));
    }
    let meta = serde_json::to_vec(layout).map_err(|e| format!("encode shard layout: {e}"))?;
    let shard_keys: Vec<Key> = logical_keys
        .iter()
        .map(|k| shard_page_key(*k, layout.shard_id))
        .collect();
    let res =
        crate::tcp::rdma_reserve_put(pool_addr, &shard_keys, 0, expected_page_bytes as u64).await?;
    if res.offsets.len() != logical_keys.len() {
        return Err(format!(
            "pool RDMA reservation returned {} offsets for {} pages",
            res.offsets.len(),
            logical_keys.len()
        ));
    }
    for (local_off, remote_off, len) in coalesce_rdma_runs(&res.offsets, expected_page_bytes) {
        let remote_addr = res
            .base_addr
            .checked_add(remote_off)
            .ok_or_else(|| "pool RDMA remote address overflow".to_string())?;
        mover.rdma_write(
            &res.agent_metadata,
            &data[local_off..local_off + len],
            remote_addr,
        )?;
    }
    crate::tcp::rdma_commit_put(pool_addr, res.reservation_id, meta, Vec::new()).await?;
    Ok(data.len() as u64)
}

/// Executes an asymmetric `Shard -> Pool -> Shard` reshard transfer using 1-sided
/// RDMA `READ` from the Pool's pinned-DRAM slab (`PIER` locate → RDMA `READ` →
/// `PIER` release → local layout reshard). Zero KV payload bytes traverse TCP.
pub async fn fetch_resharded_from_pool_rdma(
    pool_addr: &str,
    src_layouts: &[ShardLayout],
    dst_layouts: &[ShardLayout],
    logical_keys: &[Key],
    mover: &dyn RdmaByteMover,
) -> Result<(ReshardPlan, BTreeMap<u32, Vec<u8>>, u64), String> {
    let reshard_plan = plan(src_layouts, dst_layouts).map_err(|e| e.to_string())?;

    let mut needed_src_shards: BTreeSet<u32> = BTreeSet::new();
    for op in &reshard_plan.ops {
        needed_src_shards.insert(op.src_shard);
    }
    for op in &reshard_plan.hybrid_ops {
        needed_src_shards.insert(op.src_shard);
    }

    let src_map: HashMap<u32, &ShardLayout> = src_layouts.iter().map(|s| (s.shard_id, s)).collect();
    let mut fetched_src: HashMap<u32, Pages> = HashMap::new();
    let mut fetched_bytes = 0u64;

    for src_id in needed_src_shards {
        let shard_keys: Vec<Key> = logical_keys
            .iter()
            .map(|k| shard_page_key(*k, src_id))
            .collect();
        let lease = crate::tcp::rdma_locate_get(pool_addr, &shard_keys, 0).await?;
        let read_res: Result<Pages, String> = (|| {
            let wire_layout: ShardLayout = serde_json::from_slice(&lease.meta)
                .map_err(|e| format!("decode pool meta for shard {src_id}: {e}"))?;
            let expected = src_map
                .get(&src_id)
                .ok_or_else(|| format!("missing source layout {src_id}"))?;
            if wire_layout != **expected {
                return Err(format!("pool layout mismatch for source shard {src_id}"));
            }
            if lease.offsets.len() != logical_keys.len() {
                return Err(format!(
                    "pool RDMA read lease returned {} offsets for {} pages",
                    lease.offsets.len(),
                    logical_keys.len()
                ));
            }
            let page_bytes = lease.page_bytes as usize;
            let mut data = vec![0u8; page_bytes * logical_keys.len()];
            for (local_off, remote_off, len) in coalesce_rdma_runs(&lease.offsets, page_bytes) {
                let remote_addr = lease
                    .base_addr
                    .checked_add(remote_off)
                    .ok_or_else(|| "pool RDMA read address overflow".to_string())?;
                mover.rdma_read(
                    &lease.agent_metadata,
                    remote_addr,
                    &mut data[local_off..local_off + len],
                )?;
            }
            Ok(Pages {
                data,
                count: logical_keys.len(),
                meta: lease.meta,
                slots: lease.slots,
            })
        })();
        let _ = crate::tcp::rdma_release_get(pool_addr, lease.lease_id).await;
        let pages = read_res?;
        fetched_bytes = fetched_bytes.saturating_add(pages.data.len() as u64);
        fetched_src.insert(src_id, pages);
    }

    let dst_buffers = apply_reshard_plan(
        &reshard_plan,
        src_layouts,
        dst_layouts,
        &fetched_src,
        logical_keys.len(),
    );
    Ok((reshard_plan, dst_buffers, fetched_bytes))
}

/// Pushes one shard's pages to a Pool, preferring 1-sided RDMA when `mover` is
/// supplied and the Pool exposes an RDMA slab, falling back cleanly to TCP.
pub async fn push_shard_to_pool(
    pool_addr: &str,
    layout: &ShardLayout,
    logical_keys: &[Key],
    data: Vec<u8>,
    mover: Option<&dyn RdmaByteMover>,
) -> Result<(u64, bool), String> {
    if let Some(mover) = mover
        && crate::tcp::rdma_info(pool_addr).await.is_ok()
    {
        let bytes = push_shard_to_pool_rdma(pool_addr, layout, logical_keys, &data, mover).await?;
        return Ok((bytes, true));
    }
    let bytes = data.len() as u64;
    push_shard_to_pool_tcp(pool_addr, layout, logical_keys, data).await?;
    Ok((bytes, false))
}

/// Fetches resharded pages from a Pool, preferring 1-sided RDMA when `mover` is
/// supplied and the Pool exposes an RDMA slab, falling back cleanly to TCP.
pub async fn fetch_resharded_from_pool(
    pool_addr: &str,
    src_layouts: &[ShardLayout],
    dst_layouts: &[ShardLayout],
    logical_keys: &[Key],
    mover: Option<&dyn RdmaByteMover>,
) -> Result<(ReshardPlan, BTreeMap<u32, Vec<u8>>, u64, bool), String> {
    if let Some(mover) = mover
        && crate::tcp::rdma_info(pool_addr).await.is_ok()
    {
        let (p, bufs, bytes) = fetch_resharded_from_pool_rdma(
            pool_addr,
            src_layouts,
            dst_layouts,
            logical_keys,
            mover,
        )
        .await?;
        return Ok((p, bufs, bytes, true));
    }
    let (p, bufs, bytes) =
        fetch_resharded_from_pool_tcp(pool_addr, src_layouts, dst_layouts, logical_keys).await?;
    Ok((p, bufs, bytes, false))
}

fn apply_reshard_plan(
    reshard_plan: &ReshardPlan,
    src_layouts: &[ShardLayout],
    dst_layouts: &[ShardLayout],
    fetched_src: &HashMap<u32, Pages>,
    num_pages: usize,
) -> BTreeMap<u32, Vec<u8>> {
    let src_offsets: HashMap<u32, ShardOffsetTable> = src_layouts
        .iter()
        .map(|s| (s.shard_id, shard_layer_offsets(s)))
        .collect();
    let dst_offsets: HashMap<u32, ShardOffsetTable> = dst_layouts
        .iter()
        .map(|d| (d.shard_id, shard_layer_offsets(d)))
        .collect();

    let mut dst_buffers: BTreeMap<u32, Vec<u8>> = dst_layouts
        .iter()
        .map(|d| {
            let page_bytes = dst_offsets[&d.shard_id].1;
            (d.shard_id, vec![0u8; page_bytes * num_pages])
        })
        .collect();

    let Some(first_dst) = dst_layouts.first() else {
        return dst_buffers;
    };
    let page_tokens = first_dst.page_tokens as usize;

    for op in &reshard_plan.ops {
        let src_pages = &fetched_src[&op.src_shard];
        let (src_layer_map, src_page_bytes) = &src_offsets[&op.src_shard];
        let (dst_layer_map, dst_page_bytes) = &dst_offsets[&op.dst_shard];
        let (src_off, src_layer) = &src_layer_map[&op.layer];
        let (dst_off, dst_layer) = &dst_layer_map[&op.layer];
        let dst_buf = dst_buffers.get_mut(&op.dst_shard).unwrap();

        let planes = dst_layer.planes as usize;
        let vec_bytes = token_head_vec_bytes(dst_layer);
        let src_heads = src_layer.heads.local_heads() as usize;
        let dst_heads = dst_layer.heads.local_heads() as usize;
        let copy_heads = op.head_count as usize;
        let src_h0 = op.src_head_offset as usize;
        let dst_h0 = op.dst_head_offset as usize;

        for page_idx in 0..num_pages {
            let src_page = &src_pages.data[page_idx * src_page_bytes..][..*src_page_bytes];
            let dst_page = &mut dst_buf[page_idx * dst_page_bytes..][..*dst_page_bytes];
            let src_slab = &src_page[*src_off..];
            let dst_slab = &mut dst_page[*dst_off..];

            copy_kv_layer_planes(
                src_slab,
                dst_slab,
                planes,
                page_tokens,
                vec_bytes,
                src_heads,
                dst_heads,
                src_h0,
                dst_h0,
                copy_heads,
                src_layer.axis_order,
                dst_layer.axis_order,
            );
        }
    }

    for op in &reshard_plan.hybrid_ops {
        let src_pages = &fetched_src[&op.src_shard];
        let (src_layer_map, src_page_bytes) = &src_offsets[&op.src_shard];
        let (dst_layer_map, dst_page_bytes) = &dst_offsets[&op.dst_shard];
        let (src_off, _) = &src_layer_map[&op.layer];
        let (dst_off, _) = &dst_layer_map[&op.layer];
        let dst_buf = dst_buffers.get_mut(&op.dst_shard).unwrap();
        let len = op.state_bytes as usize;
        for page_idx in 0..num_pages {
            let src_page = &src_pages.data[page_idx * src_page_bytes..][..*src_page_bytes];
            let dst_page = &mut dst_buf[page_idx * dst_page_bytes..][..*dst_page_bytes];
            dst_page[*dst_off..*dst_off + len].copy_from_slice(&src_page[*src_off..*src_off + len]);
        }
    }

    dst_buffers
}

#[allow(clippy::too_many_arguments)]
fn copy_kv_layer_planes(
    src_slab: &[u8],
    dst_slab: &mut [u8],
    planes: usize,
    page_tokens: usize,
    vec_bytes: usize,
    src_heads: usize,
    dst_heads: usize,
    src_h0: usize,
    dst_h0: usize,
    copy_heads: usize,
    src_order: PageAxisOrder,
    dst_order: PageAxisOrder,
) {
    let src_plane_stride = src_heads * page_tokens * vec_bytes;
    let dst_plane_stride = dst_heads * page_tokens * vec_bytes;

    for plane in 0..planes {
        let sp = &src_slab[plane * src_plane_stride..][..src_plane_stride];
        let dp = &mut dst_slab[plane * dst_plane_stride..][..dst_plane_stride];
        match (src_order, dst_order) {
            (PageAxisOrder::Hnd, PageAxisOrder::Hnd) => {
                // Heads are the outer axis: `copy_heads` consecutive heads form one contiguous span.
                let head_stride = page_tokens * vec_bytes;
                let span = copy_heads * head_stride;
                let s_off = src_h0 * head_stride;
                let d_off = dst_h0 * head_stride;
                dp[d_off..d_off + span].copy_from_slice(&sp[s_off..s_off + span]);
            }
            (PageAxisOrder::Nhd, PageAxisOrder::Nhd)
                if src_heads == dst_heads
                    && src_h0 == 0
                    && dst_h0 == 0
                    && copy_heads == src_heads =>
            {
                dp.copy_from_slice(sp);
            }
            (PageAxisOrder::Nhd, PageAxisOrder::Nhd) => {
                let row_span = copy_heads * vec_bytes;
                for tok in 0..page_tokens {
                    let s_off = (tok * src_heads + src_h0) * vec_bytes;
                    let d_off = (tok * dst_heads + dst_h0) * vec_bytes;
                    dp[d_off..d_off + row_span].copy_from_slice(&sp[s_off..s_off + row_span]);
                }
            }
            _ => {
                for dh in 0..copy_heads {
                    let sh = src_h0 + dh;
                    let th = dst_h0 + dh;
                    for tok in 0..page_tokens {
                        let s_idx = match src_order {
                            PageAxisOrder::Hnd => (sh * page_tokens + tok) * vec_bytes,
                            PageAxisOrder::Nhd => (tok * src_heads + sh) * vec_bytes,
                        };
                        let d_idx = match dst_order {
                            PageAxisOrder::Hnd => (th * page_tokens + tok) * vec_bytes,
                            PageAxisOrder::Nhd => (tok * dst_heads + th) * vec_bytes,
                        };
                        dp[d_idx..d_idx + vec_bytes].copy_from_slice(&sp[s_idx..s_idx + vec_bytes]);
                    }
                }
            }
        }
    }
}

/// Shared single-thread background Tokio reactor for synchronous reshard I/O
/// wrappers, avoiding per-call runtime construction and OS thread churn.
fn shared_io_handle() -> Result<&'static tokio::runtime::Handle, String> {
    static HANDLE: std::sync::OnceLock<Result<tokio::runtime::Handle, String>> =
        std::sync::OnceLock::new();
    match HANDLE.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("pie-reshard-io".into())
            .spawn(move || {
                match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => {
                        let _ = tx.send(Ok(rt.handle().clone()));
                        rt.block_on(std::future::pending::<()>());
                    }
                    Err(e) => {
                        let _ = tx.send(Err(format!("build reshard tokio runtime: {e}")));
                    }
                }
            })
            .map_err(|e| format!("spawn reshard I/O thread: {e}"))?;
        rx.recv()
            .map_err(|_| "reshard I/O thread exited during startup".to_string())?
    }) {
        Ok(handle) => Ok(handle),
        Err(msg) => Err(msg.clone()),
    }
}

fn run_blocking<F, T>(fut: F) -> Result<T, String>
where
    F: std::future::Future<Output = Result<T, String>> + Send + 'static,
    T: Send + 'static,
{
    let handle = shared_io_handle()?;
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    handle.spawn(async move {
        let _ = tx.send(fut.await);
    });
    rx.recv()
        .map_err(|_| "reshard I/O task cancelled".to_string())?
}

/// Synchronous wrapper for [`push_shard_to_pool`] (auto NIXL RDMA with TCP
/// fallback) used inside shard `Backend::apply`.
pub fn push_shard_to_pool_sync(
    pool_addr: &str,
    layout: &ShardLayout,
    logical_keys: &[Key],
    data: Vec<u8>,
) -> Result<u64, String> {
    let pool_addr = pool_addr.to_string();
    let layout = layout.clone();
    let logical_keys = logical_keys.to_vec();
    let (bytes, _) = run_blocking(async move {
        push_shard_to_pool(
            &pool_addr,
            &layout,
            &logical_keys,
            data,
            default_rdma_mover(),
        )
        .await
    })?;
    Ok(bytes)
}

/// Synchronous wrapper for [`fetch_resharded_from_pool`] (auto NIXL RDMA with
/// TCP fallback) used inside shard `Backend::apply`.
pub fn fetch_resharded_from_pool_sync(
    pool_addr: &str,
    src_layouts: &[ShardLayout],
    dst_layout: &ShardLayout,
    logical_keys: &[Key],
) -> Result<(Vec<u8>, u64), String> {
    let pool_addr = pool_addr.to_string();
    let src_layouts = src_layouts.to_vec();
    let dst_layout = dst_layout.clone();
    let dst_id = dst_layout.shard_id;
    let logical_keys = logical_keys.to_vec();
    let (_, mut map, fetched_bytes, _) = run_blocking(async move {
        fetch_resharded_from_pool(
            &pool_addr,
            &src_layouts,
            &[dst_layout],
            &logical_keys,
            default_rdma_mover(),
        )
        .await
    })?;
    let buf = map
        .remove(&dst_id)
        .ok_or_else(|| format!("reshard plan produced no buffer for dst shard {dst_id}"))?;
    Ok((buf, fetched_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_pieces_come_back_as_they_were_or_not_at_all() {
        let pieces = vec![vec![1u8, 2, 3], Vec::new(), vec![4]];
        let whole = packed(&pieces);
        assert_eq!(unpacked(&whole), Some(pieces));
        assert_eq!(unpacked(&whole[..whole.len() - 1]), None);
        assert_eq!(unpacked(&[&whole[..], &[0]].concat()), None);
        assert_eq!(unpacked(&u64::MAX.to_le_bytes()), None);
    }

    #[tokio::test]
    async fn fetch_resharded_handles_empty_dst_layouts_without_panicking() {
        let src = ShardLayout {
            shard_id: 0,
            pp_stage: 0,
            tp_rank: 0,
            tp_size: 1,
            page_tokens: 16,
            layers: Vec::new(),
            hybrid_boundary: None,
        };
        let res = fetch_resharded_from_pool_tcp("127.0.0.1:1", &[src], &[], &[[1u8; 32]]).await;
        match res {
            Ok((plan, out, fetched)) => {
                assert!(plan.ops.is_empty());
                assert!(out.is_empty());
                assert_eq!(fetched, 0);
            }
            Err(e) => assert!(!e.is_empty(), "empty dst layouts returned clean error"),
        }
    }

    #[test]
    fn contiguous_fast_paths_match_reference_copy() {
        let planes = 2;
        let page_tokens = 4;
        let vec_bytes = 8;
        let src_heads = 4;
        let dst_heads = 2;
        let src_h0 = 1;
        let dst_h0 = 0;
        let copy_heads = 2;
        let src: Vec<u8> = (0..(planes * src_heads * page_tokens * vec_bytes))
            .map(|i| ((i * 37 + 11) & 0xFF) as u8)
            .collect();

        for order in [PageAxisOrder::Hnd, PageAxisOrder::Nhd] {
            let mut fast = vec![0u8; planes * dst_heads * page_tokens * vec_bytes];
            copy_kv_layer_planes(
                &src,
                &mut fast,
                planes,
                page_tokens,
                vec_bytes,
                src_heads,
                dst_heads,
                src_h0,
                dst_h0,
                copy_heads,
                order,
                order,
            );
            let mut reference = vec![0u8; fast.len()];
            let sp_stride = src_heads * page_tokens * vec_bytes;
            let dp_stride = dst_heads * page_tokens * vec_bytes;
            for plane in 0..planes {
                let sp = &src[plane * sp_stride..][..sp_stride];
                let dp = &mut reference[plane * dp_stride..][..dp_stride];
                for dh in 0..copy_heads {
                    for tok in 0..page_tokens {
                        let s_idx = match order {
                            PageAxisOrder::Hnd => ((src_h0 + dh) * page_tokens + tok) * vec_bytes,
                            PageAxisOrder::Nhd => (tok * src_heads + src_h0 + dh) * vec_bytes,
                        };
                        let d_idx = match order {
                            PageAxisOrder::Hnd => ((dst_h0 + dh) * page_tokens + tok) * vec_bytes,
                            PageAxisOrder::Nhd => (tok * dst_heads + dst_h0 + dh) * vec_bytes,
                        };
                        dp[d_idx..d_idx + vec_bytes].copy_from_slice(&sp[s_idx..s_idx + vec_bytes]);
                    }
                }
            }
            assert_eq!(fast, reference, "mismatch for {order:?}");
        }
    }
}
