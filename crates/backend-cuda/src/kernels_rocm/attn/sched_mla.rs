use crate::kernels_cuda::error::Error;

use crate::kernels_cuda::attn::plan::{Built, Device, Live, MlaPlanInfo};
use crate::kernels_cuda::attn::sched::{
    AlignedAllocator, CostHeap, Staging, at, cost_function, lengths, narrow, packed_causal_kv_end,
    spans,
};
use crate::kernels_cuda::jit::refuse;

pub const MAX_TOTAL_NUM_WORKS: usize = 16384;

#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    pub qo_indptr: &'a [i32],
    pub kv_indptr: &'a [i32],
    pub kv_len_arr: &'a [i32],
    pub total_num_rows: u32,
    pub batch_size: u32,
    pub live: Live,
    pub num_heads: u32,
    pub head_dim_o: u32,
    pub causal: bool,
}

#[derive(Clone, Debug, Default)]
struct ClusterWork {
    q_indptr: Vec<i32>,
    kv_indptr: Vec<i32>,
    partial_indptr: Vec<i32>,
    q_len: Vec<i32>,
    kv_len: Vec<i32>,
    q_start: Vec<i32>,
    kv_start: Vec<i32>,
    kv_end: Vec<i32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    pub cluster_size: u32,
    pub num_clusters: u32,
    pub cluster_tile_q: u32,
    pub kv_len_limit: u64,
    pub total_num_works: usize,
    pub partial_o_nnz: i64,
    pub q_indptr: Vec<i32>,
    pub kv_indptr: Vec<i32>,
    pub partial_indptr: Vec<i32>,
    pub q_len: Vec<i32>,
    pub kv_len: Vec<i32>,
    pub q_start: Vec<i32>,
    pub kv_start: Vec<i32>,
    pub kv_end: Vec<i32>,
    pub work_indptr: Vec<i32>,
    pub merge_packed_offset_start: Vec<i32>,
    pub merge_packed_offset_end: Vec<i32>,
    pub merge_partial_packed_offset_start: Vec<i32>,
    pub merge_partial_packed_offset_end: Vec<i32>,
    pub merge_partial_stride: Vec<i32>,
}

#[must_use]
pub fn kv_len_limit_step(x: u64) -> u64 {
    if x <= 8 {
        32
    } else if x <= 16 {
        64
    } else if x <= 32 {
        128
    } else if x <= 64 {
        192
    } else {
        x.div_ceil(256) * 256
    }
}

/// The kv chunk a split work item takes: the even share of the batch's
/// keys per cluster, in whole 32-key tiles (and no less than 256 past the
/// shortest batches, where the fold would cost more than the walk saves),
/// grown until the chunks fit the clusters in one round. Each chunk runs
/// on one cluster, so one more chunk than clusters doubles the step.
#[must_use]
fn kv_len_limit(tile_lens: &[u64], total: u64, num_clusters: u32) -> u64 {
    let even = total.div_ceil(u64::from(num_clusters)).max(1);
    let mut limit = if even <= 64 {
        kv_len_limit_step(even)
    } else {
        even.next_multiple_of(32).max(256)
    };
    let longest = tile_lens.iter().copied().max().unwrap_or(0);
    let works = |limit: u64| -> u64 { tile_lens.iter().map(|&l| l.div_ceil(limit).max(1)).sum() };
    if limit >= longest || works(limit) <= u64::from(num_clusters) {
        return limit;
    }
    // The work count falls as the chunk grows: the least chunk (in 32-key
    // steps) that fits, or the longest tile (no split) when none does.
    let (mut lo, mut hi) = (limit / 32, longest.div_ceil(32));
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if works(mid * 32) <= u64::from(num_clusters) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    limit = hi * 32;
    limit
}

#[allow(clippy::too_many_lines)]
pub fn schedule(op: &'static str, req: &Request<'_>, device: &Device) -> Result<Schedule, Error> {
    let batch = req.live.requests as usize;
    if batch == 0 {
        return Err(refuse(op, "the batch is empty"));
    }
    if device.num_sm == 0 {
        return Err(refuse(op, "the stated device has no multiprocessors"));
    }
    let qo_lens = spans(op, "qo_indptr", req.qo_indptr, batch)?;
    spans(op, "kv_indptr", req.kv_indptr, batch)?;
    let kv_lens = lengths(op, "kv length table", req.kv_len_arr, batch)?;

    let packed_qo_lens: Vec<u32> = qo_lens
        .iter()
        .map(|&q| {
            narrow(
                op,
                "the packed query extent",
                i64::from(q) * i64::from(req.num_heads),
            )
            .map(|packed| packed as u32)
        })
        .collect::<Result<_, _>>()?;
    for (&qo_len, &kv_len) in qo_lens.iter().zip(&kv_lens) {
        narrow(op, "mla_q_len", i64::from(qo_len))?;
        narrow(op, "mla_kv_len", i64::from(kv_len))?;
    }

    let avg_packed_qo_len =
        u64::from(req.total_num_rows) * u64::from(req.num_heads) / u64::from(req.batch_size);

    let cluster_size: u32 = if avg_packed_qo_len > 64 { 2 } else { 1 };
    let num_clusters = device.num_sm / cluster_size;
    if num_clusters == 0 {
        return Err(refuse(
            op,
            format!(
                "{} multiprocessors do not hold one {cluster_size}-CTA cluster",
                device.num_sm
            ),
        ));
    }
    const CTA_TILE_Q: u32 = 64;
    let cluster_tile_q = cluster_size * CTA_TILE_Q;

    let effective = |qo_len: u32, kv_len: u32, qo_tile_idx: u32, num_qo_tiles: u32| {
        if req.causal {
            packed_causal_kv_end(
                qo_len,
                kv_len,
                qo_tile_idx,
                cluster_tile_q,
                num_qo_tiles,
                req.num_heads,
            )
        } else {
            kv_len
        }
    };

    let mut total_kv_lens: u64 = 0;
    let mut tile_lens: Vec<u64> = Vec::new();
    for i in 0..batch {
        let num_qo_tiles = packed_qo_lens[i].div_ceil(cluster_tile_q);
        for qo_tile_idx in 0..num_qo_tiles {
            let len = u64::from(effective(qo_lens[i], kv_lens[i], qo_tile_idx, num_qo_tiles));
            total_kv_lens += len;
            tile_lens.push(len);
        }
    }
    let kv_len_limit = kv_len_limit(&tile_lens, total_kv_lens, num_clusters);

    let mut heap = CostHeap::new(num_clusters);
    let mut clusters = vec![ClusterWork::default(); num_clusters as usize];
    let num_sm = device.num_sm as usize;
    let mut merge_packed_offset_start = vec![0i32; num_sm];
    let mut merge_packed_offset_end = vec![0i32; num_sm];
    let mut merge_partial_packed_offset_start = vec![0i32; num_sm];
    let mut merge_partial_packed_offset_end = vec![0i32; num_sm];
    let mut merge_partial_stride = vec![0i32; num_sm];

    let mut merge_cta_counter: usize = 0;
    let mut partial_o_nnz: i64 = 0;

    for i in 0..batch {
        let (qo_len, kv_len, packed) = (qo_lens[i], kv_lens[i], packed_qo_lens[i]);
        let num_qo_tiles = packed.div_ceil(cluster_tile_q);
        for qo_tile_idx in (0..num_qo_tiles).rev() {
            let mut remaining = u64::from(effective(qo_len, kv_len, qo_tile_idx, num_qo_tiles));
            let mut kv_start: u64 = 0;
            let split_kv = remaining > kv_len_limit;
            let tile_start = u64::from(qo_tile_idx) * u64::from(cluster_tile_q);
            let row_tile_size = u64::from(cluster_tile_q).min(u64::from(packed) - tile_start);
            if split_kv {
                let num_qo_chunks = (remaining * u64::from(cluster_size) / kv_len_limit).max(1);
                let row_chunk_size = row_tile_size.div_ceil(num_qo_chunks);
                let partial_span = remaining.div_ceil(kv_len_limit) * row_tile_size;
                let mut offset_start: u64 = 0;
                while offset_start < row_tile_size {
                    if merge_cta_counter >= num_sm {
                        return Err(refuse(
                            op,
                            format!(
                                "the schedule asks for merge CTA {} on a device with {}",
                                merge_cta_counter + 1,
                                device.num_sm
                            ),
                        ));
                    }
                    let slot = merge_cta_counter;
                    let base =
                        i64::from(req.qo_indptr[i]) * i64::from(req.num_heads) + tile_start as i64;
                    merge_packed_offset_start[slot] = narrow(
                        op,
                        "mla_merge_packed_offset_start",
                        base + offset_start as i64,
                    )?;
                    merge_packed_offset_end[slot] = narrow(
                        op,
                        "mla_merge_packed_offset_end",
                        base + (offset_start + row_chunk_size).min(row_tile_size) as i64,
                    )?;
                    merge_partial_packed_offset_start[slot] = narrow(
                        op,
                        "mla_merge_partial_packed_offset_start",
                        partial_o_nnz + offset_start as i64,
                    )?;
                    merge_partial_packed_offset_end[slot] = narrow(
                        op,
                        "mla_merge_partial_packed_offset_end",
                        partial_o_nnz + partial_span as i64,
                    )?;
                    merge_partial_stride[slot] =
                        narrow(op, "mla_merge_partial_stride", row_tile_size as i64)?;
                    merge_cta_counter += 1;
                    offset_start += row_chunk_size;
                }
            }
            let zero_kv_len = remaining == 0;
            loop {
                let (cluster_idx, accum_cost) = heap.pop();
                let actual_len = remaining.min(kv_len_limit);
                heap.insert(
                    cluster_idx,
                    accum_cost + cost_function(cluster_tile_q, actual_len),
                );
                let cluster = &mut clusters[cluster_idx as usize];
                cluster.q_len.push(qo_len as i32);
                cluster.kv_len.push(kv_len as i32);
                cluster.q_indptr.push(req.qo_indptr[i]);
                cluster.kv_indptr.push(req.kv_indptr[i]);
                if split_kv {
                    cluster
                        .partial_indptr
                        .push(narrow(op, "mla_partial_indptr", partial_o_nnz)?);
                    partial_o_nnz += row_tile_size as i64;
                } else {
                    cluster.partial_indptr.push(-1);
                }
                cluster.q_start.push(tile_start as i32);
                cluster
                    .kv_start
                    .push(narrow(op, "mla_kv_start", kv_start as i64)?);
                cluster
                    .kv_end
                    .push(narrow(op, "mla_kv_end", (kv_start + actual_len) as i64)?);
                remaining -= actual_len;
                kv_start += actual_len;
                if remaining == 0 || zero_kv_len {
                    break;
                }
            }
        }
    }

    let mut work_indptr = vec![0i32; num_clusters as usize + 1];
    for i in 0..num_clusters as usize {
        work_indptr[i + 1] = work_indptr[i] + clusters[i].q_indptr.len() as i32;
    }
    let total_num_works = *work_indptr
        .last()
        .expect("work_indptr has num_clusters + 1 entries") as usize;
    if total_num_works > MAX_TOTAL_NUM_WORKS {
        return Err(refuse(
            op,
            format!(
                "the schedule produced {total_num_works} work items over the device text's \
                 bound of {MAX_TOTAL_NUM_WORKS}"
            ),
        ));
    }

    let flatten = |f: fn(&ClusterWork) -> &Vec<i32>| -> Vec<i32> {
        clusters.iter().flat_map(|c| f(c).iter().copied()).collect()
    };
    Ok(Schedule {
        cluster_size,
        num_clusters,
        cluster_tile_q,
        kv_len_limit,
        total_num_works,
        partial_o_nnz,
        q_indptr: flatten(|c| &c.q_indptr),
        kv_indptr: flatten(|c| &c.kv_indptr),
        partial_indptr: flatten(|c| &c.partial_indptr),
        q_len: flatten(|c| &c.q_len),
        kv_len: flatten(|c| &c.kv_len),
        q_start: flatten(|c| &c.q_start),
        kv_start: flatten(|c| &c.kv_start),
        kv_end: flatten(|c| &c.kv_end),
        work_indptr,
        merge_packed_offset_start,
        merge_packed_offset_end,
        merge_partial_packed_offset_start,
        merge_partial_packed_offset_end,
        merge_partial_stride,
    })
}

pub fn plan(
    op: &'static str,
    req: &Request<'_>,
    device: &Device,
    int_bytes: usize,
    float_bytes: usize,
) -> Result<Built<MlaPlanInfo>, Error> {
    let sched = schedule(op, req, device)?;
    let mut info = MlaPlanInfo {
        num_blks_x: i64::from(sched.cluster_size),
        num_blks_y: i64::from(sched.num_clusters),
        ..MlaPlanInfo::default()
    };

    let works = 4 * MAX_TOTAL_NUM_WORKS;
    let per_sm = 4 * device.num_sm as usize;
    let mut ints = AlignedAllocator::new(op, int_bytes);
    info.q_indptr_offset = Some(ints.alloc(works, 16, "mla_q_indptr")?);
    info.kv_indptr_offset = Some(ints.alloc(works, 16, "mla_kv_indptr")?);
    info.partial_indptr_offset = Some(ints.alloc(works, 16, "mla_partial_indptr")?);
    info.merge_packed_offset_start_offset =
        Some(ints.alloc(per_sm, 16, "mla_merge_packed_offset_start")?);
    info.merge_packed_offset_end_offset =
        Some(ints.alloc(per_sm, 16, "mla_merge_packed_offset_end")?);
    info.merge_partial_packed_offset_start_offset =
        Some(ints.alloc(per_sm, 16, "mla_merge_partial_packed_offset_start")?);
    info.merge_partial_packed_offset_end_offset =
        Some(ints.alloc(per_sm, 16, "mla_merge_partial_packed_offset_end")?);
    info.merge_partial_stride_offset = Some(ints.alloc(per_sm, 16, "mla_merge_partial_stride")?);
    info.q_len_offset = Some(ints.alloc(works, 16, "mla_q_len")?);
    info.kv_len_offset = Some(ints.alloc(works, 16, "mla_kv_len")?);
    info.q_start_offset = Some(ints.alloc(works, 16, "mla_q_start")?);
    info.kv_start_offset = Some(ints.alloc(works, 16, "mla_kv_start")?);
    info.kv_end_offset = Some(ints.alloc(works, 16, "mla_kv_end")?);
    info.work_indptr_offset = Some(ints.alloc(works, 16, "mla_work_indptr")?);

    let writes: [(Option<u32>, &Vec<i32>, &'static str); 14] = [
        (info.q_indptr_offset, &sched.q_indptr, "mla_q_indptr"),
        (info.kv_indptr_offset, &sched.kv_indptr, "mla_kv_indptr"),
        (
            info.partial_indptr_offset,
            &sched.partial_indptr,
            "mla_partial_indptr",
        ),
        (
            info.merge_packed_offset_start_offset,
            &sched.merge_packed_offset_start,
            "mla_merge_packed_offset_start",
        ),
        (
            info.merge_packed_offset_end_offset,
            &sched.merge_packed_offset_end,
            "mla_merge_packed_offset_end",
        ),
        (
            info.merge_partial_packed_offset_start_offset,
            &sched.merge_partial_packed_offset_start,
            "mla_merge_partial_packed_offset_start",
        ),
        (
            info.merge_partial_packed_offset_end_offset,
            &sched.merge_partial_packed_offset_end,
            "mla_merge_partial_packed_offset_end",
        ),
        (
            info.merge_partial_stride_offset,
            &sched.merge_partial_stride,
            "mla_merge_partial_stride",
        ),
        (info.q_len_offset, &sched.q_len, "mla_q_len"),
        (info.kv_len_offset, &sched.kv_len, "mla_kv_len"),
        (info.q_start_offset, &sched.q_start, "mla_q_start"),
        (info.kv_start_offset, &sched.kv_start, "mla_kv_start"),
        (info.kv_end_offset, &sched.kv_end, "mla_kv_end"),
        (
            info.work_indptr_offset,
            &sched.work_indptr,
            "mla_work_indptr",
        ),
    ];
    let int_used = ints.used();
    let mut staging = Staging::new(op, int_used);
    for (offset, values, what) in writes {
        staging.put_i32s(at(offset), values, what)?;
    }

    const SIZEOF_DTYPE_O: usize = 2;
    let mut floats = AlignedAllocator::new(op, float_bytes);
    let rows = 2 * sched.num_clusters as usize * sched.cluster_tile_q as usize;
    if sched.partial_o_nnz > rows as i64 {
        return Err(refuse(
            op,
            format!(
                "the schedule splits {} partial rows past the {rows} its workspace holds",
                sched.partial_o_nnz
            ),
        ));
    }
    info.partial_o_offset = Some(floats.alloc(
        rows * SIZEOF_DTYPE_O * req.head_dim_o as usize,
        16,
        "mla_partial_o",
    )?);
    info.partial_lse_offset = Some(floats.alloc(rows * 4, 16, "mla_partial_lse")?);

    Ok(Built {
        info,
        int_upload: staging.into_upload(int_used),
        int_bytes: int_used,
        float_bytes: floats.used(),
    })
}

#[cfg(test)]
mod tests {
    use super::kv_len_limit;

    fn works(lens: &[u64], limit: u64) -> u64 {
        lens.iter().map(|&l| l.div_ceil(limit).max(1)).sum()
    }

    #[test]
    fn the_chunks_fit_the_clusters_in_one_round() {
        // 96 heads: clusters of two blocks, 152 of them.
        let lens = vec![8192u64; 32];
        let limit = kv_len_limit(&lens, 32 * 8192, 152);
        assert!(works(&lens, limit) <= 152, "{limit}");
        assert_eq!(limit, 2048);
        // 64 heads on 304: the even share in whole tiles, nine chunks a request.
        let limit = kv_len_limit(&lens, 32 * 8192, 304);
        assert_eq!((limit % 32, works(&lens, limit)), (0, 288));
        // One long request keeps its 256-key floor.
        assert_eq!(kv_len_limit(&[32768], 32768, 304), 256);
        // More tiles than clusters: no split.
        let many = vec![100u64; 400];
        assert_eq!(kv_len_limit(&many, 40_000, 304), 256);
    }
}
