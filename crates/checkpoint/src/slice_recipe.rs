//! A rank's cut of a `.zt` tensor as byte ranges of the whole
//! ([`SliceRecipe`]), which a head streams to a shard without the file, and
//! the folder that shard keeps what it was sent in ([`BlobCache`]).

use std::collections::VecDeque;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};

use crate::error::Error;

/// One physical read plan against an `mmap`'d canonical `.zt` tensor payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlicePlan {
    /// Single contiguous zero-copy byte range (`[file_offset .. file_offset + byte_len)`).
    Contiguous { file_offset: u64, byte_len: u64 },
    /// 2D-strided byte read (`outer_count` rows of `row_bytes` starting at
    /// `file_offset`, stepping `row_stride_bytes` between rows).
    Strided2D {
        file_offset: u64,
        outer_count: u64,
        row_bytes: u64,
        row_stride_bytes: u64,
    },
    /// Compact 2D-strided multi-segment read (e.g. fused `qkv`/`gate_up` cut along
    /// `axis = 1`): for each of `outer_count` rows, copies every `(file_offset + row * stride, byte_len)`
    /// segment without materializing `O(outer_count * segments)` plan nodes.
    StridedSegments {
        outer_count: u64,
        row_stride_bytes: u64,
        segments: Vec<(u64, u64)>,
    },
    /// Ordered concatenation of sub-slices (e.g. fused `qkv`/`gate_up` on `axis = 0`
    /// or non-contiguous EP expert slots).
    Segmented(Vec<SlicePlan>),
}

impl SlicePlan {
    /// Total output bytes produced when materializing this slice plan.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        match self {
            SlicePlan::Contiguous { byte_len, .. } => *byte_len,
            SlicePlan::Strided2D {
                outer_count,
                row_bytes,
                ..
            } => outer_count.saturating_mul(*row_bytes),
            SlicePlan::StridedSegments {
                outer_count,
                segments,
                ..
            } => {
                let per_row: u64 = segments.iter().map(|&(_, len)| len).sum();
                outer_count.saturating_mul(per_row)
            }
            SlicePlan::Segmented(parts) => parts.iter().map(SlicePlan::total_bytes).sum(),
        }
    }

    /// Copies the bytes described by `self` from `source_bytes` (starting at byte 0
    /// of the backing file/mmap) into `dst`, returning bytes written.
    pub fn read_into(&self, source_bytes: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        let need = usize::try_from(self.total_bytes())
            .map_err(|_| Error::Checkpoint("slice size exceeds usize".into()))?;
        if dst.len() < need {
            return Err(Error::Checkpoint(format!(
                "destination buffer too small: need {need} bytes, got {}",
                dst.len()
            )));
        }
        let mut cursor = 0usize;
        self.copy_inner(source_bytes, dst, &mut cursor)?;
        Ok(cursor)
    }

    fn copy_range(
        source_bytes: &[u8],
        dst: &mut [u8],
        cursor: &mut usize,
        start: usize,
        len: usize,
        label: &str,
    ) -> Result<(), Error> {
        let end = start
            .checked_add(len)
            .ok_or_else(|| Error::Checkpoint(format!("{label} end overflow")))?;
        let src = source_bytes.get(start..end).ok_or_else(|| {
            Error::Checkpoint(format!(
                "{label} ({start}..{end}) out of bounds for {} bytes",
                source_bytes.len()
            ))
        })?;
        dst[*cursor..*cursor + len].copy_from_slice(src);
        *cursor += len;
        Ok(())
    }

    fn to_usize(v: u64, what: &str) -> Result<usize, Error> {
        usize::try_from(v).map_err(|_| Error::Checkpoint(format!("{what} overflow")))
    }

    fn copy_inner(
        &self,
        source_bytes: &[u8],
        dst: &mut [u8],
        cursor: &mut usize,
    ) -> Result<(), Error> {
        match self {
            SlicePlan::Contiguous {
                file_offset,
                byte_len,
            } => Self::copy_range(
                source_bytes,
                dst,
                cursor,
                Self::to_usize(*file_offset, "file_offset")?,
                Self::to_usize(*byte_len, "byte_len")?,
                "contiguous slice",
            ),
            SlicePlan::Strided2D {
                file_offset,
                outer_count,
                row_bytes,
                row_stride_bytes,
            } => {
                let (base, rows, rlen, stride) = (
                    Self::to_usize(*file_offset, "file_offset")?,
                    Self::to_usize(*outer_count, "outer_count")?,
                    Self::to_usize(*row_bytes, "row_bytes")?,
                    Self::to_usize(*row_stride_bytes, "row_stride_bytes")?,
                );
                for r in 0..rows {
                    let start = base
                        .checked_add(r.saturating_mul(stride))
                        .ok_or_else(|| Error::Checkpoint("strided start overflow".into()))?;
                    Self::copy_range(source_bytes, dst, cursor, start, rlen, "strided slice")?;
                }
                Ok(())
            }
            SlicePlan::StridedSegments {
                outer_count,
                row_stride_bytes,
                segments,
            } => {
                let rows = Self::to_usize(*outer_count, "outer_count")?;
                let stride = Self::to_usize(*row_stride_bytes, "row_stride_bytes")?;
                for r in 0..rows {
                    let row_base = r
                        .checked_mul(stride)
                        .ok_or_else(|| Error::Checkpoint("strided segment row overflow".into()))?;
                    for &(seg_off, seg_len) in segments {
                        let start = Self::to_usize(seg_off, "segment offset")?
                            .checked_add(row_base)
                            .ok_or_else(|| {
                                Error::Checkpoint("strided segment start overflow".into())
                            })?;
                        let rlen = Self::to_usize(seg_len, "segment len")?;
                        Self::copy_range(
                            source_bytes,
                            dst,
                            cursor,
                            start,
                            rlen,
                            "strided segment",
                        )?;
                    }
                }
                Ok(())
            }
            SlicePlan::Segmented(parts) => {
                for part in parts {
                    part.copy_inner(source_bytes, dst, cursor)?;
                }
                Ok(())
            }
        }
    }
}

/// Rank-specific slicing recipe against a canonical whole-model `.zt` tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SliceRecipe {
    pub name: String,
    pub slice: SlicePlan,
}

impl SliceRecipe {
    /// Builds a zero-disk-cache [`SliceRecipe`] for a dense or block-aligned tensor
    /// at `file_offset` in a canonical `.zt` file.
    ///
    /// - `whole_shape`: full unsharded logical shape (e.g. `[out, in]`).
    /// - `elem_bytes`: byte width per element along the innermost axis (or bytes per block).
    /// - `block_group`: required divisibility along the cut axis (e.g. `1` for BF16,
    ///   `64` for `TILED_STEP`, `128` for FP8 block scales, `32` for MXFP4).
    /// - `cut`: `None` for replicated, `Some((axis, whole_segments, heads))` for TP cut.
    #[allow(clippy::too_many_arguments)]
    pub fn for_tp_cut(
        name: impl Into<String>,
        file_offset: u64,
        whole_shape: &[u64],
        elem_bytes: u64,
        block_group: u64,
        cut: Option<(u32, &[u64], &[u64])>,
        tp_rank: u32,
        tp_world: u32,
    ) -> Result<Self, Error> {
        let name = name.into();
        if tp_world == 0 || tp_rank >= tp_world {
            return Err(Error::Checkpoint(format!(
                "{name}: invalid tp_rank {tp_rank} for tp_world {tp_world}"
            )));
        }
        let total_elems: u64 = whole_shape.iter().copied().product();
        let total_bytes = total_elems.saturating_mul(elem_bytes);

        let Some((axis, segments, heads)) = cut else {
            return Ok(Self {
                name,
                slice: SlicePlan::Contiguous {
                    file_offset,
                    byte_len: total_bytes,
                },
            });
        };

        if tp_world == 1 {
            return Ok(Self {
                name,
                slice: SlicePlan::Contiguous {
                    file_offset,
                    byte_len: total_bytes,
                },
            });
        }

        let axis = axis as usize;
        if axis >= whole_shape.len() {
            return Err(Error::Checkpoint(format!(
                "{name}: cut axis {axis} out of range for shape {whole_shape:?}"
            )));
        }

        let outer: u64 = whole_shape[..axis].iter().copied().product();
        let inner_elems: u64 = whole_shape[axis + 1..].iter().copied().product();
        let inner_bytes = inner_elems.saturating_mul(elem_bytes);
        let axis_extent = whole_shape[axis];
        let seg_sum: u64 = segments.iter().copied().sum();
        if seg_sum != axis_extent {
            return Err(Error::Checkpoint(format!(
                "{name}: segment sum {seg_sum} != axis {axis} extent {axis_extent}"
            )));
        }

        let world = u64::from(tp_world);
        let rank = u64::from(tp_rank);
        let block = block_group.max(1);
        let row_stride_bytes = axis_extent.saturating_mul(inner_bytes);

        // Build per-segment slice plans along `axis`.
        let mut seg_plans = Vec::with_capacity(segments.len());
        let mut seg_cursor = 0u64;
        for (i, &seg_len) in segments.iter().enumerate() {
            let parts = match heads.get(i).copied() {
                None => world,
                Some(h) if h >= world && h.is_multiple_of(world) => world,
                Some(h) if h > 0 && h < world && world.is_multiple_of(h) => h,
                Some(h) => {
                    return Err(Error::Checkpoint(format!(
                        "{name}: segment {i} ({h} heads) does not split {world} ways"
                    )));
                }
            };
            if !seg_len.is_multiple_of(parts) {
                return Err(Error::Checkpoint(format!(
                    "{name}: segment {i} length {seg_len} not divisible by {parts}"
                )));
            }
            let local_len = seg_len / parts;
            if !local_len.is_multiple_of(block) {
                return Err(Error::Checkpoint(format!(
                    "{name}: local slice length {local_len} violates block_group {block} alignment"
                )));
            }
            let piece = rank * parts / world;
            let start_in_axis = seg_cursor + piece * local_len;
            let seg_offset = file_offset.saturating_add(start_in_axis.saturating_mul(inner_bytes));
            let local_bytes = local_len.saturating_mul(inner_bytes);

            if outer == 1 {
                seg_plans.push(SlicePlan::Contiguous {
                    file_offset: seg_offset,
                    byte_len: local_bytes,
                });
            } else {
                seg_plans.push(SlicePlan::Strided2D {
                    file_offset: seg_offset,
                    outer_count: outer,
                    row_bytes: local_bytes,
                    row_stride_bytes,
                });
            }
            seg_cursor += seg_len;
        }

        let slice = if seg_plans.len() == 1 {
            seg_plans.pop().unwrap()
        } else if outer == 1 {
            SlicePlan::Segmented(seg_plans)
        } else {
            let segments: Vec<(u64, u64)> = seg_plans
                .into_iter()
                .filter_map(|p| match p {
                    SlicePlan::Strided2D {
                        file_offset: off,
                        row_bytes: len,
                        ..
                    } => Some((off, len)),
                    _ => None,
                })
                .collect();
            SlicePlan::StridedSegments {
                outer_count: outer,
                row_stride_bytes,
                segments,
            }
        };

        Ok(Self { name, slice })
    }

    /// Reads the sliced tensor bytes directly from `source_bytes` into `dst`.
    pub fn read_into(&self, source_bytes: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        self.slice.read_into(source_bytes, dst)
    }
}

/// Single content-addressed LRU-bounded fallback blob cache (`<cache_dir>/shards/<xxh3>`).
///
/// Used ONLY when a shard lacks local weights (remote cold start) or crosses
/// heterogeneous platforms requiring repack; local homogeneous `.zt` TP loads
/// never write to this cache.
#[derive(Debug)]
pub struct BlobCache {
    dir: PathBuf,
    max_bytes: u64,
    total_bytes: u64,
    lru: VecDeque<(String, u64)>,
}

impl BlobCache {
    pub fn open(dir: impl AsRef<Path>, max_bytes: u64) -> Result<Self, Error> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|e| Error::Checkpoint(e.to_string()))?;
        let mut entries: Vec<(SystemTime, String, u64)> = Vec::new();
        let mut total_bytes = 0u64;
        for entry in fs::read_dir(&dir).map_err(|e| Error::Checkpoint(e.to_string()))? {
            let entry = entry.map_err(|e| Error::Checkpoint(e.to_string()))?;
            let meta = entry
                .metadata()
                .map_err(|e| Error::Checkpoint(e.to_string()))?;
            if meta.is_file()
                && let Some(key) = entry.file_name().to_str()
                && !key.ends_with(".tmp")
            {
                let len = meta.len();
                let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                total_bytes = total_bytes.saturating_add(len);
                entries.push((mtime, key.to_string(), len));
            }
        }
        // Order oldest mtime first (breaking ties deterministically by key).
        entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let lru = entries.into_iter().map(|(_, k, len)| (k, len)).collect();
        Ok(Self {
            dir,
            max_bytes,
            total_bytes,
            lru,
        })
    }

    pub fn put(&mut self, key: &str, bytes: &[u8]) -> Result<PathBuf, Error> {
        let len = bytes.len() as u64;
        if len > self.max_bytes {
            return Err(Error::Checkpoint(format!(
                "blob `{key}` ({len} B) exceeds BlobCache max_bytes ({})",
                self.max_bytes
            )));
        }
        let path = self.dir.join(key);
        let tmp_path = self.dir.join(format!("{key}.{}.tmp", std::process::id()));
        // On the disk before it has its name, so a power cut leaves no short
        // file under it.
        let written = fs::File::create(&tmp_path)
            .and_then(|mut file| file.write_all(bytes).and_then(|()| file.sync_all()))
            .and_then(|()| fs::rename(&tmp_path, &path));
        if let Err(e) = written {
            let _ = fs::remove_file(&tmp_path);
            return Err(Error::Checkpoint(e.to_string()));
        }
        if let Some(pos) = self.lru.iter().position(|(k, _)| k == key)
            && let Some((_, old_len)) = self.lru.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(old_len);
        }
        self.total_bytes = self.total_bytes.saturating_add(len);
        self.lru.push_back((key.to_string(), len));
        while self.total_bytes > self.max_bytes {
            let Some((evict_key, evict_len)) = self.lru.pop_front() else {
                break;
            };
            if evict_key == key {
                self.lru.push_back((evict_key, evict_len));
                break;
            }
            let _ = fs::remove_file(self.dir.join(&evict_key));
            self.total_bytes = self.total_bytes.saturating_sub(evict_len);
        }
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_cache_evicts_lru_within_budget() {
        let dir = std::env::temp_dir().join(format!("pie_blob_cache_lru_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut cache = BlobCache::open(&dir, 10).unwrap();
        for key in ["a", "b", "c"] {
            cache.put(key, &[0; 5]).unwrap();
        }
        let held = ["a", "b", "c"].map(|key| dir.join(key).is_file());
        assert_eq!(held, [false, true, true], "the oldest goes");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn for_tp_cut_multi_segment_outer_is_compact_and_exact() {
        // 64 rows x 8 cols split into two segments [4, 4] along axis 1 for TP=2 -> compact StridedSegments.
        let mut src = Vec::with_capacity(64 * 8 * 4);
        for r in 0..64u32 {
            for c in 0..8u32 {
                src.extend_from_slice(&(r * 100 + c).to_le_bytes());
            }
        }
        let recipe = SliceRecipe::for_tp_cut(
            "fused_qkv",
            0,
            &[64, 8],
            4,
            1,
            Some((1, &[4, 4], &[])),
            1,
            2,
        )
        .unwrap();
        assert!(
            matches!(
                recipe.slice,
                SlicePlan::StridedSegments {
                    outer_count: 64,
                    ref segments,
                    ..
                } if segments.len() == 2
            ),
            "expected compact StridedSegments, got {:?}",
            recipe.slice
        );
        let mut out = vec![0u8; recipe.slice.total_bytes() as usize];
        recipe.read_into(&src, &mut out).unwrap();
        let got: Vec<u32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let mut want = Vec::new();
        for r in 0..64u32 {
            want.extend_from_slice(&[r * 100 + 2, r * 100 + 3, r * 100 + 6, r * 100 + 7]);
        }
        assert_eq!(got, want);
    }
}
