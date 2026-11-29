//! Zero-duplication `.zt` tensor slicing recipes (`TensorRecipe`) and unified
//! LRU-bounded fallback blob cache (`$PIE_HOME/cache/blobs/<xxh3>`, Rev 7 §2.3).
//!
//! - Local homogeneous TP/EP/PP loads read directly from the single canonical
//!   `.zt` artifact with **0 extra disk cache bytes**:
//!   - `Replicated` / `axis = 0` column-parallel cuts / EP whole-expert planes →
//!     contiguous zero-copy `mmap` slices ([`SlicePlan::Contiguous`]).
//!   - `axis = 1` row-parallel cuts (`o_proj`, `down_proj`) → validated
//!     2D-strided slices ([`SlicePlan::Strided2D`]) enforcing scale-group and
//!     tile-stride divisibility (`block_group`).
//!   - Fused multi-segment weights (`qkv`, `gate_up`) → [`SlicePlan::Segmented`].
//! - Only remote cold starts or cross-platform repacks materialize into
//!   [`BlobCache`] (`$PIE_HOME/cache/blobs/<xxh3>`).

use std::collections::VecDeque;
use std::fs;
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

    /// True if this slice is a single contiguous zero-copy `mmap` range.
    #[must_use]
    pub fn is_zero_copy(&self) -> bool {
        matches!(self, SlicePlan::Contiguous { .. })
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
            } => {
                let start = usize::try_from(*file_offset)
                    .map_err(|_| Error::Checkpoint("file_offset overflow".into()))?;
                let len = usize::try_from(*byte_len)
                    .map_err(|_| Error::Checkpoint("byte_len overflow".into()))?;
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| Error::Checkpoint("slice end overflow".into()))?;
                let src = source_bytes.get(start..end).ok_or_else(|| {
                    Error::Checkpoint(format!(
                        "contiguous slice {start}..{end} out of bounds for {} bytes",
                        source_bytes.len()
                    ))
                })?;
                dst[*cursor..*cursor + len].copy_from_slice(src);
                *cursor += len;
                Ok(())
            }
            SlicePlan::Strided2D {
                file_offset,
                outer_count,
                row_bytes,
                row_stride_bytes,
            } => {
                let base = usize::try_from(*file_offset)
                    .map_err(|_| Error::Checkpoint("file_offset overflow".into()))?;
                let rows = usize::try_from(*outer_count)
                    .map_err(|_| Error::Checkpoint("outer_count overflow".into()))?;
                let rlen = usize::try_from(*row_bytes)
                    .map_err(|_| Error::Checkpoint("row_bytes overflow".into()))?;
                let stride = usize::try_from(*row_stride_bytes)
                    .map_err(|_| Error::Checkpoint("row_stride_bytes overflow".into()))?;
                for r in 0..rows {
                    let start = base
                        .checked_add(r.saturating_mul(stride))
                        .ok_or_else(|| Error::Checkpoint("strided start overflow".into()))?;
                    let end = start
                        .checked_add(rlen)
                        .ok_or_else(|| Error::Checkpoint("strided end overflow".into()))?;
                    let src = source_bytes.get(start..end).ok_or_else(|| {
                        Error::Checkpoint(format!(
                            "strided slice row {r} ({start}..{end}) out of bounds for {} bytes",
                            source_bytes.len()
                        ))
                    })?;
                    dst[*cursor..*cursor + rlen].copy_from_slice(src);
                    *cursor += rlen;
                }
                Ok(())
            }
            SlicePlan::StridedSegments {
                outer_count,
                row_stride_bytes,
                segments,
            } => {
                let rows = usize::try_from(*outer_count)
                    .map_err(|_| Error::Checkpoint("outer_count overflow".into()))?;
                let stride = usize::try_from(*row_stride_bytes)
                    .map_err(|_| Error::Checkpoint("row_stride_bytes overflow".into()))?;
                for r in 0..rows {
                    let row_base = r
                        .checked_mul(stride)
                        .ok_or_else(|| Error::Checkpoint("strided segment row overflow".into()))?;
                    for &(seg_off, seg_len) in segments {
                        let base = usize::try_from(seg_off)
                            .map_err(|_| Error::Checkpoint("segment offset overflow".into()))?;
                        let rlen = usize::try_from(seg_len)
                            .map_err(|_| Error::Checkpoint("segment len overflow".into()))?;
                        let start = base.checked_add(row_base).ok_or_else(|| {
                            Error::Checkpoint("strided segment start overflow".into())
                        })?;
                        let end = start.checked_add(rlen).ok_or_else(|| {
                            Error::Checkpoint("strided segment end overflow".into())
                        })?;
                        let src = source_bytes.get(start..end).ok_or_else(|| {
                            Error::Checkpoint(format!(
                                "strided segment row {r} ({start}..{end}) out of bounds for {} bytes",
                                source_bytes.len()
                            ))
                        })?;
                        dst[*cursor..*cursor + rlen].copy_from_slice(src);
                        *cursor += rlen;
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
pub struct TensorRecipe {
    pub name: String,
    pub slice: SlicePlan,
    /// True if `slice` is satisfied directly from local `mmap` with zero disk cache writes.
    pub zero_disk_cache: bool,
}

impl TensorRecipe {
    /// Builds a zero-disk-cache [`TensorRecipe`] for a dense or block-aligned tensor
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
                zero_disk_cache: true,
            });
        };

        if tp_world == 1 {
            return Ok(Self {
                name,
                slice: SlicePlan::Contiguous {
                    file_offset,
                    byte_len: total_bytes,
                },
                zero_disk_cache: true,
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

        Ok(Self {
            name,
            slice,
            zero_disk_cache: true,
        })
    }

    /// Builds a zero-disk-cache [`TensorRecipe`] selecting `held_experts` planes
    /// from an EP expert bank at `file_offset` (each expert occupies `expert_bytes`).
    #[must_use]
    pub fn for_expert_slots(
        name: impl Into<String>,
        file_offset: u64,
        expert_bytes: u64,
        held_experts: &[u32],
    ) -> Self {
        // Coalesce contiguous expert index runs into single zero-copy Contiguous slices.
        let mut runs: Vec<SlicePlan> = Vec::new();
        for &e in held_experts {
            let off = file_offset.saturating_add(u64::from(e).saturating_mul(expert_bytes));
            match runs.last_mut() {
                Some(SlicePlan::Contiguous {
                    file_offset: prev_off,
                    byte_len,
                }) if prev_off.saturating_add(*byte_len) == off => {
                    *byte_len = byte_len.saturating_add(expert_bytes);
                }
                _ => runs.push(SlicePlan::Contiguous {
                    file_offset: off,
                    byte_len: expert_bytes,
                }),
            }
        }
        let slice = if runs.len() == 1 {
            runs.pop().unwrap()
        } else {
            SlicePlan::Segmented(runs)
        };
        Self {
            name: name.into(),
            slice,
            zero_disk_cache: true,
        }
    }

    /// True when the recipe resolves to a single zero-copy contiguous `mmap` slice.
    #[must_use]
    pub fn is_zero_copy(&self) -> bool {
        self.slice.is_zero_copy()
    }

    /// Reads the sliced tensor bytes directly from `source_bytes` into `dst`.
    pub fn read_into(&self, source_bytes: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        self.slice.read_into(source_bytes, dst)
    }
}

/// Single content-addressed LRU-bounded fallback blob cache (`$PIE_HOME/cache/blobs/<xxh3>`).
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

    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Computes canonical 16-hex-char xxh3 key for content bytes + layout tag.
    #[must_use]
    pub fn key_for(tag: &str, bytes: &[u8]) -> String {
        let mut h = xxhash_rust::xxh3::Xxh3::new();
        h.update(tag.as_bytes());
        h.update(&[0u8]);
        h.update(bytes);
        format!("{:016x}", h.digest())
    }

    pub fn get(&mut self, key: &str) -> Result<Option<Vec<u8>>, Error> {
        let path = self.dir.join(key);
        if !path.is_file() {
            return Ok(None);
        }
        let bytes = fs::read(&path).map_err(|e| Error::Checkpoint(e.to_string()))?;
        if let Some(pos) = self.lru.iter().position(|(k, _)| k == key)
            && let Some(item) = self.lru.remove(pos)
        {
            self.lru.push_back(item);
        }
        Ok(Some(bytes))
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
        fs::write(&tmp_path, bytes).map_err(|e| Error::Checkpoint(e.to_string()))?;
        if let Err(e) = fs::rename(&tmp_path, &path) {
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
    fn local_zt_tp_recipes_read_zero_extra_disk_bytes() {
        let dir = std::env::temp_dir().join(format!(
            "pie_recipe_zero_cache_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let zt_path = dir.join("model.zt");

        // Write a real .zt file with an axis-0 cut weight [4, 8] and an axis-1 cut weight [4, 8] (f32).
        let w_col: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let w_row: Vec<f32> = (100..132).map(|i| i as f32).collect();
        let to_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };

        let mut writer = ztensor::Writer::create(&zt_path).unwrap();
        writer
            .add("col_proj", vec![4, 8], ztensor::Leaf::F32, &to_bytes(&w_col))
            .unwrap();
        writer
            .add("row_proj", vec![4, 8], ztensor::Leaf::F32, &to_bytes(&w_row))
            .unwrap();
        writer.finish().unwrap();

        let disk_before: u64 = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().metadata().unwrap().len())
            .sum();

        // Open canonical .zt directly and slice for TP=2 ranks 0 and 1.
        let src = ztensor::Source::open(&zt_path).unwrap();
        let file_bytes = fs::read(&zt_path).unwrap();

        let col_loc = src.tensor("col_proj").unwrap().locate().unwrap();
        let row_loc = src.tensor("row_proj").unwrap().locate().unwrap();

        // Axis 0 cut -> contiguous zero-copy slice!
        let r0_col = TensorRecipe::for_tp_cut(
            "col_proj",
            col_loc.offset,
            &[4, 8],
            4,
            1,
            Some((0, &[4], &[])),
            0,
            2,
        )
        .unwrap();
        let r1_col = TensorRecipe::for_tp_cut(
            "col_proj",
            col_loc.offset,
            &[4, 8],
            4,
            1,
            Some((0, &[4], &[])),
            1,
            2,
        )
        .unwrap();
        assert!(r0_col.is_zero_copy());
        assert!(r1_col.is_zero_copy());
        assert!(r0_col.zero_disk_cache);

        let mut buf0 = vec![0u8; r0_col.slice.total_bytes() as usize];
        let mut buf1 = vec![0u8; r1_col.slice.total_bytes() as usize];
        r0_col.read_into(&file_bytes, &mut buf0).unwrap();
        r1_col.read_into(&file_bytes, &mut buf1).unwrap();
        assert_eq!(buf0, to_bytes(&w_col[0..16]));
        assert_eq!(buf1, to_bytes(&w_col[16..32]));

        // Axis 1 cut -> 2D-strided slice with block_group=4 alignment validation!
        let r0_row = TensorRecipe::for_tp_cut(
            "row_proj",
            row_loc.offset,
            &[4, 8],
            4,
            4,
            Some((1, &[8], &[])),
            0,
            2,
        )
        .unwrap();
        let r1_row = TensorRecipe::for_tp_cut(
            "row_proj",
            row_loc.offset,
            &[4, 8],
            4,
            4,
            Some((1, &[8], &[])),
            1,
            2,
        )
        .unwrap();
        assert!(matches!(r0_row.slice, SlicePlan::Strided2D { .. }));

        let mut sbuf0 = vec![0u8; r0_row.slice.total_bytes() as usize];
        let mut sbuf1 = vec![0u8; r1_row.slice.total_bytes() as usize];
        r0_row.read_into(&file_bytes, &mut sbuf0).unwrap();
        r1_row.read_into(&file_bytes, &mut sbuf1).unwrap();
        let mut want0 = Vec::new();
        let mut want1 = Vec::new();
        for r in 0..4 {
            want0.extend_from_slice(&w_row[r * 8..r * 8 + 4]);
            want1.extend_from_slice(&w_row[r * 8 + 4..r * 8 + 8]);
        }
        assert_eq!(sbuf0, to_bytes(&want0));
        assert_eq!(sbuf1, to_bytes(&want1));

        // Misaligned block_group is rejected cleanly.
        assert!(
            TensorRecipe::for_tp_cut(
                "row_proj",
                row_loc.offset,
                &[4, 8],
                4,
                8,
                Some((1, &[8], &[])),
                0,
                2,
            )
            .is_err()
        );

        // Verify ZERO extra cache bytes written anywhere in the directory!
        let disk_after: u64 = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().metadata().unwrap().len())
            .sum();
        assert_eq!(disk_after - disk_before, 0, "local .zt TP load must add 0 extra cache bytes");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn blob_cache_evicts_lru_within_budget() {
        let dir = std::env::temp_dir().join(format!(
            "pie_blob_cache_lru_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut cache = BlobCache::open(&dir, 10).unwrap();
        let k1 = BlobCache::key_for("a", &[1, 2, 3, 4, 5]);
        let k2 = BlobCache::key_for("b", &[6, 7, 8, 9, 10]);
        let k3 = BlobCache::key_for("c", &[11, 12, 13, 14, 15]);
        cache.put(&k1, &[1, 2, 3, 4, 5]).unwrap();
        cache.put(&k2, &[6, 7, 8, 9, 10]).unwrap();
        assert_eq!(cache.total_bytes(), 10);
        // Touch k1 so k2 becomes LRU.
        assert_eq!(cache.get(&k1).unwrap().unwrap(), vec![1, 2, 3, 4, 5]);
        cache.put(&k3, &[11, 12, 13, 14, 15]).unwrap();
        assert_eq!(cache.total_bytes(), 10);
        assert!(cache.get(&k2).unwrap().is_none(), "LRU k2 must be evicted");
        assert!(cache.get(&k1).unwrap().is_some());
        assert!(cache.get(&k3).unwrap().is_some());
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
        let recipe = TensorRecipe::for_tp_cut(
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

    #[test]
    fn blob_cache_rejects_oversized_put_without_wiping_existing_entries() {
        let dir = std::env::temp_dir().join(format!(
            "pie_blob_cache_oversize_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut cache = BlobCache::open(&dir, 8).unwrap();
        let k1 = BlobCache::key_for("keep", &[1, 2, 3, 4]);
        cache.put(&k1, &[1, 2, 3, 4]).unwrap();
        assert!(cache.put("too_big", &[0u8; 16]).is_err());
        assert_eq!(cache.total_bytes(), 4);
        assert_eq!(cache.get(&k1).unwrap().unwrap(), vec![1, 2, 3, 4]);
        let _ = fs::remove_dir_all(&dir);
    }
}
