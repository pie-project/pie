//! Bounds shared by host and device implementations of indexed copies.
use crate::{Command, IndexType, Region};

impl Command {
    /// Source cardinality after checking the static geometry. Regions for
    /// indices and output describe their exact maximum prefixes.
    pub(super) fn block_count(&self) -> Option<u64> {
        let Self::IndexedCopy {
            src,
            dst,
            count,
            indices,
            index_type,
            block_bytes,
            max_count,
        } = self
        else {
            return None;
        };
        let width = match index_type {
            IndexType::U32 if *max_count > u64::from(u32::MAX) => return None,
            IndexType::U32 => 4,
            IndexType::U64 => 8,
        };
        let len = |r: &Region| r.bytes.end.checked_sub(r.bytes.start);
        let bytes = len(src)?;
        if bytes.checked_rem(*block_bytes)? != 0
            || len(count)? != width
            || len(indices)? != max_count.checked_mul(width)?
            || len(dst)? != max_count.checked_mul(*block_bytes)?
        {
            return None;
        }
        Some(bytes / block_bytes)
    }

    /// Reference rule on decoded unsigned words. Validate the whole active
    /// prefix before yielding any range. Never enumerate the source table.
    pub fn indexed_blocks<'a>(
        &self,
        count: u64,
        ids: &'a [u64],
    ) -> Option<impl Iterator<Item = Region> + 'a> {
        let Self::IndexedCopy {
            src,
            block_bytes,
            index_type,
            max_count,
            ..
        } = self
        else {
            return None;
        };
        let blocks = self.block_count()?;
        if count > *max_count {
            return None;
        }
        let active = ids.get(..usize::try_from(count).ok()?)?;
        if active.iter().any(|&id| {
            id >= blocks || (matches!(index_type, IndexType::U32) && id > u64::from(u32::MAX))
        }) {
            return None;
        }
        let (slot, base, width) = (src.slot, src.bytes.start, *block_bytes);
        Some(active.iter().map(move |&id| {
            // The entire block lies within the checked half-open source range.
            let start = base + id * width;
            Region {
                slot,
                bytes: start..start + width,
            }
        }))
    }
}
