use crate::kernels_metal::Tensor;
use poem_compiler::{ArenaMap, FireRows};
use poem_exec::store::arena::rect;
use poem_ir::{ClassSet, ValueId};

use crate::device::{Buffer, Handles};
use crate::error::Result;
use crate::run::SlotTable;

/// Where a carve's bytes and the kernel scratch plane start inside the span
/// are kept on this boundary, so every value's offset keeps the alignment it
/// was carved with.
pub const ALIGN: u64 = 64 << 10;

/// A fire's activation: the top of the pool's range, the
/// activation span the runtime keeps state out of at each rung.
///
/// The kernel scratch plane takes the span's top bytes, laid for the
/// rung's rows; under it, a fire carves the smallest rung's arena that holds
/// it, laid so it ends where the plane starts. A rung's activation is the
/// plane and its carve, so a lower rung touches only the span's top and
/// state may take the chunks under it. The place each carve takes is fixed,
/// so a fire stays good at every rung it fits.
///
/// What a rung's bytes hold is reserved: the runtime keeps state out of
/// them. What is mapped is what fires touch ([`Arena::touched`]): a fire's
/// own rows of its carve, its plane, its rs scratch, and what it stages.
#[derive(Debug)]
pub struct Arena {
    /// The pool's buffer.
    store: Buffer,
    /// The span's end in the pool's buffer, where the plane ends.
    end: u64,
    /// Each rung's kernel scratch plane, at the span's top: laid for the
    /// rung's rows.
    scratch: Vec<u64>,
    /// For fires of up to so many tokens (and lanes), the carve laid for
    /// them, ascending; the last the whole arena, for every fire.
    rungs: Vec<(u32, ArenaMap)>,
    /// For fires whose widest voxel value is of up to so many rows, a carve
    /// smaller than the whole arena, ascending.
    clips: Vec<(u64, ArenaMap)>,
    /// Each rung's staged regions, a frame in flight each, under the plane:
    /// `(inputs, readout)` bytes of one frame's, on the [`ALIGN`] boundary.
    io: Vec<(u64, u64)>,
    /// The frames in flight.
    arms: u64,
    /// The rung the runtime set: whose regions frames stage in now.
    current: usize,
    /// Each rung's rs scratch, under its staged regions and over its
    /// carve: what a fire of the rung's tokens and lanes replays its
    /// recurrent rows in (0 for a model with none).
    rs: Vec<u64>,
    /// Bytes between the arena's end and the range's: what a reach, counted
    /// from the range's end, adds (a windowed load's own-row pages).
    beyond: u64,
}

/// `bytes` on the [`ALIGN`] boundary.
#[must_use]
pub fn room(bytes: u64) -> u64 {
    bytes.next_multiple_of(ALIGN)
}

/// One frame's staged regions at a rung, `(inputs, readout)`, as the span
/// lays them.
#[must_use]
pub fn io_room((inputs, readout): (u64, u64)) -> u64 {
    room(inputs) + room(readout)
}

/// The span's chunks of `chunk_bytes` each rung takes: the `scratch` plane,
/// `arms` frames' staged regions `io`, its rs scratch `rs` and its carve,
/// `(tokens, chunks)` ascending: a rung the packer laid in less than a
/// narrower one's takes the narrower's chunks.
#[must_use]
pub fn act_chunks(
    rungs: &[(u32, ArenaMap)],
    scratch: &[u64],
    io: &[(u64, u64)],
    rs: &[u64],
    arms: u64,
    chunk_bytes: u64,
) -> Vec<(u32, u32)> {
    rungs
        .iter()
        .zip(io)
        .zip(rs)
        .zip(scratch)
        .map(|((((tokens, map), &io), &rs), &scratch)| {
            let bytes = room(scratch) + arms * io_room(io) + room(rs) + room(map.bytes);
            (
                *tokens,
                u32::try_from(bytes.div_ceil(chunk_bytes.max(1))).unwrap_or(u32::MAX),
            )
        })
        .scan(0u32, |most, (tokens, chunks)| {
            *most = (*most).max(chunks);
            Some((tokens, *most))
        })
        .collect()
}

/// `rungs`, ascending, each laid in no more than a wider one: where the
/// packer laid a narrower rung in more, it takes the wider's carve, which
/// holds its fires too. A fire narrower than the rung it runs at so never
/// carves past what that rung backs.
#[must_use]
pub fn ascending(mut rungs: Vec<(u32, ArenaMap)>) -> Vec<(u32, ArenaMap)> {
    for at in (1..rungs.len()).rev() {
        if rungs[at - 1].1.bytes > rungs[at].1.bytes {
            rungs[at - 1].1 = rungs[at].1.clone();
        }
    }
    rungs
}

impl Arena {
    /// The arena over the span `[offset, offset + bytes)` of `store`, the
    /// pool's buffer: each rung's `scratch` plane bytes at its top, then its
    /// staged regions (`io`, `arms` frames' of them), its rs scratch (`rs`)
    /// and then its carve, the last rung the whole arena. It starts at the
    /// smallest rung.
    #[must_use]
    pub fn over(
        store: Buffer,
        (offset, bytes): (u64, u64),
        scratch: Vec<u64>,
        rungs: Vec<(u32, ArenaMap)>,
        io: Vec<(u64, u64)>,
        rs: Vec<u64>,
        arms: u64,
    ) -> Arena {
        Arena {
            store,
            end: offset + bytes,
            scratch: scratch.into_iter().map(room).collect(),
            rungs,
            clips: Vec::new(),
            io,
            arms: arms.max(1),
            current: 0,
            rs,
            beyond: 0,
        }
    }

    /// The arena ends `bytes` below the range's end: reaches count them.
    #[must_use]
    pub fn beyond(mut self, bytes: u64) -> Arena {
        self.beyond = bytes;
        self
    }

    /// Fires of few voxel rows take `clips`' carves, `(rows, map)` ascending.
    #[must_use]
    pub fn clips(mut self, clips: Vec<(u64, ArenaMap)>) -> Arena {
        self.clips = clips;
        self
    }

    /// The bytes rung `index`'s kernel scratch plane takes at the span's
    /// top.
    #[must_use]
    pub fn scratch_room(&self, index: usize) -> u64 {
        self.scratch.get(index).copied().unwrap_or(0)
    }

    /// Every rung's tokens, narrowest first.
    #[must_use]
    pub fn rung_tokens(&self) -> Vec<u32> {
        self.rungs.iter().map(|(tokens, _)| *tokens).collect()
    }

    /// The rung that carries a fire of `tokens`: the smallest at or above
    /// it, else the widest.
    #[must_use]
    pub fn index(&self, tokens: u32) -> usize {
        self.rungs
            .iter()
            .position(|(rung, _)| *rung >= tokens)
            .unwrap_or(self.rungs.len().saturating_sub(1))
    }

    /// Frames stage in rung `tokens`'s regions from now on: the caller has
    /// drained every frame staged in the rung before.
    pub fn set_current(&mut self, tokens: u32) {
        self.current = self.index(tokens);
    }

    /// The rung frames stage in now.
    #[must_use]
    pub fn current(&self) -> usize {
        self.current
    }

    /// Each rung's tokens and the bytes of its rs scratch.
    #[must_use]
    pub fn rs_rooms(&self) -> Vec<(u32, u64)> {
        self.rungs
            .iter()
            .zip(&self.rs)
            .map(|((tokens, _), &bytes)| (*tokens, bytes))
            .collect()
    }

    /// The tokens of the rung frames stage in now: what its rs scratch
    /// holds of the rows a fire's lanes carry in.
    #[must_use]
    pub fn current_tokens(&self) -> u32 {
        self.rungs
            .get(self.current)
            .map_or(0, |(tokens, _)| *tokens)
    }

    /// The staged regions' bytes at rung `index`, every frame's.
    fn io_total(&self, index: usize) -> u64 {
        self.arms * self.io.get(index).copied().map_or(0, io_room)
    }

    /// What lies over rung `index`'s carve under the plane: its staged
    /// regions and its rs scratch.
    fn over_carve(&self, index: usize) -> u64 {
        self.io_total(index) + room(self.rs.get(index).copied().unwrap_or(0))
    }

    /// Where the current rung's rs scratch lies in the span's buffer, and
    /// its bytes.
    #[must_use]
    pub fn rs_region(&self) -> (u64, u64) {
        let bytes = self.rs.get(self.current).copied().unwrap_or(0);
        (
            self.scratch_at_of(self.current) - self.io_total(self.current) - room(bytes),
            bytes,
        )
    }

    /// Where frame `arm`'s staged inputs and readout lie at rung `index` in
    /// the span's buffer, and their bytes: `((inputs, bytes), (readout,
    /// bytes))`.
    #[must_use]
    pub fn regions(&self, index: usize, arm: u64) -> ((u64, u64), (u64, u64)) {
        let (inputs, readout) = self.io.get(index).copied().unwrap_or((0, 0));
        let at =
            self.scratch_at_of(index) - self.io_total(index) + arm * io_room((inputs, readout));
        ((at, inputs), (at + room(inputs), readout))
    }

    /// Where the current rung's kernel scratch plane starts in the span's
    /// buffer.
    #[must_use]
    pub fn scratch_at(&self) -> u64 {
        self.scratch_at_of(self.current)
    }

    /// Where rung `index`'s kernel scratch plane starts in the span's
    /// buffer.
    #[must_use]
    pub fn scratch_at_of(&self, index: usize) -> u64 {
        self.end - self.scratch_room(index)
    }

    /// The pool's buffer, every carve's.
    #[must_use]
    pub fn store(&self) -> &Buffer {
        &self.store
    }

    /// The staged regions' bytes at the widest rung, every frame's.
    #[must_use]
    pub fn io_bytes(&self) -> u64 {
        self.io_total(self.rungs.len().saturating_sub(1))
    }

    /// The rungs, their staged regions laid.
    #[must_use]
    pub fn rung_count(&self) -> usize {
        self.rungs.len()
    }

    /// The whole arena's bytes: the widest carve.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.rungs.last().map_or(0, |(_, map)| map.bytes)
    }

    /// The carve a fire of `rows` takes: the smallest rung that holds its
    /// tokens and lanes, else the whole arena; or the clips' carve that holds
    /// its voxel rows, where that is smaller. What a fire maps is its rows of
    /// every value, wherever they lie: a small clip under a wide carve would
    /// map a heap chunk or more a value.
    #[must_use]
    pub fn carve_for(&self, rows: FireRows) -> &ArenaMap {
        let last = self.rungs.len().saturating_sub(1);
        let at = self
            .rungs
            .iter()
            .position(|(tokens, _)| {
                u64::from(*tokens) >= rows.tokens && u64::from(*tokens) >= rows.lanes
            })
            .unwrap_or(last);
        narrower(&self.rungs[at].1, &self.clips, rows.voxels)
    }

    /// Where a fire's carve starts under the current rung's staged regions
    /// and rs scratch.
    fn carve_top(&self) -> u64 {
        self.scratch_at() - self.over_carve(self.current)
    }

    /// The smallest rung's tokens: where the runtime starts an on-demand
    /// pool's rung.
    #[must_use]
    pub fn floor_tokens(&self) -> u32 {
        self.rungs.first().map_or(1, |(tokens, _)| *tokens)
    }

    /// Where the span ends in its buffer: the plane's end.
    #[must_use]
    pub fn end(&self) -> u64 {
        self.end
    }

    /// The bytes from the range's end a fire of `rows` takes at the current
    /// rung: what lies beyond the arena, the plane, the rung's staged
    /// regions and its carve.
    #[must_use]
    pub fn reach(&self, rows: FireRows) -> u64 {
        self.beyond
            + self.scratch_room(self.current)
            + self.over_carve(self.current)
            + room(self.carve_for(rows).bytes)
    }

    /// The bytes from the span's end a rung of `tokens` takes: the plane,
    /// its staged regions and the carve its widest fire lays.
    #[must_use]
    pub fn rung_reach(&self, tokens: u32) -> u64 {
        let index = self.index(tokens);
        self.beyond
            + self.scratch_room(index)
            + self.over_carve(index)
            + self.rungs.get(index).map_or(0, |(_, map)| room(map.bytes))
    }

    /// The bytes from the span's end the smallest rung takes: the floor a
    /// refused raise falls back to.
    #[must_use]
    pub fn floor_reach(&self) -> u64 {
        self.rung_reach(0)
    }

    /// What a fire of `rows` touches on the GPU at the current rung, in the
    /// span's buffer: its rows of every value its carve lays that some class
    /// of `classes`, its own, reads or writes (a value's rect, as [`carve`]
    /// binds it). Merged and ascending. Its kernel
    /// scratch plane's, its staged regions' and its rs scratch's are the
    /// caller's ([`crate::scratch::Scratch::touched`],
    /// [`crate::inputs::Inputs::touched`], [`crate::rs::Seat::touched`]:
    /// what the fire's kernels were handed of the rung's rs scratch, mapped
    /// once the fire is encoded).
    #[must_use]
    pub fn touched(&self, rows: FireRows, classes: &ClassSet) -> Vec<(u64, u64)> {
        let map = self.carve_for(rows);
        let base = self.carve_top() - room(map.bytes);
        let ranges: Vec<(u64, u64)> = (0..map.placements.len())
            .filter(|&value| !map.live_in[value].disjoint(classes))
            .filter_map(|value| rect(map, ValueId(value as u32), rows))
            .map(|rect| (base + rect.offset, rect.bytes))
            .collect();
        merged(ranges)
    }

    /// A fire's slots: [`Arena::carve_for`]'s carve, laid ending where the
    /// current rung's staged regions start.
    pub fn fire_slots(&self, handles: &Handles, rows: FireRows) -> Result<SlotTable> {
        let map = self.carve_for(rows);
        carve(
            handles,
            &self.store,
            self.carve_top() - room(map.bytes),
            map,
            rows,
        )
    }
}

/// The first of `clips`, ascending, that holds `voxels` rows, where it is
/// smaller than `rung`; else `rung`.
fn narrower<'a>(rung: &'a ArenaMap, clips: &'a [(u64, ArenaMap)], voxels: u64) -> &'a ArenaMap {
    (clips.iter())
        .find(|(rows, _)| voxels <= *rows)
        .map(|(_, map)| map)
        .filter(|map| map.bytes < rung.bytes)
        .unwrap_or(rung)
}

/// `ranges` `(at, bytes)` ascending, those that meet or touch joined and
/// empty ones dropped.
#[must_use]
pub fn merged(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.retain(|&(_, bytes)| bytes > 0);
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (at, bytes) in ranges {
        match out.last_mut() {
            Some((from, len)) if at <= *from + *len => {
                *len = (*len).max(at + bytes - *from);
            }
            _ => out.push((at, bytes)),
        }
    }
    out
}

/// `map`'s rectangles for `fire`, laid from `base` in `store`.
pub fn carve(
    handles: &Handles,
    store: &Buffer,
    base: u64,
    map: &ArenaMap,
    fire: FireRows,
) -> Result<SlotTable> {
    let mut rows: Vec<Option<Tensor>> = Vec::with_capacity(map.placements.len());
    for value in 0..map.placements.len() {
        let value = ValueId(value as u32);
        rows.push(match rect(map, value, fire) {
            Some(rect) => Some(Tensor::new(
                handles.bind(store, base + rect.offset, rect.bytes)?,
                rect.rows,
                rect.width,
                rect.dtype,
            )),
            None => None,
        });
    }
    Ok(SlotTable(rows))
}

#[must_use]
pub fn capacities(map: &ArenaMap) -> Vec<u32> {
    (0..map.placements.len())
        .map(|at| {
            let root = map.root(ValueId(at as u32));
            let Some(poem_compiler::Placement::Arena {
                bytes,
                width,
                dtype,
                ..
            }) = map.placements.get(root.0 as usize)
            else {
                return 0;
            };
            let row = width.saturating_mul(poem_compiler::arena::elem_bytes(*dtype).unwrap_or(0));
            if row == 0 {
                return 0;
            }
            u32::try_from(bytes / row).unwrap_or(u32::MAX)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fire's ranges join where they meet or overlap, ascending, and
    /// empty ones go.
    #[test]
    fn merged_joins_ranges_that_meet() {
        assert_eq!(
            merged(vec![(10, 5), (0, 4), (4, 2), (12, 10), (30, 0), (40, 1)]),
            vec![(0, 6), (10, 12), (40, 1)]
        );
    }

    /// A wider rung whose carve the packer laid in less than a narrower
    /// one's (gpt-oss-20b: 1767 MB at 8192 tokens, 1731 MB at 15025) takes
    /// the narrower's chunks: the runtime's rungs ascend.
    #[test]
    fn a_wider_rung_never_takes_fewer_chunks_than_a_narrower() {
        let map = |bytes| ArenaMap {
            placements: Vec::new(),
            spans: Vec::new(),
            live_in: Vec::new(),
            cover_scratch: Vec::new(),
            bytes,
            classes: None,
        };
        let rungs = vec![
            (256, map(1 << 20)),
            (512, map(3 << 20)),
            (1024, map(2 << 20)),
        ];
        let laid: Vec<u64> = (ascending(rungs.clone()).iter())
            .map(|(_, map)| map.bytes >> 20)
            .collect();
        assert_eq!(laid, [1, 2, 2]);
        let chunks = act_chunks(&rungs, &[0; 3], &[(0, 0); 3], &[0; 3], 1, 1 << 20);
        assert_eq!(
            chunks.iter().map(|&(t, _)| t).collect::<Vec<_>>(),
            vec![256, 512, 1024]
        );
        assert!(chunks.windows(2).all(|p| p[0].1 <= p[1].1), "{chunks:?}");
        assert_eq!(chunks[2].1, chunks[1].1);
    }

    /// A fire takes the narrowest clips' carve its voxel rows fit, and its
    /// rung's where that is smaller.
    #[test]
    fn a_small_clip_takes_a_small_carve() {
        let map = |bytes| ArenaMap {
            placements: Vec::new(),
            spans: Vec::new(),
            live_in: Vec::new(),
            cover_scratch: Vec::new(),
            bytes,
            classes: None,
        };
        let clips = [(256, map(10)), (1024, map(40))];
        let taken = |rung, voxels| narrower(&map(rung), &clips, voxels).bytes;
        assert_eq!(
            [0, 256, 257, 1025].map(|voxels| taken(100, voxels)),
            [10, 10, 40, 100]
        );
        assert_eq!(taken(5, 256), 5);
    }
}
