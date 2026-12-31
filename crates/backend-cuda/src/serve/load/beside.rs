//! What a load lays in the activation's span beside a fire's working set:
//! the inputs' slab and the runs that follow it (`Shell::staged_runs`),
//! asked of a plan by the words the load lays them by.

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::inputs::Asks;
use crate::store::PoolTables;

/// What a trace and its plan stage a fire, whatever its top.
pub(super) struct StagedOf {
    seats: Vec<poem_exec::feeds::Seat>,
    streams: Vec<Option<u32>>,
    windows: usize,
    regions: usize,
    runs: u32,
    gathered: usize,
    selections: usize,
    group_mask_feeds: usize,
    masked: bool,
    /// A wide class stages a mask plane for lanes stating none.
    wide: bool,
    mrope: bool,
    marks: bool,
    ends: bool,
}

impl StagedOf {
    pub(super) fn of(trace: &poem_ir::Trace, compiled: &CompiledModel) -> StagedOf {
        let feeds = Feeds::of(trace, compiled);
        let wide = !wide_classes(trace, compiled).is_empty();
        let reads = |input: poem_ir::RuntimeInput| {
            (trace.values.iter())
                .any(|decl| matches!(&decl.def, poem_ir::Def::Input(read) if *read == input))
        };
        StagedOf {
            seats: feeds.seats(),
            streams: schedule_streams(trace, compiled),
            windows: crate::window::Seats::of(compiled).total(),
            regions: compiled.template().len(),
            runs: poem_exec::fire::max_runs(compiled),
            gathered: poem_exec::fire::fragmentable(compiled),
            selections: feeds.selections.len(),
            group_mask_feeds: crate::exports::stated_feeds(trace, &feeds.ragged).len(),
            masked: wide || !crate::exports::mask_reading_classes(trace, compiled).is_empty(),
            wide,
            mrope: reads(poem_ir::RuntimeInput::MropePositions),
            marks: reads(poem_ir::RuntimeInput::ImageMarks),
            ends: reads(poem_ir::RuntimeInput::PictureEnds),
        }
    }

    /// The inputs of a load of `budget` over `paging`, its pool's tables
    /// `tables`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn asks<'a>(
        &'a self,
        budget: &'a Budget,
        fire_lanes: u32,
        paging: Paging,
        facts: &'a kv::Facts,
        (device, toggles): (
            crate::kernels_cuda::attn::plan::Device,
            crate::kernels_cuda::attn::plan::Toggles,
        ),
        runahead: engine::runahead::Runahead,
        patch: Option<crate::inputs::PatchSeat>,
        tables: PoolTables,
        mask_allowance: u64,
    ) -> Asks<'a> {
        Asks {
            budget,
            fire_lanes,
            paging,
            page_tables: tables.page_tables,
            facts,
            windows: self.windows,
            regions: self.regions,
            runs: self.runs,
            gathered: self.gathered,
            device,
            toggles,
            runahead,
            patch,
            mrope: self.mrope,
            marks: self.marks,
            ends: self.ends,
            seats: &self.seats,
            selections: self.selections,
            masked: self.masked,
            schedule_streams: &self.streams,
            state_ids: tables.ids_a_lane,
            // A beam's fork copies a page's rows of every kv plane the pool
            // holds, and a hybrid's a page's first rows of each buffered
            // plane (`Pools::page_planes`, `store::rs::Buffers::page_planes`).
            rs_page_tokens: tables.rs.map(|(tokens, _)| tokens),
            kv_planes: tables.kv_planes,
            rs_planes: tables.rs.map_or(0, |(_, planes)| planes),
            // A stretch a packing an attention stating a mask reads.
            group_mask_feeds: self.group_mask_feeds,
            // A fire's beam work names no more pages than the pool seats.
            seatable: tables.seatable,
            // The lanes stating masks are held to an allowance, the runtime
            // cutting a pass to it; a wide class stages a plane for lanes
            // stating none, which the runtime does not count.
            mask_allowance: (!self.wide).then_some(mask_allowance),
        }
    }
}

/// The patches a fire of `ladder` stages, where `trace` reads any.
pub(super) fn patch_seat(
    trace: &poem_ir::Trace,
    ladder: Option<&poem_compiler::PatchLadder>,
) -> Option<crate::inputs::PatchSeat> {
    let ladder = ladder?;
    trace.values.iter().find_map(|decl| {
        let (
            poem_ir::Def::Input(poem_ir::RuntimeInput::Patches),
            poem_ir::Ty::Tensor { shape, dtype },
        ) = (&decl.def, &decl.ty)
        else {
            return None;
        };
        let width: u64 = shape
            .iter()
            .skip(1)
            .map(|dim| match dim {
                poem_ir::Dim::Const(n) => *n,
                _ => 1,
            })
            .product();
        let element = poem_compiler::arena::elem_bytes(*dtype).unwrap_or(0);
        Some(crate::inputs::PatchSeat {
            rows: u64::from(ladder.max_patches),
            row_bytes: width * element,
            images: u64::from(ladder.max_images),
            dtype: *dtype,
        })
    })
}

/// What the staged runs take of the room a fit leaves its pool, past what
/// the fit counts of them in its working set (the attention's workspaces,
/// `counted`, which lie in the inputs' slab): the inputs' slab, the
/// recurrences' fold predicates and the guests' samplers' lane arenas, each
/// to [`INPUTS_ALIGN`]. The readout's indices are [`readout_indices`]; the
/// voxel inputs' store is the fit's seat.
pub(super) fn staged_beside(inputs: u64, counted: u64, predicates: u64, arenas: u64) -> u64 {
    [inputs, predicates, arenas]
        .map(|bytes| bytes.next_multiple_of(INPUTS_ALIGN))
        .iter()
        .sum::<u64>()
        .saturating_sub(counted)
}

#[cfg(test)]
mod tests {
    use super::{INPUTS_ALIGN, staged_beside};

    /// The workspaces a fit counts in its working set lie in the inputs'
    /// slab: they are taken once. Each run starts at a run's place.
    #[test]
    fn a_staged_run_is_counted_once_from_its_place() {
        let slab = 8 * INPUTS_ALIGN;
        assert_eq!(staged_beside(slab, INPUTS_ALIGN, 1, 1), slab + INPUTS_ALIGN);
    }
}
