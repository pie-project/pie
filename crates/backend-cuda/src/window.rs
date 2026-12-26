use std::cell::Cell;

use crate::device::conditional::Kind;
use crate::device::graph::Event;
use crate::kernels_cuda::Tensor;
use poem_compiler::{CompiledModel, Lowering, Phase, Region};
use poem_exec::fire::{EventId, MaskSpan, Sink, WindowTable, fallback};
use poem_exec::store::check::{self, rebase};
use poem_ir::{Dtype, Trace};

use crate::error::{Fault, Result};
use crate::store::kv::Geometry;

#[derive(Debug, Clone)]
pub struct Window {
    pub spans: poem_ir::PerAxis<MaskSpan>,
    pub indptr_host: Vec<i32>,
    pub indptr: Tensor,

    pub segments_host: Vec<i32>,
    pub segments: Tensor,
    pub segment_cap: u32,
    pub gathered: Option<Gathered>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowShape {
    Interval,
    Gathered,
    Grouped,
}

impl Window {
    #[must_use]
    pub fn on(&self, axis: poem_ir::RowAxis) -> MaskSpan {
        self.spans[axis]
    }

    #[must_use]
    pub fn span(&self) -> MaskSpan {
        self.spans[poem_ir::RowAxis::PRIMARY]
    }

    #[must_use]
    pub fn shape(&self) -> WindowShape {
        if self.segs() != 0 {
            WindowShape::Grouped
        } else if self.gathered.is_some() {
            WindowShape::Gathered
        } else {
            WindowShape::Interval
        }
    }

    #[must_use]
    pub fn is_interval(&self) -> bool {
        matches!(self.shape(), WindowShape::Interval)
    }

    #[must_use]
    pub fn is_whole(&self, total: u32) -> bool {
        let span = self.span();
        span.row_offset == 0 && span.rows >= total && self.is_interval()
    }

    #[must_use]
    pub fn segs(&self) -> u32 {
        self.segments_host.len() as u32 / 2
    }

    #[must_use]
    pub fn segment_rows(&self) -> u32 {
        self.segments_host
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| pair[1].max(0) as u32)
            .max()
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
pub struct Gathered {
    pub runs: Vec<MaskSpan>,
    pub rows_host: Vec<i32>,
    pub rows: Tensor,
    pub page_tables: Vec<GatheredTable>,
    /// The window's lanes' entries of the fire's masks, where the fire
    /// stages them: a mask is per-lane data, gathered as the page tables are.
    pub mask: Option<GatheredMask>,
}

/// A gathered window's mask entries, each lane's byte offset into the fire's
/// bits (unchanged: the bits stay where the fire staged them) and its word.
#[derive(Debug, Clone)]
pub struct GatheredMask {
    pub indptr_host: Vec<i64>,
    pub origin_host: Vec<u32>,
    pub indptr: Tensor,
    pub origin: Tensor,
}

#[derive(Debug, Clone)]
pub struct GatheredTable {
    pub page_indptr_host: Vec<i32>,
    pub page_indices_host: Vec<i32>,
    pub last_page_lens_host: Vec<i32>,
    pub kv_len_host: Vec<i32>,
    pub page_indptr: Tensor,
    pub page_indices: Tensor,
    pub last_page_lens: Tensor,
    pub kv_len: Tensor,
}

#[derive(Debug, Clone, Copy)]
pub struct Copies<'a> {
    pub bucket: u32,
    pub enabled: bool,
    pub page_tables: &'a [Geometry],
    /// The fire's mask entries (`mask::Staged`'s offsets and words), where
    /// it stages them: a copied window carries its lanes'.
    pub mask: Option<(&'a [i64], &'a [u32])>,
}

impl Copies<'_> {
    #[must_use]
    pub fn off() -> Copies<'static> {
        Copies {
            bucket: 0,
            enabled: false,
            page_tables: &[],
            mask: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Slots {
    stride: u64,
    slots: u64,
    gathered: u64,
    gathered_stride: u64,
}

#[must_use]
pub const fn lane_capacity(max_lanes: u32) -> u32 {
    max_lanes.saturating_mul(2)
}

impl Slots {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        classes: usize,
        lanes: u64,
        segs: u32,
        gathered: usize,
        rows: u64,
        page_tables: usize,
        pages: u64,
        masked: bool,
    ) -> Slots {
        // A gathered window's mask entries: an 8-byte offset (two words,
        // one more to align them) and a word a lane.
        let mask = if masked { 3 * lanes + 3 } else { 0 };
        Slots {
            stride: lanes + 1 + 2 * u64::from(segs.max(1)),
            slots: (classes * (classes + 1) / 2 + 1 + gathered) as u64,
            gathered: gathered as u64,
            gathered_stride: rows + page_tables as u64 * (3 * lanes + 1 + pages) + mask,
        }
    }

    #[must_use]
    pub fn stride(&self) -> u64 {
        self.stride
    }

    #[must_use]
    pub fn tail(&self) -> u64 {
        self.slots * self.stride
    }

    #[must_use]
    pub fn at(&self, slot: usize) -> u64 {
        slot as u64 * self.stride
    }

    #[must_use]
    pub fn gathered_at(&self, which: u64) -> u64 {
        self.tail() + which * self.gathered_stride
    }

    #[must_use]
    pub fn words(&self) -> u64 {
        self.gathered_at(self.gathered)
    }

    #[must_use]
    pub fn fits(&self, words: u64) -> bool {
        words <= self.stride
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Seat {
    regions: u64,
    runs: u64,
}

impl Seat {
    pub const WORDS: u64 = 4;

    #[must_use]
    pub fn new(regions: u64, runs: u64) -> Seat {
        Seat { regions, runs }
    }

    #[must_use]
    pub fn words(&self) -> u64 {
        self.regions * self.runs * Self::WORDS
    }

    #[must_use]
    pub fn at(&self, region: u32, run: u32) -> Option<u64> {
        let (region, run) = (u64::from(region), u64::from(run));
        if region >= self.regions || run >= self.runs {
            return None;
        }
        Some((region * self.runs + run) * Self::WORDS)
    }

    #[must_use]
    pub fn bytes_at(&self, region: u32, run: u32) -> Option<u64> {
        self.at(region, run).map(|at| at * 4)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Windows {
    windows: Vec<Window>,
    runs: Vec<u32>,
    of_region: Vec<(u32, u32)>,
    axes: Vec<poem_ir::RowAxis>,
    /// Regions whose covers unconditionally require `ExecCapability::EagerOnly`
    /// (`CompiledModel::template()[i].eager_only`): always admitted as `Admit::Island`.
    eager_only: Vec<bool>,
    /// Per-region single-token regime determined from `region.mask` and
    /// `Builtin::SingleToken`: `Some(true)` if all classes in the region are
    /// single-token decode, `Some(false)` if all are multi-token prefill,
    /// `None` if mixed or `SingleToken` is absent.
    step_regime: Vec<Option<bool>>,
    slots: Slots,

    live_words: Vec<u32>,
    seat: Seat,
    live_base: u64,

    qo_absolute_host: Vec<i32>,
    qo_absolute_base: u64,
    qo_absolute_lanes: u32,
}

/// What this engine's copy of a window carries: every row of its lanes,
/// moved by width, and their masks.
const CARRIES: poem_compiler::copy::Carries = poem_compiler::copy::Carries {
    masks: true,
    read_ints: true,
    every_dtype: true,
};

/// Whether a copied window can carry `region`'s values.
pub(crate) fn copyable(trace: &Trace, region: &Region) -> bool {
    poem_compiler::copy::carried(trace, region.nodes.clone(), CARRIES)
}

/// Whether every region of `compiled` windows over `tables`: its mask in one
/// run of each side axis it reads ([`fallback::side_span`]), and in no more
/// runs of its own than it may take ([`fallback::own_runs_refused`]), the
/// checks [`Windows::of`] makes, asked before a fire seats anything. A
/// refusal names the classes that break the run ([`fallback::breaking`]).
pub(crate) fn lays_whole(
    trace: &Trace,
    compiled: &CompiledModel,
    tables: poem_ir::PerAxis<&WindowTable>,
) -> Result<()> {
    let mut spans: Vec<MaskSpan> = Vec::new();
    for (at, region) in compiled.template().iter().enumerate() {
        let own = compiled.axis_of(at);
        let refused = |axis: poem_ir::RowAxis, runs: usize, promised: Option<u32>| {
            Err(Fault::Fragmented {
                region: at as u32,
                runs,
                promised,
                classes: fallback::breaking(tables[axis], &region.mask),
                lanes: Vec::new(),
            })
        };
        for side in [poem_ir::RowAxis::Patches, poem_ir::RowAxis::Voxels] {
            if let Err(runs) = fallback::side_runs(trace, tables[side], region, side, &mut spans) {
                return refused(side, runs, None);
            }
        }
        tables[own].spans_into(&region.mask, &mut spans);
        let runs = spans.len();
        if let Some(promised) = fallback::own_runs_refused(compiled, own, region, runs) {
            return refused(own, runs, promised);
        }
    }
    Ok(())
}

impl Windows {
    pub fn of(
        trace: &Trace,
        compiled: &CompiledModel,
        tables: poem_ir::PerAxis<&WindowTable>,
        indptr_host: &[i32],
        copies: Copies<'_>,
        slots: Slots,
    ) -> Result<Windows> {
        let mut windows: Vec<Window> = Vec::new();
        let mut runs: Vec<u32> = Vec::with_capacity(compiled.template().len());
        let mut of_region: Vec<(u32, u32)> = Vec::with_capacity(compiled.template().len());
        let mut axes: Vec<poem_ir::RowAxis> = Vec::with_capacity(compiled.template().len());
        let mut eager_only: Vec<bool> = Vec::with_capacity(compiled.template().len());
        let mut step_regime: Vec<Option<bool>> = Vec::with_capacity(compiled.template().len());
        let scalar_one_bit = trace
            .facts
            .scalar_axes
            .iter()
            .find(|a| {
                a.field == poem_ir::ScalarField::LaneTokens
                    && a.cutpoints.first().copied() == Some(1)
            })
            .and_then(|_| {
                trace.facts.table.iter().position(|f| {
                    *f == poem_ir::Fact::ScalarInterval {
                        field: poem_ir::ScalarField::LaneTokens,
                        index: 0,
                    }
                })
            });
        let has_single_token =
            trace.facts.holds(u64::MAX, poem_ir::Builtin::SingleToken) || scalar_one_bit.is_some();
        let mut spans: Vec<MaskSpan> = Vec::new();
        let segment_cap = fallback::max_runs(compiled);

        for (at, region) in compiled.template().iter().enumerate() {
            let axis = compiled.axis_of(at);
            axes.push(axis);
            eager_only.push(region.eager_only);
            let regime = if has_single_token {
                let mut any_step = false;
                let mut any_multi = false;
                for class in region.mask.iter() {
                    if let Some(c) = compiled.classes.classes.get(class) {
                        let is_step = trace.facts.holds(c.word(), poem_ir::Builtin::SingleToken)
                            || scalar_one_bit.is_some_and(|bit| c.word() & (1u64 << bit) != 0);
                        if is_step {
                            any_step = true;
                        } else {
                            any_multi = true;
                        }
                    }
                }
                match (any_step, any_multi) {
                    (true, false) => Some(true),
                    (false, true) => Some(false),
                    _ => None,
                }
            } else {
                None
            };
            step_regime.push(regime);
            tables[axis].spans_into(&region.mask, &mut spans);
            let side = |axis: poem_ir::RowAxis| {
                fallback::side_span(trace, tables[axis], region, axis).map_err(|runs| {
                    Fault::Fragmented {
                        region: at as u32,
                        runs,
                        promised: None,
                        classes: fallback::breaking(tables[axis], &region.mask),
                        lanes: Vec::new(),
                    }
                })
            };
            let patch = side(poem_ir::RowAxis::Patches)?;
            let voxel = side(poem_ir::RowAxis::Voxels)?;
            let mut segments_host: Vec<i32> = Vec::new();
            if spans.len() > 1 {
                if let Some(promised) =
                    fallback::own_runs_refused(compiled, axis, region, spans.len())
                {
                    return Err(Fault::Fragmented {
                        region: at as u32,
                        runs: spans.len(),
                        promised,
                        classes: fallback::breaking(tables[axis], &region.mask),
                        lanes: Vec::new(),
                    });
                }
                if fallback::grouped(compiled, axis, region.nodes.clone()) {
                    let union = union_of(&spans);
                    segments_host = spans
                        .iter()
                        .flat_map(|span| {
                            [
                                (span.row_offset - union.row_offset) as i32,
                                span.rows as i32,
                            ]
                        })
                        .collect();
                    spans.clear();
                    spans.push(union);
                }
            }
            if spans.is_empty() {
                spans.push(MaskSpan::default());
            }

            if spans.len() > 1
                && copies.enabled
                && fallback::copies(compiled, axis, &region.mask, copies.bucket)
                && copyable(trace, region)
            {
                let mut gathered = gather_of(&spans, indptr_host, copies.page_tables, copies.mask);
                gathered.spans[poem_ir::RowAxis::Patches] = patch;
                gathered.spans[poem_ir::RowAxis::Voxels] = voxel;
                seats(slots, &gathered)?;
                of_region.push((runs.len() as u32, 1));
                runs.push(insert(&mut windows, gathered));
                continue;
            }

            of_region.push((runs.len() as u32, spans.len() as u32));
            for &span in &spans {
                let window = Window {
                    spans: poem_ir::PerAxis::new([span, patch, voxel]),
                    indptr_host: match axis {
                        poem_ir::RowAxis::Tokens => rebase(indptr_host, span)?,
                        poem_ir::RowAxis::Patches | poem_ir::RowAxis::Voxels => Vec::new(),
                    },
                    indptr: Tensor::new(0, 0, 1, Dtype::I32),
                    gathered: None,
                    segments_host: segments_host.clone(),
                    segments: Tensor::new(0, 0, 2, Dtype::I32),
                    segment_cap,
                };
                seats(slots, &window)?;
                runs.push(insert(&mut windows, window));
            }
        }

        let mut table = Windows {
            windows,
            runs,
            of_region,
            axes,
            eager_only,
            step_regime,
            slots,
            live_words: Vec::new(),
            seat: Seat::default(),
            live_base: 0,
            qo_absolute_host: indptr_host.to_vec(),
            qo_absolute_base: 0,
            qo_absolute_lanes: 0,
        };
        table.fill_live();
        Ok(table)
    }

    fn fill_live(&mut self) {
        let seat = Seat::new(self.of_region.len() as u64, u64::from(self.max_runs()));
        let mut live = vec![0u32; seat.words() as usize];
        for region in 0..self.of_region.len() as u32 {
            for run in 0..self.runs(region) {
                let Some(at) = seat.at(region, run) else {
                    continue;
                };
                let at = at as usize;
                let span = self.at(region, run).span();
                live[at] = span.rows;
                live[at + 1] = span.row_offset;
                live[at + 2] = span.lanes;
                live[at + 3] = span.lane_offset;
            }
        }
        self.live_words = live;
        self.seat = seat;
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.windows.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    /// Every window's span on the primary axis, whatever region runs it.
    pub fn spans(&self) -> impl Iterator<Item = MaskSpan> + '_ {
        self.windows.iter().map(Window::span)
    }

    /// Every window's vectors at the words its slot is carved at, the gaps
    /// zero. A first pass finds the table's length, a second writes it in
    /// place into one zeroed buffer of exactly that length, not grown a
    /// resize at a time: a fresh prompt's table spans megabytes of carve,
    /// and each growth moved and faulted it again. (The carve's own bound,
    /// `Slots::words`, is far past what a table reaches, and zeroing it
    /// cost more than the growth.)
    #[must_use]
    pub fn packed(&self) -> Vec<i32> {
        struct Out {
            words: Vec<i32>,
            len: usize,
            write: bool,
        }
        impl Out {
            fn open(&mut self, at: u64) {
                let at = at as usize;
                assert!(
                    self.len <= at,
                    "a window's vectors overran the stride they were carved at"
                );
                if self.len < at {
                    if self.write && self.words.len() < at {
                        self.words.resize(at, 0);
                    }
                    self.len = at;
                }
            }
            fn put(&mut self, src: &[i32]) {
                let end = self.len + src.len();
                if !self.write {
                    self.len = end;
                    return;
                }
                if self.words.len() < end {
                    self.words.resize(end, 0);
                }
                self.words[self.len..end].copy_from_slice(src);
                self.len = end;
            }
        }
        let lay = |out: &mut Out| {
            for (slot, window) in self.windows.iter().enumerate() {
                out.open(self.slots.at(slot));
                out.put(&window.indptr_host);
                out.put(&window.segments_host);
            }
            assert!(
                self.windows.iter().enumerate().all(|(slot, window)| {
                    let words = (window.indptr_host.len() + window.segments_host.len()) as u64;
                    self.slots.fits(words) && self.slots.at(slot) < self.slots.tail()
                }),
                "the packed window layout does not fit the carve it was reserved in",
            );
            out.open(self.slots.tail());
            for (which, gathered) in self
                .windows
                .iter()
                .filter_map(|window| window.gathered.as_ref())
                .enumerate()
            {
                out.open(self.slots.gathered_at(which as u64));
                out.put(&gathered.rows_host);
                for table in &gathered.page_tables {
                    out.put(&table.page_indptr_host);
                    out.put(&table.page_indices_host);
                    out.put(&table.last_page_lens_host);
                    out.put(&table.kv_len_host);
                }
                if let Some(mask) = &gathered.mask {
                    // The offsets 8-byte aligned, two words each.
                    let even = out.len.next_multiple_of(2);
                    out.open(even as u64);
                    for &offset in &mask.indptr_host {
                        out.put(&[offset as i32, (offset >> 32) as i32]);
                    }
                    for &word in &mask.origin_host {
                        out.put(&[word as i32]);
                    }
                }
            }
        };
        let mut sizing = Out {
            words: Vec::new(),
            len: 0,
            write: false,
        };
        lay(&mut sizing);
        let mut out = Out {
            words: vec![0; sizing.len],
            len: 0,
            write: true,
        };
        lay(&mut out);
        let Out { mut words, len, .. } = out;
        words.truncate(len);
        words
    }

    /// `packed` as it was first written, grown a resize at a time: the
    /// oracle the in-place writer is held to.
    #[cfg(test)]
    fn packed_reference(&self) -> Vec<i32> {
        let mut out: Vec<i32> = Vec::new();
        let open = |out: &mut Vec<i32>, at: u64| {
            let at = at as usize;
            assert!(
                out.len() <= at,
                "a window's vectors overran the stride they were carved at"
            );
            if out.len() < at {
                out.resize(at, 0);
            }
        };
        for (slot, window) in self.windows.iter().enumerate() {
            open(&mut out, self.slots.at(slot));
            out.extend_from_slice(&window.indptr_host);
            out.extend_from_slice(&window.segments_host);
        }
        assert!(
            self.windows.iter().enumerate().all(|(slot, window)| {
                let words = (window.indptr_host.len() + window.segments_host.len()) as u64;
                self.slots.fits(words) && self.slots.at(slot) < self.slots.tail()
            }),
            "the packed window layout does not fit the carve it was reserved in",
        );
        open(&mut out, self.slots.tail());
        for (which, gathered) in self
            .windows
            .iter()
            .filter_map(|window| window.gathered.as_ref())
            .enumerate()
        {
            open(&mut out, self.slots.gathered_at(which as u64));
            out.extend_from_slice(&gathered.rows_host);
            for table in &gathered.page_tables {
                out.extend_from_slice(&table.page_indptr_host);
                out.extend_from_slice(&table.page_indices_host);
                out.extend_from_slice(&table.last_page_lens_host);
                out.extend_from_slice(&table.kv_len_host);
            }
            if let Some(mask) = &gathered.mask {
                // The offsets 8-byte aligned, two words each.
                let even = out.len().next_multiple_of(2);
                open(&mut out, even as u64);
                for &offset in &mask.indptr_host {
                    out.push(offset as i32);
                    out.push((offset >> 32) as i32);
                }
                out.extend(mask.origin_host.iter().map(|&word| word as i32));
            }
        }
        out
    }

    pub fn bind(&mut self, base: u64) {
        let slots = self.slots;
        let take = |at: &mut u64, entries: usize, cols: u32| {
            let here = *at;
            *at += entries as u64 * 4;
            Tensor::new(here, entries as u32 / cols.max(1), cols, Dtype::I32)
        };
        for (slot, window) in self.windows.iter_mut().enumerate() {
            let mut at = base + slots.at(slot) * 4;
            window.indptr = take(&mut at, window.indptr_host.len(), 1);
            window.segments = take(&mut at, window.segments_host.len(), 2);
        }
        for (which, gathered) in self
            .windows
            .iter_mut()
            .filter_map(|window| window.gathered.as_mut())
            .enumerate()
        {
            let mut at = base + slots.gathered_at(which as u64) * 4;
            gathered.rows = take(&mut at, gathered.rows_host.len(), 1);
            for table in &mut gathered.page_tables {
                table.page_indptr = take(&mut at, table.page_indptr_host.len(), 1);
                table.page_indices = take(&mut at, table.page_indices_host.len(), 1);
                table.last_page_lens = take(&mut at, table.last_page_lens_host.len(), 1);
                table.kv_len = take(&mut at, table.kv_len_host.len(), 1);
            }
            if let Some(mask) = &mut gathered.mask {
                at = (at - base).next_multiple_of(8) + base;
                let lanes = mask.origin_host.len() as u32;
                mask.indptr = Tensor::new(at, lanes + 1, 1, Dtype::I64);
                at += u64::from(lanes + 1) * 8;
                mask.origin = Tensor::new(at, lanes, 1, Dtype::U32);
            }
        }
    }

    #[must_use]
    pub fn slots(&self) -> Slots {
        self.slots
    }

    #[must_use]
    pub fn live(&self) -> &[u32] {
        &self.live_words
    }

    pub fn bind_live(&mut self, base: Option<u64>) {
        self.live_base = base.unwrap_or(0);
    }

    #[must_use]
    pub fn qo_absolute_host(&self) -> &[i32] {
        &self.qo_absolute_host
    }

    pub fn bind_qo_absolute(&mut self, base: Option<u64>) {
        self.qo_absolute_base = base.unwrap_or(0);
    }

    pub fn stage_qo_absolute(&mut self, lanes: u32) {
        self.qo_absolute_lanes = self.qo_absolute_lanes.max(lanes);
    }

    #[must_use]
    pub fn qo_absolute(&self) -> Option<Tensor> {
        if self.qo_absolute_base == 0 || self.qo_absolute_host.is_empty() {
            return None;
        }
        Some(Tensor::new(
            self.qo_absolute_base,
            (self.qo_absolute_lanes + 1).max(self.qo_absolute_host.len() as u32),
            1,
            Dtype::I32,
        ))
    }

    #[must_use]
    pub fn live_at(&self, region: u32, run: u32) -> u64 {
        if self.live_base == 0 {
            return 0;
        }
        self.seat
            .bytes_at(region, run)
            .map_or(0, |at| self.live_base + at)
    }

    #[must_use]
    pub fn runs(&self, region: u32) -> u32 {
        self.of_region.get(region as usize).map_or(0, |held| held.1)
    }

    #[must_use]
    pub fn launches(&self) -> u32 {
        self.of_region.iter().map(|&(_, runs)| runs.max(1)).sum()
    }

    #[must_use]
    pub fn copied(&self) -> u32 {
        self.of_region
            .iter()
            .filter(|&&(start, _)| {
                self.runs
                    .get(start as usize)
                    .and_then(|&index| self.windows.get(index as usize))
                    .is_some_and(|window| window.gathered.is_some())
            })
            .count() as u32
    }

    #[must_use]
    pub fn max_runs(&self) -> u32 {
        self.of_region
            .iter()
            .map(|&(_, runs)| runs)
            .max()
            .unwrap_or(1)
            .max(1)
    }

    #[must_use]
    pub fn at(&self, region: u32, run: u32) -> &Window {
        self.of_region
            .get(region as usize)
            .filter(|&&(_, runs)| run < runs)
            .and_then(|&(start, _)| self.runs.get((start + run) as usize))
            .and_then(|index| self.windows.get(*index as usize))
            .unwrap_or_else(|| {
                panic!(
                    "region {region} has no run {run}; this fire cut it into {} \
                     over a template of {}",
                    self.runs(region),
                    self.of_region.len()
                )
            })
    }

    #[must_use]
    pub fn covers_fire(&self, rows: u32) -> bool {
        (0..self.of_region.len() as u32).all(|region| {
            (0..self.runs(region)).all(|run| {
                let window = self.at(region, run);
                window.span().rows == 0 || window.is_whole(rows)
            })
        })
    }

    #[must_use]
    pub fn covers_fire_shifted(&self, rows: u32, shifted: &[bool], lane_shifted: &[bool]) -> bool {
        (0..self.of_region.len() as u32).all(|region| {
            self.admit_axes(
                region,
                poem_ir::PerAxis::new([rows, 0, 0]),
                shifted,
                lane_shifted,
                Staging::NONE,
            ) == Admit::Captured
        })
    }

    #[must_use]
    pub fn admits(&self, rows: u32, shifted: &[bool], lane_shifted: &[bool]) -> Vec<Admit> {
        self.admits_axes(
            poem_ir::PerAxis::new([rows, 0, 0]),
            shifted,
            lane_shifted,
            Staging::NONE,
        )
    }

    #[must_use]
    pub fn admits_axes(
        &self,
        totals: poem_ir::PerAxis<u32>,
        shifted: &[bool],
        lane_shifted: &[bool],
        staging: Staging<'_>,
    ) -> Vec<Admit> {
        (0..self.of_region.len() as u32)
            .map(|region| self.admit_axes(region, totals, shifted, lane_shifted, staging))
            .collect()
    }

    #[must_use]
    pub fn axis_of(&self, region: u32) -> poem_ir::RowAxis {
        self.axes
            .get(region as usize)
            .copied()
            .unwrap_or(poem_ir::RowAxis::Tokens)
    }

    #[must_use]
    pub fn step_regime(&self, region: u32) -> Option<bool> {
        self.step_regime.get(region as usize).copied().flatten()
    }

    #[must_use]
    fn admit_axes(
        &self,
        region: u32,
        totals: poem_ir::PerAxis<u32>,
        shifted: &[bool],
        lane_shifted: &[bool],
        staging: Staging<'_>,
    ) -> Admit {
        if self.axis_of(region) == poem_ir::RowAxis::Voxels {
            return Admit::Island;
        }
        // Axiom 4.1: an EagerOnly cover with no CaptureSafe fallback is never
        // placed inside a captured CUDA Graph, nor is a host-staged collective.
        if self
            .eager_only
            .get(region as usize)
            .copied()
            .unwrap_or(false)
            || staging
                .always
                .get(region as usize)
                .copied()
                .unwrap_or(false)
        {
            return Admit::Island;
        }
        // A staging attention at a prefill's width launches eagerly: what it
        // stages is sized by this fire's page tables (`regions_staging`).
        if staging.from > 0
            && staging
                .regions
                .get(region as usize)
                .copied()
                .unwrap_or(false)
            && (0..self.runs(region)).any(|run| self.at(region, run).span().rows >= staging.from)
        {
            return Admit::Island;
        }
        let moves = shifted.get(region as usize).copied().unwrap_or(false);
        let finds_its_lane = lane_shifted.get(region as usize).copied().unwrap_or(false);
        let total = totals[self.axis_of(region)];
        let held = (0..self.runs(region)).all(|run| {
            let window = self.at(region, run);
            let span = window.span();
            let admitted = span.rows == 0
                || (window.is_interval()
                    && (moves || (span.row_offset == 0 && span.rows >= total))
                    && (finds_its_lane || (span.lane_offset == 0 && span.rows >= total)));
            if !admitted && crate::serve::diag::on().arm_trace {
                eprintln!(
                    "[admit] region {region} run {run} islands: rows={} row_offset={} lanes={} \
                     lane_offset={} of {total}, interval={}, moves={moves}, \
                     finds_its_lane={finds_its_lane}, segments={}",
                    span.rows,
                    span.row_offset,
                    span.lanes,
                    span.lane_offset,
                    window.is_interval(),
                    window.segs()
                );
            }
            admitted
        });
        if held { Admit::Captured } else { Admit::Island }
    }
}

/// The regions whose DeepSeek attention stages its quantized rows
/// (`exports::regions_staging`), and the rows from which it does
/// (`kernel.sdpa.compressed_prefill_from`; 0: none does).
#[derive(Debug, Clone, Copy)]
pub struct Staging<'a> {
    pub regions: &'a [bool],
    pub from: u32,
    /// Regions that must always execute as an [`Admit::Island`] regardless of
    /// row count (e.g., host-bridged `comm` PP/TP collective boundaries).
    pub always: &'a [bool],
}

impl Staging<'_> {
    pub const NONE: Staging<'static> = Staging {
        regions: &[],
        from: 0,
        always: &[],
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admit {
    Captured,
    Island,
}

pub fn no_schedule_straddles_its_readers(trace: &Trace, compiled: &CompiledModel) -> Result<()> {
    Ok(check::no_schedule_straddles_its_readers(trace, compiled)?)
}

pub fn no_grouped_window_is_also_a_prepare_window(compiled: &CompiledModel) -> Result<()> {
    for (at, region) in compiled.template().iter().enumerate() {
        if !fallback::grouped(compiled, compiled.axis_of(at), region.nodes.clone()) {
            continue;
        }
        let Some(builder) = compiled
            .template()
            .iter()
            .find(|other| other.phase == Phase::Prepare && other.mask == region.mask)
        else {
            continue;
        };
        return Err(Fault::Straddled {
            value: builder.nodes.start,
            node: region.nodes.start,
            planned: format!("{:?}", builder.mask.iter().collect::<Vec<_>>()),
            consumed: format!("{:?}", region.mask.iter().collect::<Vec<_>>()),
        });
    }
    Ok(())
}

fn union_of(spans: &[MaskSpan]) -> MaskSpan {
    let first = spans.first().copied().unwrap_or_default();
    let last = spans.last().copied().unwrap_or_default();
    MaskSpan {
        row_offset: first.row_offset,
        rows: (last.row_offset + last.rows) - first.row_offset,
        lane_offset: first.lane_offset,
        lanes: (last.lane_offset + last.lanes) - first.lane_offset,
    }
}

fn seats(slots: Slots, window: &Window) -> Result<()> {
    let words = (window.indptr_host.len() + window.segments_host.len()) as u64;
    if !slots.fits(words) {
        return Err(Fault::Ceiling {
            what: "one window slot's staged words",
            need: words,
            have: slots.stride(),
        });
    }
    Ok(())
}

fn insert(windows: &mut Vec<Window>, window: Window) -> u32 {
    let same = |held: &Window| {
        held.spans == window.spans
            && held.segments_host == window.segments_host
            && held.gathered.as_ref().map(|g| &g.runs) == window.gathered.as_ref().map(|g| &g.runs)
    };
    let index = match windows.iter().position(same) {
        Some(index) => index,
        None => {
            windows.push(window);
            windows.len() - 1
        }
    };
    index as u32
}

fn gather_of(
    runs: &[MaskSpan],
    indptr_host: &[i32],
    page_tables: &[Geometry],
    mask: Option<(&[i64], &[u32])>,
) -> Window {
    let mut rows_host: Vec<i32> = Vec::new();
    let mut lanes: Vec<usize> = Vec::new();
    let mut bounds: Vec<i32> = vec![0];
    for run in runs {
        for row in run.row_offset..run.row_offset + run.rows {
            rows_host.push(row as i32);
        }
        for lane in run.lane_offset..run.lane_offset + run.lanes {
            let lane = lane as usize;
            let width = indptr_host
                .get(lane + 1)
                .zip(indptr_host.get(lane))
                .map_or(0, |(end, start)| end - start);
            bounds.push(bounds.last().copied().unwrap_or(0) + width);
            lanes.push(lane);
        }
    }

    let gathered_tables = page_tables
        .iter()
        .map(|table| {
            let mut page_indptr_host: Vec<i32> = vec![0];
            let mut page_indices_host: Vec<i32> = Vec::new();
            let mut last_page_lens_host: Vec<i32> = Vec::new();
            let mut kv_len_host: Vec<i32> = Vec::new();
            for &lane in &lanes {
                let start = table.indptr.get(lane).copied().unwrap_or(0).max(0) as usize;
                let end = table.indptr.get(lane + 1).copied().unwrap_or(0).max(0) as usize;
                let pages = table.indices.get(start..end).unwrap_or(&[]);
                page_indices_host.extend_from_slice(pages);
                page_indptr_host.push(page_indices_host.len() as i32);
                last_page_lens_host.push(table.last_page_len.get(lane).copied().unwrap_or(0));
                kv_len_host.push(table.kv_len.get(lane).copied().unwrap_or(0));
            }
            GatheredTable {
                page_indptr_host,
                page_indices_host,
                last_page_lens_host,
                kv_len_host,
                page_indptr: Tensor::new(0, 0, 1, Dtype::I32),
                page_indices: Tensor::new(0, 0, 1, Dtype::I32),
                last_page_lens: Tensor::new(0, 0, 1, Dtype::I32),
                kv_len: Tensor::new(0, 0, 1, Dtype::I32),
            }
        })
        .collect();

    Window {
        spans: poem_ir::PerAxis::new([
            MaskSpan {
                row_offset: 0,
                rows: rows_host.len() as u32,
                lane_offset: 0,
                lanes: lanes.len() as u32,
            },
            MaskSpan::default(),
            MaskSpan::default(),
        ]),
        indptr_host: bounds,
        indptr: Tensor::new(0, 0, 1, Dtype::I32),
        segments_host: Vec::new(),
        segments: Tensor::new(0, 0, 2, Dtype::I32),
        segment_cap: 0,
        gathered: Some(Gathered {
            runs: runs.to_vec(),
            rows: Tensor::new(0, 0, 1, Dtype::I32),
            rows_host,
            page_tables: gathered_tables,
            mask: mask.map(|(indptr, origins)| {
                let at = |lane: usize| indptr.get(lane).copied().unwrap_or(0);
                GatheredMask {
                    // The offsets' last entry closes the last lane's run.
                    indptr_host: lanes
                        .iter()
                        .map(|&lane| at(lane))
                        .chain([lanes.last().map_or(0, |&lane| at(lane + 1))])
                        .collect(),
                    origin_host: lanes
                        .iter()
                        .map(|&lane| origins.get(lane).copied().unwrap_or(crate::mask::NONE))
                        .collect(),
                    indptr: Tensor::new(0, 0, 1, Dtype::I64),
                    origin: Tensor::new(0, 0, 1, Dtype::U32),
                }
            }),
        }),
    }
}

#[derive(Debug, Default)]
pub struct At {
    pub region: Cell<u32>,
    pub run: Cell<u32>,
    pub lane: Cell<u32>,
}

impl At {
    #[must_use]
    pub fn new() -> At {
        At::default()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Lanes<'a> {
    pub side: &'a [*mut core::ffi::c_void],
    pub main: *mut core::ffi::c_void,
    pub events: &'a [Event],
    pub at: &'a Cell<u32>,
}

pub const BODY: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub struct Conditionals<'a> {
    pub main: *mut core::ffi::c_void,
    pub body: *mut core::ffi::c_void,
    pub setter: &'a crate::kernels_cuda::Ctx,
    pub windows: &'a Windows,
    pub at: &'a Cell<u32>,
}

pub struct Cursor<'a> {
    at: u32,
    place: &'a At,
    lanes: Option<Lanes<'a>>,
    recording: bool,
    cond: Option<Conditionals<'a>>,
    open: Option<(crate::device::conditional::Conditional, u32, bool)>,
    fault: Option<Fault>,
}

impl core::fmt::Debug for Cursor<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Cursor")
            .field("at", &self.at)
            .field("recording", &self.recording)
            .field("conditionals", &self.cond.is_some())
            .field("open", &self.open.is_some())
            .field("fault", &self.fault)
            .finish()
    }
}

impl<'a> Cursor<'a> {
    #[must_use]
    pub fn new(place: &'a At) -> Cursor<'a> {
        place.region.set(0);
        place.run.set(0);
        place.lane.set(0);
        Cursor {
            at: 0,
            place,
            lanes: None,
            recording: false,
            cond: None,
            open: None,
            fault: None,
        }
    }

    #[must_use]
    pub fn writing(self) -> Cursor<'a> {
        Cursor {
            recording: true,
            ..self
        }
    }

    #[must_use]
    pub fn across(place: &'a At, lanes: Lanes<'a>) -> Cursor<'a> {
        place.region.set(0);
        place.run.set(0);
        place.lane.set(0);
        lanes.at.set(0);
        Cursor {
            at: 0,
            place,
            lanes: Some(lanes),
            recording: false,
            cond: None,
            open: None,
            fault: None,
        }
    }

    #[must_use]
    pub fn conditionals(self, cond: Conditionals<'a>) -> Cursor<'a> {
        Cursor {
            cond: Some(cond),
            ..self
        }
    }

    pub fn settle(mut self) -> Result<()> {
        self.cond_end();
        match self.fault {
            Some(fault) => Err(fault),
            None => Ok(()),
        }
    }

    fn count_of(&self, cond: Conditionals<'a>, region: u32) -> (u64, u32, bool, u64) {
        match cond.windows.runs(region) {
            1 if !cond.windows.at(region, 0).indptr_host.is_empty() => {
                let window = cond.windows.at(region, 0);
                let lanes = window.indptr_host.len().saturating_sub(1) as u32;
                (
                    window.indptr.ptr,
                    lanes,
                    false,
                    cond.windows.live_at(region, 0),
                )
            }
            _ => (0, 0, true, 0),
        }
    }

    fn enter(&mut self, arm: u32) {
        let Some((open, was, body)) = self.open else {
            return;
        };
        let Some(cond) = self.cond else {
            return;
        };
        if body && let Err(fault) = crate::device::conditional::end_body(cond.body) {
            self.open = Some((open, was, false));
            cond.at.set(was);
            if self.fault.is_none() {
                self.fault = Some(fault);
            }
            return;
        }
        let Some(graph) = open.body(arm) else {
            self.open = Some((open, was, false));
            cond.at.set(was);
            if self.fault.is_none() {
                self.fault = Some(Fault::Unbound {
                    what: format!(
                        "arm {arm} of a conditional node the driver minted {} bodies for",
                        open.arms,
                    ),
                });
            }
            return;
        };
        match crate::device::conditional::begin_body(cond.body, graph) {
            Ok(()) => {
                self.open = Some((open, was, true));
                cond.at.set(BODY);
            }
            Err(fault) => {
                self.open = Some((open, was, false));
                cond.at.set(was);
                if self.fault.is_none() {
                    self.fault = Some(fault);
                }
            }
        }
    }

    fn stream(&self, lanes: &Lanes<'a>) -> core::result::Result<*mut core::ffi::c_void, Fault> {
        match lanes.at.get() {
            0 => Ok(lanes.main),
            n => lanes
                .side
                .get(n as usize - 1)
                .copied()
                .ok_or_else(|| Fault::Unbound {
                    what: format!(
                        "region {} on stream {n}, and this load opened {}",
                        self.at.saturating_sub(1),
                        lanes.side.len(),
                    ),
                }),
        }
    }

    fn event(&mut self, id: EventId, record: bool) {
        let Some(lanes) = self.lanes else {
            return;
        };
        if self.fault.is_some() {
            return;
        }
        let outcome = self.stream(&lanes).and_then(|stream| {
            let Some(event) = lanes.events.get(id.0 as usize) else {
                return Err(Fault::Unbound {
                    what: format!(
                        "event {}, and this load created {}",
                        id.0,
                        lanes.events.len(),
                    ),
                });
            };
            if record {
                event.record(stream)
            } else {
                event.wait(stream)
            }
        });
        if let Err(fault) = outcome {
            self.fault = Some(fault);
        }
    }
}

impl Sink for Cursor<'_> {
    fn region_begin(&mut self, index: u32, region: &Region) {
        // A region's slabs are keyed by its template index, where the voxel
        // fit's ledger counts them: the cursor's count is that index.
        assert_eq!(self.at, index, "the cursor's region is the template's");
        self.place.region.set(self.at);
        self.place.run.set(0);
        // The lane keys a region's shared scratch: a fire walked without lanes runs
        // every region on the main stream, so they take the main lane's scratch.
        self.place.lane.set(if self.lanes.is_some() {
            region.stream
        } else {
            0
        });
        self.at += 1;
        if self.open.is_some() {
            return;
        }
        if let Some(lanes) = self.lanes {
            lanes.at.set(region.stream);
        } else if let Some(cond) = self.cond {
            // No lanes (a serial walk, or a fire wider than the side streams
            // run for): every region on the main stream, its waits moot.
            cond.at.set(0);
        }
    }
    fn region_end(&mut self, _region: &Region) {}

    fn run(&mut self, run: u32, _runs: u32) {
        self.place.run.set(run);
    }

    fn cond_begin(&mut self, lowering: &Lowering) {
        if !self.recording || self.fault.is_some() {
            return;
        }
        let region = self.at.saturating_sub(1);
        let unlowered = |why: &Lowering| Fault::Unlowered {
            region,
            lowering: format!("{why:?}"),
        };
        let kind = match *lowering {
            Lowering::If => Kind::If,
            Lowering::Switch { arms, .. } => Kind::Switch {
                arms: u32::from(arms),
            },
            Lowering::AlwaysLaunch => {
                self.fault = Some(unlowered(lowering));
                return;
            }
        };
        let Some(cond) = self.cond else {
            self.fault = Some(unlowered(lowering));
            return;
        };
        let outcome = (|| {
            let handle = crate::device::conditional::handle(cond.main, kind)?;
            match kind {
                Kind::If => {
                    let (indptr, lanes, absent, win) = self.count_of(cond, region);
                    crate::kernels_cuda::runtime::graph::set_conditional(
                        cond.setter,
                        handle,
                        indptr,
                        lanes,
                        absent,
                        crate::kernels_cuda::runtime::graph::Arm::Set,
                        win,
                    )
                    .map_err(|why| Fault::Unbound {
                        what: format!(
                            "the conditional setter for region {region}, which answered {why}"
                        ),
                    })?;
                }
                Kind::Switch { arms } => {
                    for arm in 0..arms {
                        let (indptr, lanes, absent, win) = self.count_of(cond, region + arm);
                        if absent {
                            return Err(unlowered(lowering));
                        }
                        crate::kernels_cuda::runtime::graph::set_switch(
                            cond.setter,
                            handle,
                            arm,
                            indptr,
                            lanes,
                            crate::kernels_cuda::runtime::graph::Arm::Set,
                            win,
                        )
                        .map_err(|why| Fault::Unbound {
                            what: format!(
                                "the switch setter for arm {arm} of the group at region \
                                 {region}, which answered {why}"
                            ),
                        })?;
                    }
                }
            }
            crate::device::conditional::open(cond.main, handle, kind)
        })();
        match outcome {
            Ok(open) => {
                let was = cond.at.get();
                self.open = Some((open, was, false));
                if kind == Kind::If {
                    self.enter(0);
                }
            }
            Err(fault) => self.fault = Some(fault),
        }
    }

    fn cond_arm(&mut self, arm: u8) {
        if !self.recording || self.open.is_none() {
            return;
        }
        self.enter(u32::from(arm));
    }

    fn cond_end(&mut self) {
        let Some((_, was, body)) = self.open.take() else {
            return;
        };
        let Some(cond) = self.cond else {
            return;
        };
        let closed = if body {
            crate::device::conditional::end_body(cond.body)
        } else {
            Ok(())
        };
        cond.at.set(was);
        if let Err(fault) = closed
            && self.fault.is_none()
        {
            self.fault = Some(fault);
        }
    }
    fn fork(&mut self, event: EventId) {
        self.event(event, true);
    }
    fn join(&mut self, event: EventId) {
        self.event(event, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use poem_ir::ClassSet;

    fn conditional() -> Region {
        Region {
            nodes: 0..26,
            mask: ClassSet::of([0]),
            phase: poem_compiler::Phase::Capture,
            lowering: Lowering::If,
            stream: 0,
            wait: Vec::new(),
            open: None,
            close: None,
            axis: None,
            collective: false,
            ep_collective: false,
            eager_only: false,
        }
    }

    /// The in-place writer lays every word where the resize-grown one did,
    /// the same length: plain windows, segmented ones, gathered ones with
    /// page tables, and a mask whose offsets need the even word.
    #[test]
    fn packed_in_place_matches_the_resize_grown_table() {
        let t = || Tensor::new(0, 0, 1, Dtype::I32);
        let table = |n: i32| GatheredTable {
            page_indptr_host: (0..=n).collect(),
            page_indices_host: (100..100 + 2 * n).collect(),
            last_page_lens_host: vec![7; n as usize],
            kv_len_host: vec![33; n as usize],
            page_indptr: t(),
            page_indices: t(),
            last_page_lens: t(),
            kv_len: t(),
        };
        let gathered = |rows: i32, tables: usize, mask: bool| Gathered {
            runs: Vec::new(),
            rows_host: (0..rows).map(|r| 1000 + r).collect(),
            rows: t(),
            page_tables: (0..tables).map(|k| table(2 + k as i32)).collect(),
            mask: mask.then(|| GatheredMask {
                indptr_host: vec![0, (1_i64 << 33) + 5, 9],
                origin_host: vec![3, 0xdead_beef],
                indptr: t(),
                origin: t(),
            }),
        };
        let cases: Vec<(Slots, Vec<Window>)> = vec![
            (Slots::new(1, 4, 1, 0, 0, 0, 0, false), vec![plain(0, 3)]),
            (
                Slots::new(2, 4, 2, 0, 0, 0, 0, false),
                vec![
                    plain(0, 3),
                    Window {
                        segments_host: vec![0, 2, 5, 1],
                        ..plain(3, 6)
                    },
                    plain(9, 1),
                ],
            ),
            (
                Slots::new(2, 4, 1, 2, 16, 2, 8, true),
                vec![
                    plain(0, 2),
                    Window {
                        gathered: Some(gathered(5, 2, true)),
                        ..plain(2, 5)
                    },
                    Window {
                        gathered: Some(gathered(3, 1, false)),
                        ..plain(7, 3)
                    },
                ],
            ),
            (
                Slots::new(1, 2, 1, 1, 4, 1, 3, true),
                vec![Window {
                    gathered: Some(gathered(1, 1, true)),
                    ..plain(0, 1)
                }],
            ),
        ];
        for (n, (slots, windows)) in cases.into_iter().enumerate() {
            let table = Windows {
                runs: (0..windows.len() as u32).collect(),
                of_region: vec![(0, windows.len() as u32)],
                axes: vec![poem_ir::RowAxis::Tokens],
                eager_only: vec![false],
                step_regime: vec![None],
                windows,
                slots,
                live_words: Vec::new(),
                seat: Seat::default(),
                live_base: 0,
                qo_absolute_host: Vec::new(),
                qo_absolute_base: 0,
                qo_absolute_lanes: 0,
            };
            assert_eq!(table.packed(), table.packed_reference(), "case {n}");
        }
    }

    #[test]
    fn window_every_case() {
        a_recording_cursor_with_nowhere_to_put_a_conditional_still_refuses_it();
        the_live_seat_is_every_windows_own_rows_and_offset_at_a_fixed_stride();
        two_masks_share_a_slot_in_every_fire_of_a_key_or_in_none_of_them();
    }

    fn a_recording_cursor_with_nowhere_to_put_a_conditional_still_refuses_it() {
        let cell = At::new();
        let mut eager = Cursor::new(&cell);
        let region = conditional();
        eager.region_begin(0, &region);
        eager.cond_begin(&region.lowering);
        eager.cond_end();
        eager.region_end(&region);
        eager.settle().expect("an eager walk ignores the bracket");

        let cell = At::new();
        let mut recording = Cursor::new(&cell).writing();
        recording.region_begin(0, &region);
        recording.cond_begin(&region.lowering);
        let fault = recording
            .settle()
            .expect_err("a capture may not record a body outside its node");
        assert!(
            matches!(fault, Fault::Unlowered { region: 0, .. }),
            "{fault}"
        );
        assert!(fault.to_string().contains("nowhere"), "{fault}");
    }

    fn plain(row_offset: u32, rows: u32) -> Window {
        Window {
            spans: poem_ir::PerAxis::new([
                MaskSpan {
                    row_offset,
                    rows,
                    lane_offset: 0,
                    lanes: 1,
                },
                MaskSpan::default(),
                MaskSpan::default(),
            ]),
            indptr_host: Vec::new(),
            indptr: Tensor::new(0, 0, 1, Dtype::I32),
            segments_host: Vec::new(),
            segments: Tensor::new(0, 0, 2, Dtype::I32),
            segment_cap: 0,
            gathered: None,
        }
    }

    fn windows(spans: &[Vec<Window>]) -> Windows {
        let mut table = Windows {
            windows: Vec::new(),
            runs: Vec::new(),
            of_region: Vec::new(),
            axes: Vec::new(),
            eager_only: Vec::new(),
            step_regime: Vec::new(),
            slots: Slots::new(2, 8, 1, 1, 64, 1, 32, false),
            live_words: Vec::new(),
            seat: Seat::default(),
            live_base: 0,
            qo_absolute_host: Vec::new(),
            qo_absolute_base: 0,
            qo_absolute_lanes: 0,
        };
        for region in spans {
            let start = table.runs.len() as u32;
            for window in region {
                table.runs.push(table.windows.len() as u32);
                table.windows.push(window.clone());
            }
            table.of_region.push((start, region.len() as u32));
            table.axes.push(poem_ir::RowAxis::Tokens);
        }
        table.fill_live();
        table
    }

    fn the_live_seat_is_every_windows_own_rows_and_offset_at_a_fixed_stride() {
        let table = windows(&[
            vec![plain(0, 13)],
            vec![plain(0, 10), plain(10, 3)],
            vec![plain(3, 5)],
        ]);
        let stride = table.max_runs() as usize;
        assert_eq!(stride, 2, "the widest region cuts two runs");
        assert_eq!(
            table.live().len(),
            table.of_region.len() * stride * 4,
            "regions x max_runs x 4, and no run's words are missing",
        );
        for region in 0..table.of_region.len() as u32 {
            for run in 0..table.runs(region) {
                let seat = 4 * (region as usize * stride + run as usize);
                let span = table.at(region, run).span();
                assert_eq!(table.live()[seat], span.rows, "row count first");
                assert_eq!(table.live()[seat + 1], span.row_offset, "row start second");
                assert_eq!(table.live()[seat + 2], span.lanes, "lane count third");
                assert_eq!(
                    table.live()[seat + 3],
                    span.lane_offset,
                    "lane start fourth",
                );
            }
        }
        assert_eq!(&table.live()[4..8], &[0, 0, 0, 0]);
    }

    fn bounded(span: MaskSpan) -> Window {
        Window {
            spans: poem_ir::PerAxis::new([span, MaskSpan::default(), MaskSpan::default()]),
            indptr_host: (0..=span.lanes as i32).collect(),
            ..plain(0, 0)
        }
    }

    fn resolved(a: (u32, u32), b: (u32, u32)) -> [MaskSpan; 3] {
        let one = |(rows, lanes): (u32, u32), row_offset, lane_offset| MaskSpan {
            row_offset,
            rows,
            lane_offset,
            lanes,
        };
        let first = if a.0 == 0 {
            MaskSpan::default()
        } else {
            one(a, 0, 0)
        };
        let second = if b.0 == 0 {
            MaskSpan::default()
        } else {
            one(b, a.0, a.1)
        };
        let both = match (a.0 == 0, b.0 == 0) {
            (false, false) => one((a.0 + b.0, a.1 + b.1), 0, 0),
            (false, true) => first,
            (true, false) => second,
            (true, true) => MaskSpan::default(),
        };
        [first, both, second]
    }

    fn two_masks_share_a_slot_in_every_fire_of_a_key_or_in_none_of_them() {
        let seated = |a, b| {
            let [first, both, second] = resolved(a, b);
            let mut held: Vec<Window> = Vec::new();
            let map: Vec<u32> = [first, both, first, second]
                .into_iter()
                .map(|span| insert(&mut held, bounded(span)))
                .collect();
            (map, held.len())
        };

        let wide = seated((10, 2), (3, 3));
        assert_eq!(
            wide.0,
            vec![0, 1, 0, 2],
            "three distinct masks, three slots"
        );
        assert_eq!(
            seated((4, 1), (6, 6)),
            wide,
            "the lane split moved every span and no slot",
        );
        assert_eq!(
            seated((1, 1), (1, 1)),
            wide,
            "nor does the row split, down to one row a class",
        );

        let absent = seated((10, 2), (0, 0));
        assert_eq!(
            absent.0,
            vec![0, 0, 0, 1],
            "the both-classes mask is the A mask when B has no rows",
        );
        assert_ne!(
            absent.0, wide.0,
            "and that is a different key, so a different body"
        );
    }
}
