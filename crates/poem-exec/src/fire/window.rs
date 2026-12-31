//! Where each region's rows start in a fire, worked out once for every
//! engine: the runs its classes lie in, the token, patch and voxel rows it
//! reads beside them, its lanes' row bounds, and, where its runs are copied
//! together, the rows and page tables the copy carries.
//!
//! Every number here is content: a fire of the same rung holds others in the
//! same places. What an engine stages of them, and where, is its own.

use std::ops::Range;

use poem_compiler::{CompiledModel, Region};
use poem_ir::{PerAxis, RowAxis, Trace};

use super::{LaneRow, MaskSpan, WindowTable, fallback};
use crate::store::check::rebase;
use crate::store::kv::Geometry;

/// The rows one launch of a region covers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    /// The axis its region runs on.
    pub axis: RowAxis,
    /// Its rows and lanes on `axis`.
    pub span: MaskSpan,
    /// The token rows it reads: `span`, or a region's on another axis
    /// ([`fallback::token_reach`]).
    pub tokens: MaskSpan,
    /// Its classes' patch and voxel rows, where they are one run.
    pub patch: MaskSpan,
    pub voxel: MaskSpan,
    /// Its lanes' row bounds from its own first row on; none off the token
    /// axis.
    pub bounds: Vec<i32>,
    /// Where one launch covers runs that lie apart: each run's first row,
    /// from `span`'s, and its rows.
    pub groups: Vec<[i32; 2]>,
    /// Where its runs are copied together: what the copy carries.
    pub copied: Option<Copied>,
}

/// A window over a copy of rows that lie apart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Copied {
    pub runs: Vec<MaskSpan>,
    /// The fire's row, and the fire's lane, each of the copy's is.
    pub rows: Vec<i32>,
    pub lanes: Vec<u32>,
    /// The copy's lanes' entries of each of the fire's page tables.
    pub pages: Vec<Pages>,
}

/// A page table cut to a copy's lanes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pages {
    pub indptr: Vec<i32>,
    pub indices: Vec<i32>,
    pub last_page_len: Vec<i32>,
    pub kv_len: Vec<i32>,
}

impl Copied {
    /// The copy's rows of `table`, which holds `N` numbers a row of the
    /// fire; a row `table` does not reach reads `absent`.
    #[must_use]
    pub fn relay<T: Copy, const N: usize>(&self, table: &[T], absent: [T; N]) -> Vec<T> {
        let (table, _) = table.as_chunks::<N>();
        (self.rows.iter())
            .flat_map(|&row| table.get(row as usize).copied().unwrap_or(absent))
            .collect()
    }
}

/// How a load lets its windows be cut.
pub struct Cutting<'a> {
    /// Whether, and how, runs that lie apart are copied together.
    pub copies: Option<Copying<'a>>,
    /// Whether one launch may cover runs that lie apart, told which rows are
    /// its own ([`fallback::grouped`]).
    pub grouped: bool,
    /// The fire's lanes, where the cut is held to them once made: a load
    /// states them for the fires it walks before it serves.
    pub held_to: Option<&'a [LaneRow]>,
}

pub struct Copying<'a> {
    pub bucket: u32,
    pub pages: &'a [Geometry],
    /// Whether a copy carries every value the region reads.
    pub carries: &'a dyn Fn(&Region) -> bool,
}

/// A region this fire lays in runs its launch cannot take.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Broken {
    pub region: u32,
    pub axis: RowAxis,
    pub runs: usize,
    pub promised: Option<u32>,
}

#[derive(Debug)]
pub enum Refused {
    Broken(Broken),
    Bounds(crate::store::Fault),
    /// The cut and the fire's lanes tell of other rows.
    Unheld(String),
}

impl From<crate::store::Fault> for Refused {
    fn from(fault: crate::store::Fault) -> Refused {
        Refused::Bounds(fault)
    }
}

/// A fire's windows, each held once, and which one each launch of each
/// region covers. `W` is [`Window`], or what an engine keeps of one.
#[derive(Debug, Clone)]
pub struct Windows<W = Window> {
    windows: Vec<W>,
    launches: Vec<u32>,
    /// Each region's first launch and its launches.
    of_region: Vec<(u32, u32)>,
}

impl<W> Default for Windows<W> {
    fn default() -> Self {
        Windows {
            windows: Vec::new(),
            launches: Vec::new(),
            of_region: Vec::new(),
        }
    }
}

impl Windows {
    /// The windows of a fire laid as `tables`, its lanes' token rows bounded
    /// by `bounds`.
    ///
    /// # Errors
    ///
    /// A region whose classes lie in more runs than its launch takes, by the
    /// axis it breaks on; a lane `bounds` does not reach; a cut its own lanes
    /// deny, where held to them.
    pub fn cut(
        trace: &Trace,
        compiled: &CompiledModel,
        tables: PerAxis<&WindowTable>,
        bounds: &[i32],
        cutting: &Cutting<'_>,
    ) -> Result<Windows, Refused> {
        let mut out = Windows::default();
        let mut spans: Vec<MaskSpan> = Vec::new();
        for (at, region) in compiled.template().iter().enumerate() {
            let axis = compiled.axis_of(at);
            let broken = |axis, runs, promised| {
                Refused::Broken(Broken {
                    region: at as u32,
                    axis,
                    runs,
                    promised,
                })
            };
            let side = |axis: RowAxis| {
                fallback::side_span(trace, tables[axis], region, axis)
                    .map_err(|runs| broken(axis, runs, None))
            };
            let (patch, voxel) = (side(RowAxis::Patches)?, side(RowAxis::Voxels)?);
            tables[axis].spans_into(&region.mask, &mut spans);
            if let Some(promised) = fallback::own_runs_refused(compiled, axis, region, spans.len())
            {
                return Err(broken(axis, spans.len(), promised));
            }

            let mut groups = Vec::new();
            if cutting.grouped
                && spans.len() > 1
                && fallback::grouped(compiled, axis, region.nodes.clone())
            {
                let whole = around(&spans);
                groups = (spans.iter())
                    .map(|run| [(run.row_offset - whole.row_offset) as i32, run.rows as i32])
                    .collect();
                spans.clear();
                spans.push(whole);
            }
            if spans.is_empty() {
                spans.push(MaskSpan::default());
            }

            if spans.len() > 1
                && let Some(copying) = &cutting.copies
                && fallback::copies(compiled, axis, &region.mask, copying.bucket)
                && (copying.carries)(region)
            {
                let (span, bounds, copied) = together(&spans, bounds, copying.pages);
                out.region([Window {
                    axis,
                    span,
                    tokens: span,
                    patch,
                    voxel,
                    bounds,
                    groups,
                    copied: Some(copied),
                }]);
                continue;
            }

            let reach = (axis != RowAxis::Tokens)
                .then(|| fallback::token_reach(tables[RowAxis::Tokens], &region.mask));
            let windows = (spans.iter())
                .map(|&span| {
                    Ok(Window {
                        axis,
                        span,
                        tokens: reach.unwrap_or(span),
                        patch,
                        voxel,
                        bounds: match axis {
                            RowAxis::Tokens => rebase(bounds, span)?,
                            RowAxis::Patches | RowAxis::Voxels => Vec::new(),
                        },
                        groups: groups.clone(),
                        copied: None,
                    })
                })
                .collect::<Result<Vec<Window>, Refused>>()?;
            out.region(windows);
        }
        if let Some(lanes) = cutting.held_to {
            out.check(compiled, lanes).map_err(Refused::Unheld)?;
        }
        Ok(out)
    }

    /// The next region's launches, a window two of them share held once.
    fn region(&mut self, windows: impl IntoIterator<Item = Window>) {
        let first = self.launches.len() as u32;
        for window in windows {
            let held = self.windows.iter().position(|held| *held == window);
            let at = held.unwrap_or_else(|| {
                self.windows.push(window);
                self.windows.len() - 1
            });
            self.launches.push(at as u32);
        }
        (self.of_region).push((first, self.launches.len() as u32 - first));
    }
}

/// Rows in the order they are told, a run of them held as one: a clip's are
/// hundreds of thousands, told anew for every region.
#[derive(Debug, Default, PartialEq, Eq)]
struct Rows(Vec<Range<u32>>);

impl Rows {
    fn push(&mut self, rows: Range<u32>) {
        match self.0.last_mut() {
            _ if rows.is_empty() => {}
            Some(last) if last.end == rows.start => last.end = rows.end,
            _ => self.0.push(rows),
        }
    }

    /// Whether rows told in order hold one twice.
    fn twice(&self) -> bool {
        self.0.windows(2).any(|runs| runs[1].start < runs[0].end)
    }
}

impl Windows {
    /// Holds the cut to the fire's lanes, which it was not made from: each
    /// region covers every row of its classes' lanes once and no other, and
    /// a launch over token rows bounds each of its lanes at that lane's own
    /// rows.
    ///
    /// # Errors
    ///
    /// Where a region's launches do not, in words that name it.
    fn check(&self, compiled: &CompiledModel, lanes: &[LaneRow]) -> Result<(), String> {
        let on = |lane: &LaneRow, axis| match axis {
            RowAxis::Tokens => (lane.row_offset, lane.rows),
            RowAxis::Patches => (lane.patch_offset, lane.patches),
            RowAxis::Voxels => (lane.voxel_offset, lane.voxels),
        };
        for (at, region) in compiled.template().iter().enumerate() {
            let axis = compiled.axis_of(at);
            let own = |lane: &&LaneRow| region.mask.contains(lane.class as usize);
            let mut held: Vec<(u32, u32)> = (lanes.iter().filter(own))
                .map(|lane| on(lane, axis))
                .collect();
            held.sort_unstable();
            let mut owed = Rows::default();
            for (first, rows) in held {
                owed.push(first..first + rows);
            }
            let mut covered = Rows::default();
            for run in 0..self.runs(at as u32) {
                let Some(window) = self.get(at as u32, run) else {
                    return Err(format!("region {at} has no window for its run {run}"));
                };
                let from = window.span.row_offset;
                match &window.copied {
                    Some(copied) => {
                        for &row in &copied.rows {
                            covered.push(row as u32..row as u32 + 1);
                        }
                    }
                    None if window.groups.is_empty() => {
                        covered.push(from..from + window.span.rows);
                    }
                    None => {
                        for &[first, rows] in &window.groups {
                            let first = from + first as u32;
                            covered.push(first..first + rows as u32);
                        }
                    }
                }
                if axis != RowAxis::Tokens {
                    continue;
                }
                // Each lane's rows lie between its own two bounds.
                let mut ends = window.bounds.windows(2);
                let mut stray = None;
                for lane in lanes.iter().filter(own) {
                    let first = match &window.copied {
                        Some(copied) => copied
                            .rows
                            .iter()
                            .position(|&r| r as u32 == lane.row_offset),
                        None => (lane.row_offset.checked_sub(from))
                            .filter(|&first| first < window.span.rows)
                            .map(|first| first as usize),
                    };
                    let Some(first) = first else { continue };
                    let bounds = [first as i32, first as i32 + lane.rows as i32];
                    if !ends.any(|held| held == bounds) {
                        stray = Some((lane.source, bounds));
                    }
                }
                if let Some((lane, bounds)) = stray {
                    return Err(format!(
                        "region {at}'s run {run} bounds its lanes at {:?}, and lane {lane} lies \
                         at {bounds:?} of it",
                        window.bounds
                    ));
                }
            }
            if covered != owed || owed.twice() {
                return Err(format!(
                    "region {at} covers rows {:?} of the fire's {}, and its classes' lanes hold \
                     {:?}",
                    covered.0,
                    axis.name(),
                    owed.0
                ));
            }
        }
        Ok(())
    }
}

impl<W> Windows<W> {
    /// Regions of the launches stated, each over a window of its own.
    #[must_use]
    pub fn laid(regions: impl IntoIterator<Item = Vec<W>>) -> Windows<W> {
        let mut out = Windows::default();
        for region in regions {
            let first = out.windows.len() as u32;
            let runs = region.len() as u32;
            out.windows.extend(region);
            out.launches.extend(first..first + runs);
            out.of_region.push((first, runs));
        }
        out
    }

    /// Each window as an engine keeps it.
    #[must_use]
    pub fn map<V>(self, keep: impl FnMut(W) -> V) -> Windows<V> {
        Windows {
            windows: self.windows.into_iter().map(keep).collect(),
            launches: self.launches,
            of_region: self.of_region,
        }
    }

    /// Windows `same` calls one held once: what an engine keeps of two may
    /// tell them apart no longer.
    #[must_use]
    pub fn merged(self, same: impl Fn(&W, &W) -> bool) -> Windows<W> {
        let mut held: Vec<W> = Vec::with_capacity(self.windows.len());
        let at: Vec<u32> = (self.windows.into_iter())
            .map(|window| {
                let at = held.iter().position(|held| same(held, &window));
                at.unwrap_or_else(|| {
                    held.push(window);
                    held.len() - 1
                }) as u32
            })
            .collect();
        Windows {
            windows: held,
            launches: self.launches.iter().map(|&w| at[w as usize]).collect(),
            of_region: self.of_region,
        }
    }

    /// Every distinct window of the fire, in the order launches first cover
    /// them.
    #[must_use]
    pub fn all(&self) -> &[W] {
        &self.windows
    }

    pub fn all_mut(&mut self) -> &mut [W] {
        &mut self.windows
    }

    /// Which window each launch covers, and each region's first launch and
    /// its launches.
    #[must_use]
    pub fn order(&self) -> (&[u32], &[(u32, u32)]) {
        (&self.launches, &self.of_region)
    }

    #[must_use]
    pub fn regions(&self) -> u32 {
        self.of_region.len() as u32
    }

    /// The launches `region` runs in.
    #[must_use]
    pub fn runs(&self, region: u32) -> u32 {
        self.of_region.get(region as usize).map_or(0, |held| held.1)
    }

    #[must_use]
    pub fn max_runs(&self) -> u32 {
        (self.of_region.iter().map(|&(_, runs)| runs).max()).map_or(1, |most| most.max(1))
    }

    /// The fire's launches over every region.
    #[must_use]
    pub fn launches(&self) -> u32 {
        self.of_region.iter().map(|&(_, runs)| runs.max(1)).sum()
    }

    /// Launch `run` of `region`; `None` past the runs this fire cut it into.
    #[must_use]
    pub fn get(&self, region: u32, run: u32) -> Option<&W> {
        let &(first, runs) = self.of_region.get(region as usize)?;
        let at = (run < runs).then(|| (first + run) as usize)?;
        self.windows.get(*self.launches.get(at)? as usize)
    }

    /// Launch `run` of `region`.
    ///
    /// # Panics
    ///
    /// Past the runs this fire cut it into.
    #[must_use]
    pub fn at(&self, region: u32, run: u32) -> &W {
        self.get(region, run).unwrap_or_else(|| {
            panic!(
                "region {region} has no run {run}; this fire cut it into {} over a template of {}",
                self.runs(region),
                self.regions()
            )
        })
    }
}

/// From the first of `runs` to the last, what lies between them within.
fn around(runs: &[MaskSpan]) -> MaskSpan {
    let first = runs.first().copied().unwrap_or_default();
    let last = runs.last().copied().unwrap_or_default();
    MaskSpan {
        row_offset: first.row_offset,
        rows: last.row_offset + last.rows - first.row_offset,
        lane_offset: first.lane_offset,
        lanes: last.lane_offset + last.lanes - first.lane_offset,
    }
}

/// `runs` copied together: the copy's own span, its lanes' bounds and what
/// it carries.
fn together(runs: &[MaskSpan], bounds: &[i32], pages: &[Geometry]) -> (MaskSpan, Vec<i32>, Copied) {
    let mut rows: Vec<i32> = Vec::new();
    let mut lanes: Vec<u32> = Vec::new();
    let mut own = vec![0i32];
    for run in runs {
        rows.extend((run.row_offset..run.row_offset + run.rows).map(|row| row as i32));
        for lane in run.lane_offset..run.lane_offset + run.lanes {
            let at = lane as usize;
            let width = (bounds.get(at + 1).zip(bounds.get(at))).map_or(0, |(end, at)| end - at);
            own.push(own[own.len() - 1] + width);
            lanes.push(lane);
        }
    }
    let pages = (pages.iter())
        .map(|table| {
            let mut out = Pages {
                indptr: vec![0],
                ..Pages::default()
            };
            for &lane in &lanes {
                let lane = lane as usize;
                let bound = |at: usize| table.indptr.get(at).copied().unwrap_or(0).max(0) as usize;
                let held = table.indices.get(bound(lane)..bound(lane + 1));
                out.indices.extend_from_slice(held.unwrap_or(&[]));
                out.indptr.push(out.indices.len() as i32);
                (out.last_page_len).push(table.last_page_len.get(lane).copied().unwrap_or(0));
                out.kv_len
                    .push(table.kv_len.get(lane).copied().unwrap_or(0));
            }
            out
        })
        .collect();
    let span = MaskSpan {
        row_offset: 0,
        rows: rows.len() as u32,
        lane_offset: 0,
        lanes: lanes.len() as u32,
    };
    let copied = Copied {
        runs: runs.to_vec(),
        rows,
        lanes,
        pages,
    };
    (span, own, copied)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(axis: RowAxis, row_offset: u32, rows: u32) -> Window {
        let span = MaskSpan {
            row_offset,
            rows,
            lane_offset: 0,
            lanes: 1,
        };
        Window {
            axis,
            span,
            tokens: span,
            patch: MaskSpan::default(),
            voxel: span,
            bounds: Vec::new(),
            groups: Vec::new(),
            copied: None,
        }
    }

    /// Rows told a row at a time, by lanes or by launches are the same rows;
    /// one left out, told twice or out of its place is not.
    #[test]
    fn rows_are_held_by_their_runs() {
        let rows = |runs: &[Range<u32>]| {
            let mut held = Rows::default();
            for run in runs {
                held.push(run.clone());
            }
            held
        };
        let whole = rows(&[2..5, 5..5, 5..9]);
        assert!(whole.0.len() == 1 && whole.0[0] == (2..9));
        assert_eq!(rows(&[2..3, 3..4, 4..9]), whole);
        assert!(!whole.twice());
        for other in [&[2..5, 6..9][..], &[5..9, 2..5], &[2..6, 5..9]] {
            assert_ne!(rows(other), whole, "{other:?}");
        }
        assert!(rows(&[2..6, 5..9]).twice());
    }

    /// A lane of as many tokens as voxels lays the same rows on both axes:
    /// a launch over its tokens reads their bounds, never a window that has
    /// none.
    #[test]
    fn as_many_tokens_as_voxels_share_no_window() {
        let mut fire = Windows::default();
        fire.region([window(RowAxis::Voxels, 0, 8)]);
        fire.region([Window {
            bounds: vec![0, 8],
            ..window(RowAxis::Tokens, 0, 8)
        }]);
        fire.region([window(RowAxis::Voxels, 0, 8), window(RowAxis::Voxels, 8, 2)]);
        assert_eq!(fire.at(1, 0).bounds, [0, 8]);
        assert_eq!(fire.at(2, 0), fire.at(0, 0));
        assert_eq!((fire.all().len(), fire.runs(2), fire.launches()), (3, 2, 4));
        assert_eq!(fire.get(2, 2), None);
    }

    /// Which launches share a window follows from which classes are there,
    /// not from how many rows each brings: a body kept for one fire finds
    /// its windows where the next fire lays them.
    #[test]
    fn classes_there_say_which_launches_share_a_window() {
        let shared = |a: u32, b: u32| {
            let mut fire = Windows::default();
            for (first, rows) in [(0, a), (0, a + b), (0, a), (if b == 0 { 0 } else { a }, b)] {
                fire.region([window(RowAxis::Tokens, first, rows)]);
            }
            fire.order().0.to_vec()
        };
        assert_eq!(shared(10, 3), [0, 1, 0, 2]);
        assert_eq!(shared(1, 1), shared(10, 3));
        assert_eq!(shared(10, 0), [0, 0, 0, 1]);
    }

    /// A class without patches between two with them parts their token rows
    /// and not their patches.
    #[test]
    fn a_class_without_patches_parts_no_pictures() {
        let table = |rows: [u32; 3]| {
            let mut at = 0;
            WindowTable::new(
                rows.map(|rows| {
                    let lanes = u32::from(rows > 0);
                    let window = MaskSpan {
                        row_offset: at,
                        rows,
                        lane_offset: 0,
                        lanes,
                    };
                    at += rows;
                    window
                })
                .to_vec(),
            )
        };
        let pictured = poem_ir::ClassSet::of([0usize, 2]);
        let rows = |table: WindowTable| -> Vec<(u32, u32)> {
            let mut spans = Vec::new();
            table.spans_into(&pictured, &mut spans);
            spans.iter().map(|s| (s.row_offset, s.rows)).collect()
        };
        assert_eq!(rows(table([4, 3, 5])), [(0, 4), (7, 5)]);
        assert_eq!(rows(table([16, 0, 20])), [(0, 36)]);
    }

    #[test]
    fn a_copy_carries_its_own_lanes_rows_bounds_and_pages() {
        let run = |row_offset, rows, lane_offset, lanes| MaskSpan {
            row_offset,
            rows,
            lane_offset,
            lanes,
        };
        let pages = Geometry {
            indptr: vec![0, 1, 3, 4],
            indices: vec![10, 20, 21, 30],
            last_page_len: vec![1, 2, 3],
            kv_len: vec![1, 18, 3],
            ..Geometry::default()
        };
        let runs = [run(0, 2, 0, 1), run(5, 3, 2, 1)];
        let (span, bounds, copied) = together(&runs, &[0, 2, 5, 8], &[pages]);
        assert_eq!(span, run(0, 5, 0, 2));
        assert_eq!(bounds, [0, 2, 5]);
        assert_eq!(copied.rows, [0, 1, 5, 6, 7]);
        assert_eq!(copied.pages[0].indptr, [0, 1, 2]);
        assert_eq!(copied.pages[0].indices, [10, 30]);
        assert_eq!(copied.pages[0].kv_len, [1, 3]);
        let marks: Vec<i32> = (0..7).collect();
        assert_eq!(copied.relay(&marks, [-1]), [0, 1, 5, 6, -1]);
    }
}
