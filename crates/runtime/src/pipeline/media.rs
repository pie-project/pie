use media::front::{EncodedSpan, MARK_END, MARK_ROW_END};
use std::sync::Arc;

/// A media run a pass binds a lane, at the row it starts: where the guest
/// says it stands, never where a token is found.
#[derive(Clone, Debug)]
pub struct Bound {
    pub at: u32,
    pub run: Arc<Run>,
}

/// Where a still's blocks land in its run: block `(r, c)` at `offset + r *
/// stride + c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Strided {
    pub offset: u32,
    pub stride: u32,
}

/// Where a still of a run goes: its blocks laid at rows of the run, or
/// placed at `(row, col)` of the program's own mosaic, at no row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lay {
    At(Strided),
    Placed { row: u32, col: u32 },
}

/// A still of a run, where it goes, and its time among the frames of a clip
/// its tower reads together (0 of a picture): its patches' first position.
#[derive(Clone, Debug)]
pub struct Laid {
    pub span: Arc<EncodedSpan>,
    pub lay: Lay,
    pub time: u32,
}

/// The rows a still's blocks land at: `count` lines of `width` rows, the
/// first at `at`, each `stride` past the one before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lines {
    pub at: i64,
    pub stride: u32,
    pub width: u32,
    pub count: u32,
}

impl Lines {
    fn line(&self, r: u32) -> (i64, i64) {
        let a = self.at + i64::from(r) * i64::from(self.stride);
        (a, a + i64::from(self.width))
    }

    /// Whether a row of `[from, to)` is one of them.
    #[must_use]
    pub fn touches(&self, from: i64, to: i64) -> bool {
        (0..self.count).any(|r| {
            let (a, b) = self.line(r);
            a < to && from < b
        })
    }

    /// The first of them at `row` or past it.
    #[must_use]
    pub fn first_from(&self, row: i64) -> Option<i64> {
        (0..self.count).find_map(|r| {
            let (a, b) = self.line(r);
            (b > row).then_some(a.max(row))
        })
    }

    /// One past the last of them.
    #[must_use]
    pub fn end(&self) -> i64 {
        self.line(self.count.saturating_sub(1)).1
    }

    #[must_use]
    pub const fn shifted(self, by: i64) -> Lines {
        Lines {
            at: self.at + by,
            ..self
        }
    }
}

impl Laid {
    /// Where its blocks land in its run, laid; none, placed.
    #[must_use]
    pub const fn at(&self) -> Option<Strided> {
        match self.lay {
            Lay::At(at) => Some(at),
            Lay::Placed { .. } => None,
        }
    }

    /// Where its blocks land in its run; none where it lands at no row.
    #[must_use]
    pub fn lines(&self) -> Option<Lines> {
        let at = self.at()?;
        let w = self.span.grid.w.max(1);
        let blocks = if self.span.is_marked() {
            self.span.grid.t * self.span.grid.h * w
        } else {
            self.span.token_count
        };
        Some(Lines {
            at: i64::from(at.offset),
            stride: at.stride,
            width: w.min(blocks),
            count: blocks.div_ceil(w),
        })
    }
}

/// One run of `rows` tokens its stills fill, each row a still's block, one
/// of `marks` (`(row, mark)`, ascending: the rows the program itself makes)
/// or one of `text` (ascending: the prompt's own tokens between its stills).
#[derive(Clone, Debug)]
pub struct Run {
    pub rows: u32,
    pub stills: Vec<Laid>,
    pub marks: Vec<(u32, i32)>,
    pub text: Vec<u32>,
}

/// A stated run the host refuses, by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunRefusal {
    /// It names no still.
    Empty,
    /// Still `index`, of more than one row, is laid at a stride under its
    /// `width`.
    Stride {
        index: usize,
        stride: u32,
        width: u32,
    },
    /// Still `index`'s blocks, or a mark (`index` none), reach row `end`,
    /// past the run's `rows`.
    PastRun {
        index: Option<usize>,
        end: u64,
        rows: u32,
    },
    /// Row `row` is filled twice.
    Overlap { row: u32 },
    /// Two stills are placed at `(row, col)`.
    Placed { row: u32, col: u32 },
    /// Its stills' blocks, its marks and its text are `filled` rows, not its
    /// `rows`.
    Count { filled: u64, rows: u32 },
    /// The model places its tokens by M-RoPE, by each still's own grid.
    Mrope,
}

impl RunRefusal {
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            RunRefusal::Empty => "StillsEmpty",
            RunRefusal::Stride { .. } => "StillsStride",
            RunRefusal::PastRun { .. } => "StillsPastRun",
            RunRefusal::Overlap { .. } => "StillsOverlap",
            RunRefusal::Placed { .. } => "StillsPlaced",
            RunRefusal::Count { .. } => "StillsCount",
            RunRefusal::Mrope => "StillsMrope",
        }
    }
}

impl std::fmt::Display for RunRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = self.name();
        match self {
            RunRefusal::Empty => write!(f, "{name}: a run of stills names none"),
            RunRefusal::Stride {
                index,
                stride,
                width,
            } => write!(
                f,
                "{name}: still {index} is {width} blocks wide and laid at a stride of {stride}: \
                 its rows would overlap"
            ),
            RunRefusal::PastRun {
                index: Some(index),
                end,
                rows,
            } => write!(
                f,
                "{name}: still {index}'s blocks reach row {end}, past the run's {rows}"
            ),
            RunRefusal::PastRun {
                index: None,
                end,
                rows,
            } => write!(f, "{name}: a mark at row {end} is past the run's {rows}"),
            RunRefusal::Overlap { row } => {
                write!(f, "{name}: the run's row {row} is filled twice")
            }
            RunRefusal::Placed { row, col } => {
                write!(
                    f,
                    "{name}: two stills are placed at row {row}, column {col}"
                )
            }
            RunRefusal::Count { filled, rows } => write!(
                f,
                "{name}: the stills' blocks, the marks and the text fill {filled} rows, not the \
                 run's {rows}"
            ),
            RunRefusal::Mrope => write!(
                f,
                "{name}: this model places a still's tokens by its own grid (M-RoPE), which a \
                 run of several does not state"
            ),
        }
    }
}

impl std::error::Error for RunRefusal {}

impl Run {
    /// What it is, hashed: each still as it was prepared, where it goes and
    /// its time, the rows the program makes, and which are text. The text's
    /// own tokens are its rows', which a key holds beside this name.
    #[must_use]
    pub fn name(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"pie:media-rows:v2");
        h.update(&self.rows.to_le_bytes());
        h.update(&(self.stills.len() as u64).to_le_bytes());
        for laid in &self.stills {
            h.update(&crate::inferlet::host::media::span_digest(&laid.span));
            let (kind, a, b) = match laid.lay {
                Lay::At(at) => (1u8, at.offset, at.stride),
                Lay::Placed { row, col } => (2, row, col),
            };
            h.update(&[kind]);
            h.update(&a.to_le_bytes());
            h.update(&b.to_le_bytes());
            h.update(&laid.time.to_le_bytes());
        }
        h.update(&(self.marks.len() as u64).to_le_bytes());
        for &(row, mark) in &self.marks {
            h.update(&row.to_le_bytes());
            h.update(&mark.to_le_bytes());
        }
        for row in &self.text {
            h.update(&row.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }

    /// Its stills, each laid at rows of its own and read by itself: a fire
    /// may hold some of its rows and only the stills landing in them. A
    /// clip's, of several times, are read together.
    #[must_use]
    pub fn cuts_by_still(&self) -> bool {
        (self.stills.iter()).all(|laid| laid.at().is_some() && laid.time == 0)
    }

    /// The run of the stills landing in its rows `[from, to)`, the marks
    /// kept: itself where every still does.
    #[must_use]
    pub fn landing_in(self: &Arc<Run>, from: i64, to: i64) -> Arc<Run> {
        if !self.cuts_by_still() {
            return Arc::clone(self);
        }
        let stills: Vec<Laid> = (self.stills.iter())
            .filter(|laid| laid.lines().is_some_and(|l| l.touches(from, to)))
            .cloned()
            .collect();
        if stills.len() == self.stills.len() {
            return Arc::clone(self);
        }
        Arc::new(Run {
            rows: self.rows,
            stills,
            marks: self.marks.clone(),
            text: self.text.clone(),
        })
    }

    /// The run of one still: at offset 0, laid its own row of tokens wide,
    /// with the marks its model cuts it with.
    #[must_use]
    pub fn one(span: Arc<EncodedSpan>) -> Arc<Run> {
        let marks = if span.is_marked() {
            (0u32..)
                .zip(span.marks())
                .filter(|&(_, mark)| mark != 0)
                .collect()
        } else {
            Vec::new()
        };
        let stride = span.grid.w.max(1) + span.row_end;
        Arc::new(Run {
            rows: span.token_count,
            stills: vec![Laid {
                span,
                lay: Lay::At(Strided { offset: 0, stride }),
                time: 0,
            }],
            marks,
            text: Vec::new(),
        })
    }

    /// A run as a guest states it, refused where it is no run.
    ///
    /// # Errors
    ///
    /// A [`RunRefusal`].
    pub fn stated(
        rows: u32,
        stills: Vec<Laid>,
        row_ends: &[u32],
        ends: &[u32],
        text: &[u32],
    ) -> Result<Arc<Run>, RunRefusal> {
        if stills.is_empty() {
            return Err(RunRefusal::Empty);
        }
        if stills.iter().any(|laid| laid.span.uses_mrope) {
            return Err(RunRefusal::Mrope);
        }
        let mut placed: Vec<(u32, u32)> = (stills.iter())
            .filter_map(|laid| match laid.lay {
                Lay::Placed { row, col } => Some((row, col)),
                Lay::At(_) => None,
            })
            .collect();
        placed.sort_unstable();
        if let Some(w) = placed.windows(2).find(|w| w[0] == w[1]) {
            let (row, col) = w[0];
            return Err(RunRefusal::Placed { row, col });
        }
        // What the guest states is counted before a row is laid: its
        // stills' blocks, its marks and its text fill its rows once each, or
        // it is no run.
        let mut count = (row_ends.len() + ends.len() + text.len()) as u64;
        for (index, laid) in stills.iter().enumerate() {
            let Some(at) = laid.at() else { continue };
            let (h, w) = (laid.span.grid.t * laid.span.grid.h, laid.span.grid.w);
            if h > 1 && at.stride < w {
                return Err(RunRefusal::Stride {
                    index,
                    stride: at.stride,
                    width: w,
                });
            }
            let end = u64::from(at.offset)
                + u64::from(h.saturating_sub(1)) * u64::from(at.stride)
                + u64::from(w);
            if h > 0 && end > u64::from(rows) {
                return Err(RunRefusal::PastRun {
                    index: Some(index),
                    end,
                    rows,
                });
            }
            count = count.saturating_add(u64::from(h) * u64::from(w));
        }
        if count != u64::from(rows) {
            return Err(RunRefusal::Count {
                filled: count,
                rows,
            });
        }
        let mut filled = vec![false; rows as usize];
        let mut fill = |row: u64, index: Option<usize>| {
            let Some(at) = filled.get_mut(row as usize) else {
                return Err(RunRefusal::PastRun {
                    index,
                    end: row + 1,
                    rows,
                });
            };
            if std::mem::replace(at, true) {
                return Err(RunRefusal::Overlap { row: row as u32 });
            }
            Ok(())
        };
        for (index, laid) in stills.iter().enumerate() {
            let Some(at) = laid.at() else { continue };
            let (h, w) = (laid.span.grid.t * laid.span.grid.h, laid.span.grid.w);
            for r in 0..h {
                for c in 0..w {
                    let row = u64::from(at.offset) + u64::from(r) * u64::from(at.stride);
                    fill(row + u64::from(c), Some(index))?;
                }
            }
        }
        let mut marks: Vec<(u32, i32)> = (row_ends.iter().map(|&row| (row, MARK_ROW_END)))
            .chain(ends.iter().map(|&row| (row, MARK_END)))
            .collect();
        for row in (marks.iter().map(|&(row, _)| row)).chain(text.iter().copied()) {
            fill(u64::from(row), None)?;
        }
        marks.sort_unstable();
        let mut text = text.to_vec();
        text.sort_unstable();
        Ok(Arc::new(Run {
            rows,
            stills,
            marks,
            text,
        }))
    }

    /// The patch rows its stills carry.
    #[must_use]
    pub fn patch_rows(&self) -> u32 {
        self.stills.iter().map(|laid| laid.span.rows).sum()
    }

    /// How far the sequence cursor advances past it: a lone still's own
    /// (by M-RoPE, its grid's), else its rows.
    #[must_use]
    pub fn position_span(&self) -> u32 {
        match self.stills.as_slice() {
            [one] => one.span.position_span,
            _ => self.rows,
        }
    }

    /// Whether its tokens are placed by M-RoPE: a lone still's of a model
    /// that places them so.
    #[must_use]
    pub fn uses_mrope(&self) -> bool {
        matches!(self.stills.as_slice(), [one] if one.span.uses_mrope)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Span `index`'s run starts at `at`, before the run ahead of it ends.
    Overlap {
        index: usize,
        at: u32,
        ahead_ends: u32,
    },
    /// Span `index`'s run ends at row `end`, past the lane's `rows`.
    PastLane { index: usize, end: u64, rows: u32 },
}

impl Refusal {
    #[must_use]
    #[allow(
        dead_code,
        reason = "a test names the disagreement it provoked by name instead of \
                  matching on prose that will be reworded"
    )]
    pub const fn name(&self) -> &'static str {
        match self {
            Refusal::Overlap { .. } => "MediaOverlap",
            Refusal::PastLane { .. } => "MediaPastLane",
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::Overlap {
                index,
                at,
                ahead_ends,
            } => write!(
                f,
                "MediaOverlap: span {index}'s run starts at row {at}, and the run ahead of it \
                 ends at {ahead_ends}: runs ascend and do not overlap"
            ),
            Refusal::PastLane { index, end, rows } => write!(
                f,
                "MediaPastLane: span {index}'s run ends at row {end}, past the lane's {rows} \
                 tokens"
            ),
        }
    }
}

impl std::error::Error for Refusal {}

/// A run on a lane: its first row `anchor`, `rows` long.
#[derive(Clone, Debug)]
pub struct BoundRun {
    pub lane: u32,
    pub anchor: u32,
    pub rows: u32,
    pub run: Arc<Run>,
}

pub use engine::fire::StepMedia as LaneMedia;

const PATCH_ROUTE_DROP: i32 = -1;

/// A piece `[from, to)`'s routes: each row inside it made relative to
/// `from`, every other dropped.
/// A piece `[from, to)`'s picture ends, its own rows', made relative to
/// `from`: a picture reaching past the piece ends past its last row, which
/// the backend refuses.
pub fn clip_ends(ends: &mut Vec<[i32; 2]>, from: u32, to: u32) {
    let (from, to) = (from as i32, to as i32);
    ends.retain(|&[row, _]| (from..to).contains(&row));
    for pair in ends.iter_mut() {
        *pair = pair.map(|row| row - from);
    }
}

pub fn clip_routes(routes: &mut [i32], from: u32, to: u32) {
    let (from, to) = (from as i32, to as i32);
    for row in routes {
        *row = if (from..to).contains(row) {
            *row - from
        } else {
            PATCH_ROUTE_DROP
        };
    }
}

/// Lane `lane`'s `bound` runs over its `rows` tokens, refused where two
/// overlap or one reaches past the lane.
pub fn bind(lane: u32, rows: u32, bound: &[Bound]) -> Result<Vec<BoundRun>, Refusal> {
    let mut ahead_ends = 0u32;
    let mut out = Vec::with_capacity(bound.len());
    for (index, b) in bound.iter().enumerate() {
        let end = u64::from(b.at) + u64::from(b.run.rows);
        if end > u64::from(rows) {
            return Err(Refusal::PastLane { index, end, rows });
        }
        if index > 0 && b.at < ahead_ends {
            return Err(Refusal::Overlap {
                index,
                at: b.at,
                ahead_ends,
            });
        }
        ahead_ends = b.at + b.run.rows;
        out.push(BoundRun {
            lane,
            anchor: b.at,
            rows: b.run.rows,
            run: Arc::clone(&b.run),
        });
    }
    Ok(out)
}

#[must_use]
pub fn lane_media(matched: &[BoundRun], lane_rows: &[u32], lane_base: &[u32]) -> Vec<LaneMedia> {
    let mut out: Vec<LaneMedia> = Vec::new();
    for run in matched {
        let slot = match out.iter().position(|m| m.lane == run.lane) {
            Some(i) => i,
            None => {
                out.push(LaneMedia {
                    lane: run.lane,
                    ..LaneMedia::default()
                });
                out.len() - 1
            }
        };
        let m = &mut out[slot];
        // Each block the tower hands on lands at its run row: past the rows
        // the run marks, which the model fills itself
        // (`inputs.image_marks()`); a still laid at no row lands none.
        let first = m.routes.len();
        let index = m.runs.last().map_or(0, |&last| last + 1);
        // A run placing stills: each payload row, its still's place in the
        // run's mosaic, and the mosaic's extent.
        let extent =
            (run.run.stills.iter()).fold(None, |most: Option<(u32, u32)>, laid| match laid.lay {
                Lay::Placed { row, col } => {
                    let (rows, cols) = most.unwrap_or((0, 0));
                    Some((rows.max(row + 1), cols.max(col + 1)))
                }
                Lay::At(_) => most,
            });
        let placing = extent.is_some() || !m.places.is_empty();
        if placing && m.places.is_empty() {
            m.places = vec![-1; 4 * m.payload_rows() as usize];
        }
        for laid in &run.run.stills {
            let span = &laid.span;
            m.rows.push(span.rows);
            m.runs.push(index);
            if placing {
                let place = match (laid.lay, extent) {
                    (Lay::Placed { row, col }, Some((rows, cols))) => {
                        [row, col, rows, cols].map(|n| i32::try_from(n).unwrap_or(i32::MAX))
                    }
                    _ => [-1; 4],
                };
                for _ in 0..span.rows {
                    m.places.extend_from_slice(&place);
                }
            }
            m.patches.extend_from_slice(&span.payload);
            let g = span.patch_grid;
            m.grids.extend(
                [g.t, g.h, g.w]
                    .into_iter()
                    .map(|n| i32::try_from(n).unwrap_or(i32::MAX)),
            );
            let (h, w) = (span.grid.t * span.grid.h, span.grid.w.max(1));
            let blocks = if span.is_marked() {
                h * w
            } else {
                span.token_count
            };
            for k in 0..blocks {
                m.routes.push(match laid.at() {
                    Some(at) => (run.anchor + at.offset + (k / w) * at.stride + k % w) as i32,
                    None => PATCH_ROUTE_DROP,
                });
            }
            let time = i32::try_from(laid.time).unwrap_or(i32::MAX);
            let owed = 2 * span.rows as usize;
            if span.positions.len() == owed {
                for yx in span.positions.as_chunks::<2>().0 {
                    m.positions.push(time);
                    m.positions.push(i32::try_from(yx[0]).unwrap_or(i32::MAX));
                    m.positions.push(i32::try_from(yx[1]).unwrap_or(i32::MAX));
                }
            } else {
                for _ in 0..span.rows {
                    m.positions.extend_from_slice(&[time, 0, 0]);
                }
            }
        }
        // The run's rows, its routed ones and its marks, each with the run's
        // last: where its rows read to.
        let marked = (run.run.marks.iter()).map(|&(k, _)| (run.anchor + k) as i32);
        let rows: Vec<i32> = (m.routes[first..].iter().copied())
            .filter(|&route| route >= 0)
            .chain(marked)
            .collect();
        if let Some(&last) = rows.iter().max() {
            m.ends.extend(rows.into_iter().map(|row| [row, last]));
        }
        if !run.run.marks.is_empty() {
            let rows = lane_rows.get(m.lane as usize).copied().unwrap_or(0) as usize;
            m.marks.resize(rows, 0);
            for &(k, mark) in &run.run.marks {
                if let Some(row) = m.marks.get_mut((run.anchor + k) as usize) {
                    *row = mark;
                }
            }
        }
    }
    for m in &mut out {
        let owed = m.rows.iter().copied().fold(0usize, |a, r| a + r as usize);
        while m.routes.len() < owed {
            m.routes.push(PATCH_ROUTE_DROP);
        }
    }

    for m in &mut out {
        let needs = matched
            .iter()
            .any(|r| r.lane == m.lane && r.run.uses_mrope());
        if !needs {
            continue;
        }
        let rows = lane_rows.get(m.lane as usize).copied().unwrap_or(0);
        let mut runs: Vec<&BoundRun> = matched.iter().filter(|r| r.lane == m.lane).collect();
        runs.sort_by_key(|r| r.anchor);

        m.token_positions = Vec::with_capacity(3 * rows as usize);
        let mut cursor: u32 = lane_base.get(m.lane as usize).copied().unwrap_or(0);
        let mut p: u32 = 0;
        let mut next = 0usize;
        while p < rows {
            match runs.get(next).filter(|r| r.anchor == p) {
                Some(run) => {
                    let start = cursor;
                    let span = &run.run.stills[0].span;
                    // The tokens closing a row are its last columns.
                    let (gh, gw) = (span.grid.h.max(1), span.grid.w.max(1) + span.row_end);
                    let hw = gh * gw;
                    for k in 0..run.rows.min(rows - p) {
                        let t = k / hw;
                        let rem = k % hw;
                        for axis in [t, rem / gw, rem % gw] {
                            m.token_positions.push(
                                i32::try_from(start.saturating_add(axis)).unwrap_or(i32::MAX),
                            );
                        }
                    }
                    cursor = cursor.saturating_add(run.run.position_span());
                    p = p.saturating_add(run.rows);
                    next += 1;
                }
                None => {
                    let at = i32::try_from(cursor).unwrap_or(i32::MAX);
                    m.token_positions.extend_from_slice(&[at, at, at]);
                    cursor = cursor.saturating_add(1);
                    p += 1;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use media::front::Grid;

    fn span(rows: u32) -> Arc<EncodedSpan> {
        Arc::new(EncodedSpan {
            token_count: rows,
            position_span: rows,
            grid: Grid::still(1, rows),
            patch_grid: Grid::still(1, rows),
            uses_mrope: false,
            payload: vec![128; rows as usize],
            rows,
            positions: Vec::new(),
            ..Default::default()
        })
    }

    fn at(at: u32, span: &Arc<EncodedSpan>) -> Bound {
        Bound {
            at,
            run: Run::one(Arc::clone(span)),
        }
    }

    #[test]
    fn media_every_case() {
        overlapping_runs_are_refused_by_name();
        a_still_s_blocks_route_past_its_marked_rows();
        a_run_s_stills_land_where_each_is_laid();
        a_clip_s_frames_land_apart_and_are_read_together();
        a_row_s_end_is_its_last_column_by_m_rope();
    }

    // A frame of 2 x 2 blocks, each row closed by a newline, between two
    // text tokens: the numbers of a release whose tower lays its rows so.
    fn a_row_s_end_is_its_last_column_by_m_rope() {
        let image = media::front::Image {
            patch: 1,
            frames: 1,
            block: 1,
            mrope: true,
            row_end: 1,
            end: 0,
        };
        let rgb = media::front::Rgb8::new(2, 2, vec![0; 12]).expect("a frame");
        let span = Arc::new(image.cut(&rgb).expect("cuts"));
        assert_eq!((span.token_count, span.position_span), (6, 3));
        let bound = bind(0, 8, &[at(1, &span)]).expect("binds");
        let laid = lane_media(&bound, &[8], &[5]);
        #[rustfmt::skip]
        let want = [
            5, 5, 5,
            6, 6, 6,  6, 6, 7,  6, 6, 8,
            6, 7, 6,  6, 7, 7,  6, 7, 8,
            9, 9, 9,
        ];
        assert_eq!(laid[0].token_positions, want);
    }

    fn marked_span() -> Arc<EncodedSpan> {
        marked(64)
    }

    // Unlimited-OCR's cut: blocks of 4 x 4 patches, each row of blocks
    // closed by a newline and the still by a separator.
    fn marked(side: u32) -> Arc<EncodedSpan> {
        let image = media::front::Image {
            patch: 1,
            frames: 1,
            block: 4,
            mrope: false,
            row_end: 1,
            end: 1,
        };
        let pixels = vec![0; (side * side * 3) as usize];
        let rgb = media::front::Rgb8::new(side, side, pixels).expect("a frame");
        Arc::new(image.cut(&rgb).expect("cuts"))
    }

    /// Unlimited-OCR's page of two tiles side by side, then its whole: the
    /// tiles' block rows interleaved, each closed by a newline, the whole's
    /// after them, the separator last.
    fn a_run_s_stills_land_where_each_is_laid() {
        let (tile, whole) = (marked(8), marked(16));
        let (cols, side, base) = (2u32, 2u32, 4u32);
        let wide = cols * side + 1;
        let local = side * wide;
        let rows = local + base * (base + 1) + 1;
        let laid = |span: &Arc<EncodedSpan>, offset, stride| Laid {
            span: Arc::clone(span),
            lay: Lay::At(Strided { offset, stride }),
            time: 0,
        };
        let stills = vec![
            laid(&tile, 0, wide),
            laid(&tile, side, wide),
            laid(&whole, local, base + 1),
        ];
        let row_ends: Vec<u32> = (0..side)
            .map(|r| r * wide + cols * side)
            .chain((0..base).map(|r| local + r * (base + 1) + base))
            .collect();
        let run = Run::stated(rows, stills.clone(), &row_ends, &[rows - 1], &[]).expect("a run");
        let bound = Bound { at: 3, run };
        let matched = bind(0, rows + 4, &[bound]).expect("binds");
        let media = lane_media(&matched, &[rows + 4], &[0]);
        let m = &media[0];
        assert_eq!(m.rows, [64, 64, 256]);
        let landed: Vec<i32> = m.routes.iter().copied().filter(|&r| r >= 0).collect();
        // The first tile's two rows, the second's, the whole's sixteen.
        assert_eq!(&landed[..8], &[3, 4, 8, 9, 5, 6, 10, 11]);
        assert_eq!(landed[8], 3 + local as i32);
        assert_eq!(landed.len(), 4 + 4 + 16);
        for (row, &mark) in m.marks.iter().enumerate() {
            let want = match row as u32 {
                r if r == 3 + rows - 1 => MARK_END,
                r if r >= 3 && row_ends.contains(&(r - 3)) => MARK_ROW_END,
                _ => 0,
            };
            assert_eq!(mark, want, "row {row}");
        }
        m.validate(rows + 4).expect("a lane's media");

        // Refused by name: a stride under the width, a row filled twice,
        // blocks and marks short of the run, a still past the run, no still.
        let refused = |stills: Vec<Laid>, ends: &[u32]| {
            Run::stated(rows, stills, &row_ends, ends, &[])
                .unwrap_err()
                .name()
        };
        let mut narrow = stills.clone();
        narrow[0] = laid(&tile, 0, 1);
        assert_eq!(refused(narrow, &[rows - 1]), "StillsStride");
        let mut twice = stills.clone();
        twice[1] = laid(&tile, 0, wide);
        assert_eq!(refused(twice, &[rows - 1]), "StillsOverlap");
        assert_eq!(refused(stills.clone(), &[]), "StillsCount");
        let mut past = stills.clone();
        past[2] = laid(&whole, local, base + 2);
        assert_eq!(refused(past, &[rows - 1]), "StillsPastRun");
        assert_eq!(refused(Vec::new(), &[]), "StillsEmpty");
        let placed = |row, col| Laid {
            span: Arc::clone(&tile),
            lay: Lay::Placed { row, col },
            time: 0,
        };
        let mut twice = stills.clone();
        twice.extend([placed(0, 1), placed(0, 1)]);
        assert_eq!(refused(twice, &[rows - 1]), "StillsPlaced");

        // Placed stills land at no row; their payload rows carry their
        // places and the mosaic's extent, the laid ones none.
        let mut mosaic = stills.clone();
        mosaic.extend([placed(0, 0), placed(1, 2)]);
        let run = Run::stated(rows, mosaic, &row_ends, &[rows - 1], &[]).expect("a run");
        assert!(!run.cuts_by_still());
        let m = &lane_media(
            &[BoundRun {
                lane: 0,
                anchor: 0,
                rows,
                run,
            }],
            &[rows],
            &[0],
        )[0];
        let laid_rows: usize = stills.iter().map(|l| l.span.rows as usize).sum();
        let t = tile.rows as usize;
        assert_eq!(m.runs, vec![0; stills.len() + 2]);
        assert_eq!(m.places.len(), 4 * (laid_rows + 2 * t));
        assert_eq!(m.places[..4], [-1; 4]);
        assert_eq!(m.places[4 * laid_rows..4 * laid_rows + 4], [0, 0, 2, 3]);
        assert_eq!(
            m.places[4 * (laid_rows + t)..4 * (laid_rows + t) + 4],
            [1, 2, 2, 3]
        );
    }

    /// Two frames of a clip read together, a stamp of two tokens between
    /// them: each lands at its own rows, its patches at its time, the stamp's
    /// rows left the prompt's; a fire holds both frames whichever rows it
    /// takes.
    fn a_clip_s_frames_land_apart_and_are_read_together() {
        let frame = span(3);
        let clip = |text: &[u32]| {
            let laid = |offset, time| Laid {
                span: Arc::clone(&frame),
                lay: Lay::At(Strided { offset, stride: 3 }),
                time,
            };
            Run::stated(8, vec![laid(0, 0), laid(5, 1)], &[], &[], text)
        };
        assert_eq!(clip(&[3]).unwrap_err().name(), "StillsCount");
        assert_eq!(clip(&[3, 5]).unwrap_err().name(), "StillsOverlap");
        let run = clip(&[4, 3]).expect("a run");
        assert!(!run.cuts_by_still());
        assert!(Arc::ptr_eq(&run, &run.landing_in(5, 8)));
        let matched = bind(0, 10, &[Bound { at: 1, run }]).expect("binds");
        let m = &lane_media(&matched, &[10], &[0])[0];
        assert_eq!(m.routes, [1, 2, 3, 6, 7, 8]);
        assert_eq!(m.runs, [0, 0]);
        let times: Vec<i32> = m.positions.iter().copied().step_by(3).collect();
        assert_eq!(times, [0, 0, 0, 1, 1, 1]);
        assert!(
            m.ends
                .iter()
                .all(|[row, last]| ![4, 5].contains(row) && *last == 8)
        );
    }

    fn a_still_s_blocks_route_past_its_marked_rows() {
        let s = marked_span();
        assert_eq!(s.token_count, 16 * (16 + 1) + 1);
        // A text row, the still's opening marker, its run, its closing one.
        let lane_rows = 1 + 1 + 273 + 1;
        let matched = bind(0, lane_rows, &[at(2, &s)]).expect("binds");
        assert_eq!((matched[0].anchor, matched[0].rows), (2, 273));
        let media = lane_media(&matched, &[lane_rows], &[0]);
        let m = &media[0];
        // 256 blocks land on token rows, the 4096 - 256 patch rows past them
        // are dropped.
        assert_eq!(m.routes.len(), 64 * 64);
        let landed: Vec<i32> = m.routes.iter().copied().filter(|&r| r >= 0).collect();
        assert_eq!(landed.len(), 256);
        assert_eq!(&landed[14..18], &[16, 17, 19, 20]);
        assert_eq!(*landed.last().unwrap(), 2 + 270);
        // One mark per lane row: the newline after each 16 blocks, the
        // separator last, nothing on the text around the run.
        assert_eq!(m.marks.len(), lane_rows as usize);
        for (row, &mark) in m.marks.iter().enumerate() {
            let k = row as i32 - 2;
            let want = if k == 272 {
                media::front::MARK_END
            } else if (0..272).contains(&k) && k % 17 == 16 {
                media::front::MARK_ROW_END
            } else {
                0
            };
            assert_eq!(mark, want, "row {row}");
        }
        assert!(landed.iter().all(|&r| m.marks[r as usize] == 0));
        m.validate(lane_rows)
            .expect("the marks are one per lane row");
    }

    fn overlapping_runs_are_refused_by_name() {
        let (a, b) = (span(2), span(4));
        let err = bind(0, 9, &[at(1, &a), at(2, &b)]).unwrap_err();
        assert_eq!(err.name(), "MediaOverlap");
        assert_eq!(
            err,
            Refusal::Overlap {
                index: 1,
                at: 2,
                ahead_ends: 3
            }
        );
        // Out of order is an overlap of the one ahead.
        let err = bind(0, 9, &[at(5, &a), at(0, &a)]).unwrap_err();
        assert_eq!(err.name(), "MediaOverlap");
        assert!(err.to_string().contains("ends at 7"), "{err}");
    }
}
