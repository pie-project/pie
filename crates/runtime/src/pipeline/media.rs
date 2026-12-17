use media::front::EncodedSpan;
use std::sync::Arc;

/// A media span a pass binds a lane, at the row its run starts: where the
/// guest says it stands, never where a token is found.
#[derive(Clone, Debug)]
pub struct Bound {
    pub at: u32,
    pub span: Arc<EncodedSpan>,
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

/// A span's run on a lane: its first row `anchor`, `rows` long.
#[derive(Clone, Debug)]
pub struct BoundRun {
    pub lane: u32,
    pub anchor: u32,
    pub rows: u32,
    pub span: Arc<EncodedSpan>,
}

pub use engine::fire::StepMedia as LaneMedia;

const PATCH_ROUTE_DROP: i32 = -1;

/// Lane `lane`'s `bound` spans as runs over its `rows` tokens, refused where
/// two overlap or one reaches past the lane.
pub fn bind(lane: u32, rows: u32, bound: &[Bound]) -> Result<Vec<BoundRun>, Refusal> {
    let mut ahead_ends = 0u32;
    let mut out = Vec::with_capacity(bound.len());
    for (index, b) in bound.iter().enumerate() {
        let end = u64::from(b.at) + u64::from(b.span.token_count);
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
        ahead_ends = b.at + b.span.token_count;
        out.push(BoundRun {
            lane,
            anchor: b.at,
            rows: b.span.token_count,
            span: Arc::clone(&b.span),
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
        let span = &run.span;
        m.rows.push(span.rows);
        m.patches.extend_from_slice(&span.payload);
        let g = span.patch_grid;
        m.grids.extend(
            [g.t, g.h, g.w]
                .into_iter()
                .map(|n| i32::try_from(n).unwrap_or(i32::MAX)),
        );
        // Each block the tower hands on lands at its token row: past the
        // rows a span marks (a row of blocks' end, the still's), which the
        // model fills itself (`inputs.image_marks()`).
        let blocks = if span.is_marked() {
            span.blocks().min(run.rows)
        } else {
            run.rows
        };
        for k in 0..blocks {
            m.routes.push((run.anchor + span.block_row(k)) as i32);
        }
        if span.is_marked() {
            let rows = lane_rows.get(m.lane as usize).copied().unwrap_or(0) as usize;
            m.marks.resize(rows, 0);
            for (k, mark) in span.marks().into_iter().enumerate() {
                if let Some(row) = m.marks.get_mut(run.anchor as usize + k) {
                    *row = mark;
                }
            }
        }
        let owed = 2 * span.rows as usize;
        if span.positions.len() == owed {
            for yx in span.positions.as_chunks::<2>().0 {
                m.positions.push(0);
                m.positions.push(i32::try_from(yx[0]).unwrap_or(i32::MAX));
                m.positions.push(i32::try_from(yx[1]).unwrap_or(i32::MAX));
            }
        } else {
            for _ in 0..span.rows {
                m.positions.extend_from_slice(&[0, 0, 0]);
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
            .any(|r| r.lane == m.lane && r.span.uses_mrope);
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
                    let g = run.span.grid;
                    let (gh, gw) = (g.h.max(1), g.w.max(1));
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
                    cursor = cursor.saturating_add(run.span.position_span);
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
            row_end: 0,
            end: 0,
        })
    }

    fn at(at: u32, span: &Arc<EncodedSpan>) -> Bound {
        Bound {
            at,
            span: Arc::clone(span),
        }
    }

    #[test]
    fn media_every_case() {
        a_bound_span_runs_from_its_offset();
        two_spans_bind_two_runs_in_order();
        overlapping_runs_are_refused_by_name();
        a_run_past_the_lane_is_refused_by_name();
        a_still_s_blocks_route_past_its_marked_rows();
        a_span_marking_nothing_leaves_the_lane_unmarked();
    }

    fn marked_span() -> Arc<EncodedSpan> {
        // Unlimited-OCR's base view: 16 x 16 blocks of 4 x 4 patches, each
        // row of blocks closed by a newline and the still by a separator.
        let image = media::front::Image {
            patch: 1,
            block: 4,
            mrope: false,
            row_end: 1,
            end: 1,
        };
        let rgb = media::front::Rgb8::new(64, 64, vec![0; 64 * 64 * 3]).expect("a frame");
        Arc::new(image.cut(&rgb).expect("cuts"))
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

    fn a_span_marking_nothing_leaves_the_lane_unmarked() {
        let s = span(3);
        let matched = bind(0, 8, &[at(3, &s)]).expect("binds");
        let media = lane_media(&matched, &[8], &[0]);
        assert!(media[0].marks.is_empty());
        assert_eq!(media[0].routes, vec![3, 4, 5]);
    }

    fn a_bound_span_runs_from_its_offset() {
        let s = span(3);
        let matched = bind(1, 8, &[at(3, &s)]).expect("binds");
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].lane, 1);
        assert_eq!((matched[0].anchor, matched[0].rows), (3, 3));
    }

    fn two_spans_bind_two_runs_in_order() {
        let (a, b) = (span(2), span(4));
        let matched = bind(0, 9, &[at(1, &a), at(5, &b)]).expect("binds");
        assert_eq!((matched[0].anchor, matched[0].rows), (1, 2));
        assert_eq!((matched[1].anchor, matched[1].rows), (5, 4));
        // Abutting runs are two runs.
        assert!(bind(0, 9, &[at(1, &a), at(3, &b)]).is_ok());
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

    fn a_run_past_the_lane_is_refused_by_name() {
        let a = span(4);
        let err = bind(0, 6, &[at(3, &a)]).unwrap_err();
        assert_eq!(err.name(), "MediaPastLane");
        assert_eq!(
            err,
            Refusal::PastLane {
                index: 0,
                end: 7,
                rows: 6
            }
        );
        assert!(
            err.to_string().contains("past the lane's 6 tokens"),
            "{err}"
        );
        assert!(bind(0, 7, &[at(3, &a)]).is_ok());
    }
}
