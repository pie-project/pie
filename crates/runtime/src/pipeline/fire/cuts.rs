//! Where a prompt is cut into pieces: host cuts, rows of lanes, checkpoint rows.

/// A picture span on lane 0, relative to the current pass's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MediaSpan {
    /// First token row of the span.
    pub(super) start: u32,
    /// Exclusive end token row of the span (`start + token_rows`).
    pub(super) end: u32,
    /// Vision-tower patch rows this span carries.
    pub(super) patch_rows: u32,
    /// The stills it carries.
    pub(super) images: u32,
    /// Where a still of a run cut by still lands, its rows the pass's;
    /// none for a run held whole.
    pub(super) lines: Option<crate::pipeline::media::Lines>,
}

impl MediaSpan {
    fn touches(&self, from: u32, to: u32) -> bool {
        match self.lines {
            Some(lines) => lines.touches(i64::from(from), i64::from(to)),
            None => self.start < to && from < self.end,
        }
    }

    /// The first of its rows at `row` or past it.
    fn first_from(&self, row: u32) -> Option<u32> {
        match self.lines {
            Some(lines) => lines
                .first_from(i64::from(row))
                .and_then(|at| u32::try_from(at).ok()),
            None => (self.end > row).then_some(self.start.max(row)),
        }
    }
}

/// Per-fire media caps respected when cutting a single-lane pass with media
/// (`0` = unbounded).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct MediaCutCaps {
    pub(super) max_images: u32,
    pub(super) max_patch_rows: u32,
    pub(super) split_rows: bool,
}

/// Builds sorted lane-0 [`MediaSpan`]s from `matched` after `supplied` prefix
/// rows were mapped in from KV cache: a span a still where the pass is cut
/// by still (`split`) and its run's stills each land at rows of their own.
pub(super) fn media_spans_from_matched(
    matched: &[crate::pipeline::media::BoundRun],
    supplied: u32,
    split: bool,
) -> Vec<MediaSpan> {
    let mut spans: Vec<MediaSpan> = Vec::new();
    for run in matched.iter().filter(|run| run.lane == 0 && run.rows > 0) {
        let start = run.anchor.saturating_sub(supplied);
        if split && run.run.cuts_by_still() {
            let by = i64::from(run.anchor) - i64::from(supplied);
            for laid in &run.run.stills {
                let Some(lines) = laid.lines().map(|l| l.shifted(by)) else {
                    continue;
                };
                let first = lines.first_from(0).unwrap_or(0);
                spans.push(MediaSpan {
                    start: u32::try_from(first).unwrap_or(0),
                    end: u32::try_from(lines.end().max(0)).unwrap_or(u32::MAX),
                    patch_rows: laid.span.rows,
                    images: 1,
                    lines: Some(lines),
                });
            }
            continue;
        }
        spans.push(MediaSpan {
            start,
            end: start.saturating_add(run.rows),
            patch_rows: run.run.patch_rows(),
            images: u32::try_from(run.run.stills.len()).unwrap_or(u32::MAX),
            lines: None,
        });
    }
    spans.sort_by_key(|s| (s.start, s.end));
    spans
}

/// Best-effort extraction of lane-0 [`MediaSpan`]s directly from `req.media`
/// when `matched` is not separately supplied (e.g. unit tests constructing a
/// synthetic `FireRequest`).
#[cfg(test)]
fn media_spans_from_req(req: &crate::engine::FireRequest) -> Vec<MediaSpan> {
    let mut spans = Vec::new();
    for media in req.media.iter().filter(|m| m.lane == 0) {
        let mut cur: Option<(u32, u32)> = None;
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for &route in &media.routes {
            if let Ok(row) = u32::try_from(route) {
                match cur {
                    Some((start, end)) if row == end => cur = Some((start, end + 1)),
                    Some(run) => {
                        runs.push(run);
                        cur = Some((row, row + 1));
                    }
                    None => cur = Some((row, row + 1)),
                }
            }
        }
        if let Some(run) = cur {
            runs.push(run);
        }
        for (idx, (start, end)) in runs.into_iter().enumerate() {
            let patch_rows = media.rows.get(idx).copied().unwrap_or(end - start);
            spans.push(MediaSpan {
                start,
                end,
                patch_rows,
                images: 1,
                lines: None,
            });
        }
    }
    spans.sort_by_key(|s| (s.start, s.end));
    spans
}

/// Each piece ends on a page boundary where one does not split a media span,
/// or on a span boundary otherwise; the last holds every row the program reads
/// out. The pages before the first media row are a piece of their own, which
/// seals.
/// `tail`: the last rows of the lane an output it reads is computed over.
#[cfg(test)]
pub(super) fn host_cuts(
    req: &crate::engine::FireRequest,
    cuttable: bool,
    share: u32,
    page: u32,
    forced: &[u32],
    tail: u32,
) -> Vec<(u32, u32)> {
    host_cuts_from(req, cuttable, share, page, forced, tail, 0)
}

/// [`host_cuts`] of the rows from `start` on: the rest of a pass cut again
/// once its rung was raised.
#[cfg(test)]
pub(super) fn host_cuts_from(
    req: &crate::engine::FireRequest,
    cuttable: bool,
    share: u32,
    page: u32,
    forced: &[u32],
    tail: u32,
    start: u32,
) -> Vec<(u32, u32)> {
    let spans = media_spans_from_req(req);
    host_cuts_from_with_media(
        req,
        cuttable,
        share,
        page,
        forced,
        tail,
        start,
        &spans,
        MediaCutCaps::default(),
    )
}

/// [`host_cuts_from`] with explicit lane-0 media spans and per-fire media caps.
/// Cuts at page boundaries before the first media span (so prefix pages seal).
/// Picture rows can share those cuts when the model allows splitting.
#[allow(clippy::too_many_arguments)]
pub(super) fn host_cuts_from_with_media(
    req: &crate::engine::FireRequest,
    cuttable: bool,
    share: u32,
    page: u32,
    forced: &[u32],
    tail: u32,
    start: u32,
    spans: &[MediaSpan],
    caps: MediaCutCaps,
) -> Vec<(u32, u32)> {
    let rows =
        |lane: &crate::engine::FireLane| u32::try_from(lane.tokens.len()).unwrap_or(u32::MAX);
    let [lane] = req.lanes.as_slice() else {
        return vec![(0, req.lanes.first().map_or(0, rows))];
    };
    let rows = rows(lane);
    if !cuttable || !separable_rows(req) {
        return vec![(0, rows)];
    }
    let (held, page) = (lane.kv.held, page.max(1));
    let tail = tail_row(lane, rows, tail);
    if spans.is_empty() {
        let mut ends: Vec<u32> = forced
            .iter()
            .copied()
            .filter(|&end| start < end && end < rows)
            .collect();
        if share > 0 {
            let mut from = start;
            while rows - from > share {
                let mut to = ((held + from + share) / page * page).saturating_sub(held);
                if to <= from {
                    to = from + share;
                }
                ends.push(to);
                from = to;
            }
        }
        ends.retain(|&end| end <= tail);
        ends.push(rows);
        ends.sort_unstable();
        ends.dedup();
        let mut from = start;
        return ends
            .into_iter()
            .map(|to| {
                let cut = (from, to);
                from = to;
                cut
            })
            .collect();
    }

    let mut ends: Vec<u32> = Vec::new();
    let first_media = spans[0].start;
    let pre_media_end = ((held + first_media) / page * page).saturating_sub(held);
    let mut from = start;

    // First, cut the text prefix before the first media span on page
    // boundaries (and forced checkpoint rows) so those full pages seal.
    if start < pre_media_end && pre_media_end <= tail && pre_media_end < rows {
        for &end in forced {
            if start < end && end < pre_media_end {
                ends.push(end);
            }
        }
        if share > 0 {
            let mut cur = start;
            while pre_media_end - cur > share {
                let mut to = ((held + cur + share) / page * page).saturating_sub(held);
                if to <= cur {
                    to = cur + share;
                }
                if to >= pre_media_end {
                    break;
                }
                ends.push(to);
                cur = to;
            }
        }
        ends.push(pre_media_end);
        from = pre_media_end;
    }

    // Then keep each piece within `share` and `caps` whenever each
    // span's full tower fits. Preserve indivisible spans.
    let inside_span = |pos: u32| -> Option<MediaSpan> {
        spans
            .iter()
            .copied()
            .find(|s| !caps.split_rows && s.start < pos && pos < s.end)
    };
    while from < rows && caps.split_rows {
        let row_limit = if share > 0 {
            from.saturating_add(share).min(rows)
        } else {
            rows
        };
        // The stills in the order the rows from `from` reach them; the
        // piece ends before the first that its caps do not hold.
        let mut reached: Vec<(u32, MediaSpan)> = (spans.iter())
            .filter_map(|s| Some((s.first_from(from).filter(|&at| at < row_limit)?, *s)))
            .collect();
        reached.sort_by_key(|&(at, _)| at);
        let mut media_limit = rows;
        let (mut imgs, mut patches) = (0u32, 0u32);
        for (at, span) in reached {
            let next_imgs = imgs.saturating_add(span.images);
            let next_patches = patches.saturating_add(span.patch_rows);
            let over = (caps.max_images > 0 && next_imgs > caps.max_images)
                || (caps.max_patch_rows > 0 && next_patches > caps.max_patch_rows);
            if over && imgs > 0 {
                media_limit = at;
                break;
            }
            imgs = next_imgs;
            patches = next_patches;
        }
        let hard_limit = row_limit.min(media_limit);
        if hard_limit >= rows {
            break;
        }
        let limit = hard_limit.min(tail);
        if limit <= from {
            break;
        }
        // The latest cut no still straddles, so none is computed twice:
        // the end of a still the piece holds, or the limit itself; else
        // the limit off a page's end, the stills it straddles carried again.
        let straddles =
            |cut: u32| (spans.iter()).any(|s| s.touches(from, cut) && s.touches(cut, u32::MAX));
        let aligned = ((held + limit) / page * page).saturating_sub(held);
        let to = (spans.iter())
            .filter(|s| s.touches(from, limit))
            .map(|s| s.end)
            .chain([limit])
            .filter(|&cut| from < cut && cut <= limit && !straddles(cut))
            .max()
            .unwrap_or(if aligned > from { aligned } else { limit });
        if to >= rows {
            break;
        }
        ends.push(to);
        from = to;
    }
    while from < rows && !caps.split_rows {
        let row_limit = if share > 0 {
            from.saturating_add(share).min(rows)
        } else {
            rows
        };
        let mut media_limit = rows;
        let mut imgs = 0u32;
        let mut patches = 0u32;
        for &span in spans {
            if span.end <= from {
                continue;
            }
            if span.start >= row_limit {
                break;
            }
            let next_imgs = imgs.saturating_add(span.images);
            let next_patches = patches.saturating_add(span.patch_rows);
            let over_imgs = caps.max_images > 0 && next_imgs > caps.max_images;
            let over_patches = caps.max_patch_rows > 0 && next_patches > caps.max_patch_rows;
            if (over_imgs || over_patches) && (imgs > 0 || span.start > from) {
                media_limit = span.start;
                break;
            }
            imgs = next_imgs;
            patches = next_patches;
        }
        let hard_limit = row_limit.min(media_limit);
        if hard_limit >= rows {
            break;
        }
        let mut limit = hard_limit.min(tail);
        if limit <= from {
            break;
        }
        if let Some(span) = inside_span(limit) {
            if span.start > from {
                limit = span.start;
            } else if span.end <= tail && span.end < rows {
                // Indivisible span starting right at `from` exceeds `share`:
                // take the whole span as one piece so cutting still makes
                // progress across the rest of the pass.
                limit = span.end;
            } else {
                break;
            }
        }
        let aligned = ((held + limit) / page * page).saturating_sub(held);
        let to = if aligned > from && inside_span(aligned).is_none() {
            aligned
        } else {
            limit
        };
        if to <= from || to >= rows {
            break;
        }
        ends.push(to);
        from = to;
    }

    // A checkpoint past the first media, none of which it stands inside.
    ends.extend(forced.iter().copied().filter(|&end| {
        pre_media_end < end
            && start < end
            && end <= tail
            && end < rows
            && !(spans.iter()).any(|s| s.touches(0, end) && s.touches(end, u32::MAX))
    }));
    ends.push(rows);
    ends.sort_unstable();
    ends.dedup();
    let mut cur = start;
    ends.into_iter()
        .map(|to| {
            let cut = (cur, to);
            cur = to;
            cut
        })
        .collect()
}

pub(super) fn plain_rows(req: &crate::engine::FireRequest) -> bool {
    separable_rows(req)
        && req.lanes[0].mask.is_none()
        && matches!(req.lanes[0].readout, ::engine::Readout::Last)
}

/// Cut pieces end before it: the spans move the positions of the rows after
/// them (M-RoPE).
pub(super) fn first_media_row(req: &crate::engine::FireRequest) -> Option<u32> {
    req.media
        .iter()
        .filter(|media| media.lane == 0)
        .flat_map(|media| media.routes.iter())
        .filter_map(|&row| u32::try_from(row).ok())
        .min()
}

/// A mask is a row's own, so a masked lane qualifies.
pub(super) fn separable_rows(req: &crate::engine::FireRequest) -> bool {
    matches!(req.lanes.as_slice(), [lane] if plain_lane(lane)) && req.voxels.is_empty()
}

pub(super) fn plain_lane(lane: &::engine::Lane) -> bool {
    lane.inputs.is_empty() && !lane.kv_less
}

/// The first row the last piece must hold: what the readout names, and the
/// last `tail` rows an output the program reads is computed over.
pub(super) fn tail_row(lane: &::engine::Lane, rows: u32, tail: u32) -> u32 {
    let read = match &lane.readout {
        ::engine::Readout::Last => rows.saturating_sub(1),
        ::engine::Readout::Rows(read) => read.iter().copied().min().unwrap_or(rows),
        ::engine::Readout::None => rows,
    };
    if tail > 0 {
        read.min(rows.saturating_sub(tail))
    } else {
        read
    }
}

/// Every fire but the last runs the model's forward alone: no program stages,
/// channel values or readout.
pub(crate) fn rows_of_lanes(
    full: &crate::engine::FireRequest,
    piece: &[Option<(u32, u32)>],
    last: bool,
    page: u32,
) -> crate::engine::FireRequest {
    let mut req = full.clone();
    req.lanes = full
        .lanes
        .iter()
        .zip(piece)
        .filter_map(|(lane, &rows)| {
            let (from, to) = rows?;
            let mut lane = lane.clone();
            // (the pass's rows past the piece run past it too)
            let past = u32::try_from(lane.tokens.len()).unwrap_or(u32::MAX) - to;
            lane.rows_left = lane.rows_left.map(|left| left.saturating_add(past));
            let (a, b) = (from as usize, to as usize);
            lane.tokens = lane.tokens[a..b].to_vec();
            if !lane.positions.is_empty() {
                lane.positions = lane.positions[a..b].to_vec();
            }
            // A row's mask counts its columns from the boundary its piece
            // states ([`restate_boundary`]): its rows are cut, its columns not.
            if let Some(::engine::Masking::Rows(masks)) = &mut lane.mask {
                *masks = masks[a..b].to_vec();
            }
            lane.kv.held += from;
            let len = lane.kv.held + (to - from);
            lane.pages.truncate(len.div_ceil(page.max(1)) as usize);
            if last {
                if let ::engine::Readout::Rows(read) = &mut lane.readout {
                    for row in read.iter_mut() {
                        *row -= from;
                    }
                }
            } else {
                lane.readout = ::engine::Readout::None;
            }
            Some(lane)
        })
        .collect();
    if !last {
        req.boundary_program = false;
        req.ring_moves.clear();
    }
    // Slice media for single-lane pieces: pieces holding no media spans drop
    // `req.media` (preserving lagged scalar M-RoPE positions for text rows
    // after an earlier image); a piece holding all of a `StepMedia`'s spans
    // shifts its routes and slices `token_positions` to `[from, to)`. Multi-span
    // passes with `BoundRun`s then refine per-piece `req.media` via
    // [`apply_piece_media`].
    if let Some((from, to)) = piece.first().copied().flatten() {
        let first_media = first_media_row(full);
        let mut kept_media = Vec::with_capacity(req.media.len());
        let mut mrope_after_media: Option<Vec<i32>> = None;
        for mut media in req.media.drain(..) {
            let has_in_piece = media
                .routes
                .iter()
                .any(|&row| row >= from as i32 && row < to as i32);
            if has_in_piece {
                crate::pipeline::media::clip_routes(&mut media.routes, from, to);
                crate::pipeline::media::clip_ends(&mut media.ends, from, to);
                if !media.token_positions.is_empty()
                    && media.token_positions.len() >= 3 * to as usize
                {
                    media.token_positions =
                        media.token_positions[3 * from as usize..3 * to as usize].to_vec();
                }
                if !media.marks.is_empty() && media.marks.len() >= to as usize {
                    media.marks = media.marks[from as usize..to as usize].to_vec();
                }
                kept_media.push(media);
            } else if media.lane == 0
                && !media.token_positions.is_empty()
                && media.token_positions.len() >= 3 * to as usize
                && first_media.is_some_and(|first| from > first)
            {
                mrope_after_media = Some(media.token_positions);
            }
        }
        req.media = kept_media;
        if req.media.is_empty()
            && let Some(token_positions) = mrope_after_media
            && let Some(lane) = req.lanes.first_mut()
        {
            lane.positions = (from as usize..to as usize)
                .map(|r| u32::try_from(token_positions[3 * r]).unwrap_or(0))
                .collect();
        }
    } else {
        req.media.clear();
    }
    req.single_token_mode = req.lanes.iter().all(|lane| lane.tokens.len() == 1);
    req
}

/// Keep only the stills whose blocks land in the piece `[from, to)`, each
/// tower input whole, and route the rows it holds.
/// [`rows_of_lanes`] already sliced the M-RoPE positions and marks.
pub(super) fn apply_piece_media(
    piece_req: &mut crate::engine::FireRequest,
    matched: &[crate::pipeline::media::BoundRun],
    from: u32,
    to: u32,
) {
    let piece_matched: Vec<crate::pipeline::media::BoundRun> = matched
        .iter()
        .filter(|run| run.lane == 0 && run.anchor < to && from < run.anchor + run.rows)
        .map(|run| {
            let anchor = i64::from(run.anchor);
            crate::pipeline::media::BoundRun {
                run: run
                    .run
                    .landing_in(i64::from(from) - anchor, i64::from(to) - anchor),
                ..run.clone()
            }
        })
        .collect();
    let mut media = crate::pipeline::media::lane_media(&piece_matched, &[], &[]);
    if let Some(media) = media.first_mut() {
        if let Some(previous) = piece_req.media.first_mut() {
            media.token_positions = std::mem::take(&mut previous.token_positions);
            media.marks = std::mem::take(&mut previous.marks);
        }
        crate::pipeline::media::clip_routes(&mut media.routes, from, to);
        crate::pipeline::media::clip_ends(&mut media.ends, from, to);
    }
    piece_req.media = media;
}

/// Several lanes are cut alike and aligned at their ends, so the last piece
/// holds every lane's read-out rows.
#[cfg(test)]
pub(crate) fn pass_pieces(
    req: &crate::engine::FireRequest,
    cuttable: bool,
    lanes_cuttable: bool,
    share: u32,
    page: u32,
    forced: &[u32],
    tails: &[u32],
) -> Vec<Vec<Option<(u32, u32)>>> {
    let spans = media_spans_from_req(req);
    pass_pieces_with_media(
        req,
        cuttable,
        lanes_cuttable,
        share,
        page,
        forced,
        tails,
        &spans,
        MediaCutCaps::default(),
    )
}

/// [`pass_pieces`] with explicit lane-0 media spans and per-fire media caps.
#[allow(clippy::too_many_arguments)]
pub(super) fn pass_pieces_with_media(
    req: &crate::engine::FireRequest,
    cuttable: bool,
    lanes_cuttable: bool,
    share: u32,
    page: u32,
    forced: &[u32],
    tails: &[u32],
    spans: &[MediaSpan],
    caps: MediaCutCaps,
) -> Vec<Vec<Option<(u32, u32)>>> {
    let tail = |lane: usize| tails.get(lane).copied().unwrap_or(0);
    let whole = || {
        vec![
            req.lanes
                .iter()
                .map(|lane| Some((0, u32::try_from(lane.tokens.len()).unwrap_or(u32::MAX))))
                .collect(),
        ]
    };
    if req.lanes.len() <= 1 {
        return host_cuts_from_with_media(
            req,
            cuttable,
            share,
            page,
            forced,
            tail(0),
            0,
            spans,
            caps,
        )
        .into_iter()
        .map(|cut| vec![Some(cut)])
        .collect();
    }
    if !cuttable || !lanes_cuttable || !separable_lanes(req) {
        return whole();
    }
    let page = page.max(1);
    let lanes = u32::try_from(req.lanes.len()).unwrap_or(u32::MAX);
    let share = (share / lanes / page * page).max(page);
    let per_lane: Vec<Vec<(u32, u32)>> = req
        .lanes
        .iter()
        .enumerate()
        .map(|(at, lane)| {
            let one = crate::engine::FireRequest::one(lane.clone());
            host_cuts_from_with_media(
                &one,
                true,
                share,
                page,
                &[],
                tail(at),
                0,
                &[],
                MediaCutCaps::default(),
            )
        })
        .collect();
    let count = per_lane.iter().map(Vec::len).max().unwrap_or(1);
    (0..count)
        .map(|at| {
            per_lane
                .iter()
                .map(|cuts| {
                    (at + cuts.len())
                        .checked_sub(count)
                        .map(|index| cuts[index])
                })
                .collect()
        })
        .collect()
}

pub(super) fn separable_lanes(req: &crate::engine::FireRequest) -> bool {
    req.media.is_empty()
        && req.voxels.is_empty()
        && req.lanes.iter().all(|lane| {
            lane.group.is_none() && separable_rows(&crate::engine::FireRequest::one(lane.clone()))
        })
}

/// The rows whose KV is what their tokens and the media among them make it
/// (all or none), so their pages may seal. A lane that reads a clip's voxels
/// is none of these: its tokens stand in for them, all alike.
pub(super) fn keyed_rows(req: &crate::engine::FireRequest, lag: u32) -> u32 {
    let [lane] = req.lanes.as_slice() else {
        return 0;
    };
    let keyed = plain_lane(lane)
        && req.voxels.is_empty()
        && lane.mask.is_none()
        && !lane.tokens.contains(&u32::MAX)
        && at_its_slots(lane, lag);
    if !keyed {
        return 0;
    }
    u32::try_from(lane.tokens.len()).unwrap_or(u32::MAX)
}

/// Whether the lane's rows stand where the set's own rows put them: each at
/// its slot, or `lag` behind, past media that moved it.
pub(super) fn at_its_slots(lane: &::engine::Lane, lag: u32) -> bool {
    if lane.positions.is_empty() {
        return lag == 0;
    }
    (lane.kv.held..)
        .zip(&lane.positions)
        .all(|(slot, &at)| at + lag == slot)
}

/// The rows a pass over `rows` keeps its state at: those the inferlet asks
/// for (`asked`), each floored to whole pages, to the start of a picture
/// that would end inside (`whole`), and within the `keyed` pages the pass
/// keys. One a picture ends at (`ends`) stays where it is. The runtime keeps none unasked: where a state is kept is
/// the inferlet's (and its policy's) to say.
pub(crate) fn checkpoint_rows(
    asked: &[u32],
    rows: std::ops::Range<u64>,
    page_size: u32,
    keyed: usize,
    whole: impl Fn(u64) -> u64,
    ends: impl Fn(u64) -> bool,
) -> Vec<u64> {
    let page = u64::from(page_size.max(1));
    let mut at: Vec<u64> = asked
        .iter()
        .map(|&row| u64::from(row))
        .map(|row| {
            if ends(row) {
                row
            } else {
                whole(row / page * page)
            }
        })
        .filter(|&row| rows.start < row && row <= rows.end && row / page <= keyed as u64)
        .collect();
    at.sort_unstable();
    at.dedup();
    at
}
