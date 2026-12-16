//! Where a prompt is cut into pieces: host cuts, rows of lanes, checkpoint rows.

/// One indivisible media span on lane 0, relative to the current pass's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MediaSpan {
    /// First token row of the span.
    pub(super) start: u32,
    /// Exclusive end token row of the span (`start + token_rows`).
    pub(super) end: u32,
    /// Vision-tower patch rows this span carries.
    pub(super) patch_rows: u32,
}

/// Per-fire media caps respected when cutting a single-lane pass with media
/// (`0` = unbounded).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct MediaCutCaps {
    pub(super) max_images: u32,
    pub(super) max_patch_rows: u32,
}

/// Builds sorted lane-0 [`MediaSpan`]s from `matched` after `supplied` prefix
/// rows were mapped in from KV cache.
pub(super) fn media_spans_from_matched(
    matched: &[crate::pipeline::media::MatchedRun],
    supplied: u32,
) -> Vec<MediaSpan> {
    let mut spans: Vec<MediaSpan> = matched
        .iter()
        .filter(|run| run.lane == 0 && run.rows > 0)
        .map(|run| {
            let start = run.anchor.saturating_sub(supplied);
            MediaSpan {
                start,
                end: start.saturating_add(run.rows),
                patch_rows: run.span.rows,
            }
        })
        .collect();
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
/// Never splits inside any span `[span.start, span.end)`; cuts at page
/// boundaries before the first media span (so prefix pages seal) and at page or
/// span boundaries thereafter so any pass whose individual spans fit is cut
/// into fire-sized pieces.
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

    // Phase 1: cut the text prefix before the first media span on page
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

    // Phase 2: greedily cut the media-bearing tail at page or span boundaries,
    // never splitting inside a span and keeping each piece within `share` and
    // `caps` whenever every single span fits.
    let inside_span = |pos: u32| -> Option<MediaSpan> {
        spans.iter().copied().find(|s| s.start < pos && pos < s.end)
    };
    while from < rows {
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
            let next_imgs = imgs.saturating_add(1);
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
    lane.adapter.is_none() && lane.inputs.is_empty() && !lane.kv_less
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
    // passes with `MatchedRun`s then refine per-piece `req.media` via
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
                for row in media.routes.iter_mut().filter(|row| **row >= 0) {
                    *row -= from as i32;
                }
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

/// Populates `piece_req.media` (and lagged M-RoPE `lane.positions` on text-only
/// pieces after an earlier media span) for a cut piece `[from, to)` of a
/// single-lane pass whose spans are described by `matched`.
pub(super) fn apply_piece_media(
    piece_req: &mut crate::engine::FireRequest,
    full: &crate::engine::FireRequest,
    matched: &[crate::pipeline::media::MatchedRun],
    from: u32,
    to: u32,
) {
    let piece_matched: Vec<crate::pipeline::media::MatchedRun> = matched
        .iter()
        .filter(|run| {
            run.lane == 0 && run.anchor >= from && run.anchor.saturating_add(run.rows) <= to
        })
        .map(|run| crate::pipeline::media::MatchedRun {
            lane: 0,
            anchor: run.anchor - from,
            rows: run.rows,
            span: std::sync::Arc::clone(&run.span),
        })
        .collect();
    let full_mrope: Option<&[i32]> = full
        .media
        .iter()
        .find(|m| m.lane == 0 && m.token_positions.len() >= 3 * to as usize)
        .map(|m| m.token_positions.as_slice());

    if piece_matched.is_empty() {
        piece_req.media.clear();
        if let Some(token_positions) = full_mrope
            && first_media_row(full).is_some_and(|first| from > first)
            && let Some(lane) = piece_req.lanes.first_mut()
        {
            lane.positions = (from as usize..to as usize)
                .map(|r| u32::try_from(token_positions[3 * r]).unwrap_or(0))
                .collect();
        }
        return;
    }

    let piece_rows = to.saturating_sub(from);
    let piece_base = piece_req
        .lanes
        .first()
        .map_or(0, |l| l.positions.first().copied().unwrap_or(l.kv.held));
    piece_req.media =
        crate::pipeline::media::lane_media(&piece_matched, &[piece_rows], &[piece_base]);
    if let Some(token_positions) = full_mrope
        && let Some(media) = piece_req.media.first_mut()
    {
        media.token_positions = token_positions[3 * from as usize..3 * to as usize].to_vec();
    }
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

/// The leading rows whose KV is their tokens' alone (before any media row), so their pages seal.
pub(super) fn keyed_rows(req: &crate::engine::FireRequest) -> u32 {
    let [lane] = req.lanes.as_slice() else {
        return 0;
    };
    let held = lane.kv.held;
    let keyed = plain_lane(lane)
        && lane.mask.is_none()
        && !lane.tokens.contains(&u32::MAX)
        && (lane.positions.is_empty()
            || lane
                .positions
                .iter()
                .enumerate()
                .all(|(i, &at)| at == held + i as u32));
    if !keyed {
        return 0;
    }
    let rows = u32::try_from(lane.tokens.len()).unwrap_or(u32::MAX);
    first_media_row(req).unwrap_or(rows).min(rows)
}

/// The rows a pass over `rows` keeps its state at: those the inferlet asks
/// for (`asked`), each floored to whole pages and within the `keyed` pages
/// the pass keys. The runtime keeps none unasked: where a state is kept is
/// the inferlet's (and its policy's) to say.
pub(crate) fn checkpoint_rows(
    asked: &[u32],
    rows: std::ops::Range<u64>,
    page_size: u32,
    keyed: usize,
) -> Vec<u64> {
    let page = u64::from(page_size.max(1));
    let mut at: Vec<u64> = asked
        .iter()
        .map(|&row| u64::from(row) / page * page)
        .filter(|&row| rows.start < row && row <= rows.end && row / page <= keyed as u64)
        .collect();
    at.sort_unstable();
    at.dedup();
    at
}
