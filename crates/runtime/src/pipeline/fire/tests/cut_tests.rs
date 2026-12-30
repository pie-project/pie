use super::*;

#[test]
fn cut_every_case() {
    a_long_plain_pass_is_cut_on_page_boundaries();
    a_multi_image_pass_cuts_at_span_boundaries_and_preserves_mrope();
    a_pass_pooling_its_lanes_whole_is_not_cut();
    a_pass_no_fire_may_cut_goes_whole();
    a_lane_reading_voxels_is_not_keyed_by_its_tokens();
    a_piece_holds_its_pictures_ends();
    a_page_is_cut_at_its_tile_rows_and_a_wide_row_finer();
}

/// A page of 2 rows of 3 tiles `tile_px` a side and its whole `whole_px`
/// a side (blocks of 4 x 4 patches), cut by still at `most` patch rows a
/// fire: its cuts, each piece's stills' patch rows, the rows the pieces
/// route (each once where every block lands once) and every row the page's
/// blocks land at, then where the second row of tiles starts.
#[allow(clippy::type_complexity)]
fn cut_page(
    tile_px: u32,
    whole_px: u32,
    most: u32,
) -> (Vec<(u32, u32)>, Vec<Vec<u32>>, Vec<u32>, Vec<u32>, u32) {
    use crate::pipeline::media::{Laid, Lay, Run, Strided};
    let still = |side: u32| {
        let image = media::front::Image {
            patch: 1,
            frames: 1,
            block: 4,
            mrope: false,
            row_end: 1,
            end: 1,
        };
        let rgb = media::front::Rgb8::new(side, side, vec![0; (side * side * 3) as usize])
            .expect("a frame");
        std::sync::Arc::new(image.cut(&rgb).expect("cuts"))
    };
    let (tile, whole) = (still(tile_px), still(whole_px));
    let (rows_of_tiles, cols, side, base) = (2u32, 3u32, tile_px / 4, whole_px / 4);
    let wide = cols * side + 1;
    let local = rows_of_tiles * side * wide;
    let run_rows = local + base * (base + 1) + 1;
    let laid = |span: &std::sync::Arc<media::front::EncodedSpan>, offset, stride| Laid {
        span: std::sync::Arc::clone(span),
        lay: Lay::At(Strided { offset, stride }),
        time: 0,
    };
    let mut stills: Vec<Laid> = (0..rows_of_tiles * cols)
        .map(|t| laid(&tile, (t / cols) * side * wide + (t % cols) * side, wide))
        .collect();
    stills.push(laid(&whole, local, base + 1));
    let row_ends: Vec<u32> = (0..rows_of_tiles * side)
        .map(|r| r * wide + cols * side)
        .chain((0..base).map(|r| local + r * (base + 1) + base))
        .collect();
    let run = Run::stated(run_rows, stills, &row_ends, &[run_rows - 1], &[]).expect("a run");
    let (anchor, rows) = (2u32, run_rows + 6);
    let matched = vec![crate::pipeline::media::BoundRun {
        lane: 0,
        anchor,
        rows: run_rows,
        run,
    }];
    let mut req = prefill_lane(0, rows, 16);
    req.media = crate::pipeline::media::lane_media(&matched, &[rows], &[0]);
    let spans = media_spans_from_matched(&matched, 0, true);
    assert_eq!(spans.len(), 7);
    let caps = MediaCutCaps {
        max_images: 0,
        max_patch_rows: most,
        split_rows: true,
    };
    let cuts = host_cuts_from_with_media(&req, true, 0, 16, &[], 0, 0, &spans, caps);
    let mut landed = Vec::new();
    let media: Vec<Vec<u32>> = (cuts.iter())
        .map(|&(from, to)| {
            let mut piece = rows_of_lanes(&req, &[Some((from, to))], false, 16);
            apply_piece_media(&mut piece, &matched, from, to);
            let Some(m) = piece.media.first() else {
                return Vec::new();
            };
            landed.extend(
                (m.routes.iter())
                    .filter(|&&r| r >= 0)
                    .map(|&r| r as u32 + from),
            );
            m.rows.clone()
        })
        .filter(|m| !m.is_empty())
        .collect();
    landed.sort_unstable();
    let mut every: Vec<u32> = (req.media[0].routes.iter())
        .filter(|&&r| r >= 0)
        .map(|&r| r as u32)
        .collect();
    every.sort_unstable();
    (cuts, media, landed, every, anchor + side * wide)
}

/// Where a fire holds a row of tiles, a page is cut at each row's end, no
/// tile carried twice, the whole a piece of its own; where it holds two,
/// finer, every block still routed in the one piece holding its row. A
/// card's fallback ceiling of 4,096 patch rows, under Unlimited-OCR's row
/// of three 1,600-patch tiles, cuts and serves the same page.
fn a_page_is_cut_at_its_tile_rows_and_a_wide_row_finer() {
    let (cuts, media, landed, every, second) = cut_page(8, 16, 3 * 64);
    assert_eq!(cuts[0], (0, second));
    assert_eq!(media, [vec![64; 3], vec![64; 3], vec![256]]);
    assert_eq!(landed, every, "each block routed once");
    let (_, media, landed, every, _) = cut_page(8, 16, 2 * 64);
    assert!(
        (media.iter()).all(|m| m.iter().sum::<u32>() <= 2 * 64 || m.as_slice() == [256]),
        "{media:?}"
    );
    assert_eq!(landed, every, "each block routed once");
    let (_, media, landed, every, _) = cut_page(40, 64, 4096);
    assert!(
        (media.iter()).all(|m| m.iter().sum::<u32>() <= 4096),
        "{media:?}"
    );
    assert_eq!(media.last(), Some(&vec![4096]));
    assert_eq!(landed, every, "each block routed once");
}

/// A pass whose rows only read each other whole is never cut, at any share:
/// a cacheless encoder's lane (`kv_less`: no cache carries one piece's rows
/// to the next), a lane reading voxels or carrying inputs. One past the fire top goes whole to admission, which refuses it
/// by name (`scheduler::batch`'s
/// `a_pass_past_the_top_that_no_fire_cuts_is_refused_by_name`).
fn a_pass_no_fire_may_cut_goes_whole() {
    let mut encoder = prefill_lane(0, 200, 16);
    encoder.lanes[0].kv_less = true;
    assert_eq!(host_cuts(&encoder, true, 32, 16, &[64], 0), [(0, 200)]);
    let mut two = encoder.clone();
    two.lanes.push(encoder.lanes[0].clone());
    assert_eq!(
        pass_pieces(&two, true, true, 32, 16, &[], &[0, 0]),
        [vec![Some((0, 200)), Some((0, 200))]]
    );
    let mut voxels = prefill_lane(0, 200, 16);
    voxels.voxels.push(::engine::fire::StepVoxels {
        lane: 0,
        clips: vec![[1, 10, 20]],
        payload: Vec::new(),
        input: 0,
    });
    assert_eq!(host_cuts(&voxels, true, 32, 16, &[], 0), [(0, 200)]);
}

/// A lane that reads a clip's voxels is named by no tokens: they stand in for
/// its rows, the same whatever the clip, so another clip of as many rows would
/// find its pages.
fn a_lane_reading_voxels_is_not_keyed_by_its_tokens() {
    let mut pass = prefill_lane(0, 200, 16);
    pass.lanes[0].tokens.fill(0);
    assert_eq!(keyed_rows(&pass, 0), 200);
    pass.voxels.push(::engine::fire::StepVoxels {
        lane: 0,
        clips: vec![[1, 10, 20]],
        payload: Vec::new(),
        input: 0,
    });
    assert_eq!(keyed_rows(&pass, 0), 0);
}

/// An output pooled over each lane's every row (`tail` `u32::MAX`: a lane's
/// first row or mean) is not cut, at any share, checkpoint row or lane count.
fn a_pass_pooling_its_lanes_whole_is_not_cut() {
    let req = prefill_lane(5, 200, 16);
    assert_eq!(host_cuts(&req, true, 32, 16, &[123], u32::MAX), [(0, 200)]);
    let mut two = req.clone();
    two.lanes.push(req.lanes[0].clone());
    assert_eq!(
        pass_pieces(&two, true, true, 64, 16, &[], &[u32::MAX, u32::MAX]),
        [vec![Some((0, 200)), Some((0, 200))]]
    );
}

fn prefill_lane(held: u32, rows: u32, page: u32) -> crate::engine::FireRequest {
    let mut lane: crate::engine::FireLane = ::engine::Lane::decode(0, 0, 1, 0).into();
    lane.tokens = (0..rows).map(|t| t + 100).collect();
    lane.kv.held = held;
    lane.pages = (0..(held + rows).div_ceil(page)).collect();
    lane.readout = ::engine::Readout::Last;
    let mut req = crate::engine::FireRequest::one(lane);
    req.boundary_program = true;
    req
}

fn a_long_plain_pass_is_cut_on_page_boundaries() {
    let req = prefill_lane(5, 100, 16);
    assert_eq!(
        host_cuts(&req, true, 128, 16, &[], 0),
        [(0, 100)],
        "short enough"
    );
    assert_eq!(
        host_cuts(&req, false, 32, 16, &[], 0),
        [(0, 100)],
        "not cuttable"
    );
    // Held 5: the first cut ends where page 2 does (32 - 5).
    assert_eq!(
        host_cuts(&req, true, 32, 16, &[], 0),
        [(0, 27), (27, 59), (59, 91), (91, 100)]
    );
    let mut masked = req.clone();
    masked.lanes[0].readout = ::engine::Readout::Rows(vec![3]);
    assert_eq!(
        host_cuts(&masked, true, 32, 16, &[], 0),
        [(0, 100)],
        "reads a middle row"
    );
    // Checkpoint rows cut it too, short as it is.
    assert_eq!(
        host_cuts(&req, true, 128, 16, &[43, 100, 0], 0),
        [(0, 43), (43, 100)]
    );
    assert_eq!(
        host_cuts(&req, true, 32, 16, &[43], 0),
        [(0, 27), (27, 43), (43, 59), (59, 91), (91, 100)]
    );
}

fn synthetic_media_span(
    token_rows: u32,
    patch_rows: u32,
) -> std::sync::Arc<media::front::EncodedSpan> {
    let side = (token_rows as f64).sqrt().round().max(1.0) as u32;
    let gh = side;
    let gw = token_rows.div_ceil(gh).max(1);
    let ph = (patch_rows as f64).sqrt().round().max(1.0) as u32;
    let pw = patch_rows.div_ceil(ph).max(1);
    std::sync::Arc::new(media::front::EncodedSpan {
        token_count: token_rows,
        position_span: gh.max(gw),
        grid: media::front::Grid::still(gh, gw),
        patch_grid: media::front::Grid::still(ph, pw),
        uses_mrope: true,
        payload: vec![42u8; (patch_rows as usize) * 12],
        rows: patch_rows,
        positions: vec![0u32; (patch_rows as usize) * 2],
        ..Default::default()
    })
}

/// A legal multi-image request (e.g. 8 x 64px images across 549 or 1143 rows
/// on an engine with `max_forward_tokens = 512`) must cut at span boundaries so
/// every piece fits, no image span is split, and M-RoPE positions match the
/// uncut pass bit-for-bit across both media-bearing and trailing text pieces.
fn a_multi_image_pass_cuts_at_span_boundaries_and_preserves_mrope() {
    for (total_rows, text_gap) in [(549u32, 3u32), (1143u32, 70u32)] {
        let mut req = prefill_lane(0, total_rows, 16);
        let mut matched = Vec::new();
        let mut cursor = 10u32;
        for _ in 0..8 {
            let span = synthetic_media_span(64, 256);
            matched.push(crate::pipeline::media::BoundRun {
                lane: 0,
                anchor: cursor,
                rows: 64,
                run: crate::pipeline::media::Run::one(span),
            });
            cursor += 64 + text_gap;
        }
        assert!(cursor <= total_rows);
        req.media = crate::pipeline::media::lane_media(&matched, &[total_rows], &[0]);
        let full_mrope = req.media[0].token_positions.clone();
        assert_eq!(full_mrope.len(), 3 * total_rows as usize);

        let spans = media_spans_from_matched(&matched, 0, false);
        let caps = MediaCutCaps {
            max_images: 16,
            max_patch_rows: 4096,
            ..MediaCutCaps::default()
        };
        let cuts = host_cuts_from_with_media(&req, true, 512, 16, &[], 0, 0, &spans, caps);
        assert!(
            cuts.len() >= 2,
            "total_rows={total_rows} must cut into multiple fires"
        );
        let mut covered_images = 0usize;
        let mut reconstructed_mrope: Vec<i32> = Vec::with_capacity(full_mrope.len());
        for (idx, &(from, to)) in cuts.iter().enumerate() {
            assert!(
                to - from <= 512,
                "piece {idx} ({from}..{to}) exceeds 512 fire rows"
            );
            for span in &spans {
                assert!(
                    !(span.start < to && to < span.end),
                    "cut {to} split media span {}..{}",
                    span.start,
                    span.end
                );
            }
            let last = idx + 1 == cuts.len();
            let mut piece = rows_of_lanes(&req, &[Some((from, to))], last, 16);
            apply_piece_media(&mut piece, &matched, from, to);
            if let Some(m) = piece.media.first() {
                m.validate(to - from)
                    .expect("piece StepMedia must validate");
                covered_images += m.rows.len();
                assert_eq!(m.token_positions.len(), 3 * (to - from) as usize);
                reconstructed_mrope.extend_from_slice(&m.token_positions);
            } else if from > spans[0].start {
                assert_eq!(piece.lanes[0].positions.len(), (to - from) as usize);
                for &p in &piece.lanes[0].positions {
                    reconstructed_mrope.extend_from_slice(&[p as i32, p as i32, p as i32]);
                }
            } else {
                for r in from..to {
                    reconstructed_mrope.extend_from_slice(&[r as i32, r as i32, r as i32]);
                }
            }
        }
        assert_eq!(
            covered_images, 8,
            "every image must appear in exactly one piece"
        );
        assert_eq!(
            reconstructed_mrope, full_mrope,
            "per-piece M-RoPE positions must match the uncut pass bit-for-bit"
        );
    }

    // Per-fire `max_patch_rows` forces span-boundary cuts even when rows fit.
    let mut req = prefill_lane(0, 600, 16);
    let matched: Vec<_> = (0..6)
        .map(|i| crate::pipeline::media::BoundRun {
            lane: 0,
            anchor: 10 + i * 70,
            rows: 64,
            run: crate::pipeline::media::Run::one(synthetic_media_span(64, 256)),
        })
        .collect();
    req.media = crate::pipeline::media::lane_media(&matched, &[600], &[0]);
    let spans = media_spans_from_matched(&matched, 0, false);
    let cuts = host_cuts_from_with_media(
        &req,
        true,
        1024,
        16,
        &[],
        0,
        0,
        &spans,
        MediaCutCaps {
            max_images: 16,
            max_patch_rows: 512,
            ..MediaCutCaps::default()
        },
    );
    assert!(
        cuts.len() >= 3,
        "6 x 256 patches under cap 512 needs >=3 pieces: {cuts:?}"
    );
    for &(from, to) in &cuts {
        let piece_patches: u32 = spans
            .iter()
            .filter(|s| s.start >= from && s.end <= to)
            .map(|s| s.patch_rows)
            .sum();
        assert!(
            piece_patches <= 512,
            "piece {from}..{to} exceeded patch cap: {piece_patches}"
        );
    }

    // A span wider than the share stays whole unless the model allows cuts.
    let mut wide_req = prefill_lane(0, 260, 16);
    let wide_matched = vec![crate::pipeline::media::BoundRun {
        lane: 0,
        anchor: 20,
        rows: 125,
        run: crate::pipeline::media::Run::one(synthetic_media_span(125, 500)),
    }];
    wide_req.media = crate::pipeline::media::lane_media(&wide_matched, &[260], &[0]);
    let wide_spans = media_spans_from_matched(&wide_matched, 0, false);
    let wide_cuts = host_cuts_from_with_media(
        &wide_req,
        true,
        64,
        16,
        &[],
        0,
        0,
        &wide_spans,
        MediaCutCaps::default(),
    );
    assert!(
        wide_cuts.iter().any(|&(a, b)| a <= 20 && b >= 145),
        "indivisible span must stay whole: {wide_cuts:?}"
    );
    assert_eq!(wide_cuts.last().unwrap().1, 260);
    let caps = MediaCutCaps {
        split_rows: true,
        ..MediaCutCaps::default()
    };
    let cuts = host_cuts_from_with_media(&wide_req, true, 64, 16, &[], 0, 0, &wide_spans, caps);
    assert!(cuts.iter().all(|&(from, to)| to - from <= 64));
    let (from, to) = cuts
        .into_iter()
        .find(|&(from, to)| from <= 144 && 144 < to)
        .unwrap();
    assert_eq!(from, 144);
    let mut piece = rows_of_lanes(&wide_req, &[Some((from, to))], false, 16);
    apply_piece_media(&mut piece, &wide_matched, from, to);
    let media = &piece.media[0];
    assert_eq!(media.rows, [500]);
    assert_eq!(media.routes[124], 0);
    assert_eq!(media.routes.iter().filter(|&&r| r >= 0).count(), 1);
    assert_eq!(
        media.token_positions,
        wide_req.media[0].token_positions[432..3 * to as usize]
    );
}

/// A piece holding a picture states each of its rows' last as its own row.
fn a_piece_holds_its_pictures_ends() {
    let mut req = prefill_lane(0, 200, 16);
    let matched = [37u32, 120].map(|anchor| crate::pipeline::media::BoundRun {
        lane: 0,
        anchor,
        rows: 16,
        run: crate::pipeline::media::Run::one(synthetic_media_span(16, 64)),
    });
    req.media = crate::pipeline::media::lane_media(&matched, &[200], &[0]);
    let mut piece = rows_of_lanes(&req, &[Some((100, 200))], true, 16);
    apply_piece_media(&mut piece, &matched, 100, 200);
    let m = &piece.media[0];
    m.validate(100).expect("the piece's media validates");
    assert!(!m.ends.is_empty());
    for &[row, end] in &m.ends {
        assert_eq!(end, 35, "row {row} of the piece's picture ends at its last");
    }
}

/// A state is kept at the row a picture ends at, elsewhere at whole pages
/// outside any, and the pass is cut there past its first picture too.
#[test]
fn a_state_is_kept_where_a_picture_ends() {
    let whole = |row: u64| if (10..=90).contains(&row) { 0 } else { row };
    let kept = checkpoint_rows(&[70, 90, 120], 0..130, 16, 8, whole, |row| row == 90);
    assert_eq!(kept, [90, 112]);
    let mut req = prefill_lane(0, 130, 16);
    let matched = [crate::pipeline::media::BoundRun {
        lane: 0,
        anchor: 10,
        rows: 80,
        run: crate::pipeline::media::Run::one(synthetic_media_span(80, 320)),
    }];
    req.media = crate::pipeline::media::lane_media(&matched, &[130], &[0]);
    let spans = media_spans_from_matched(&matched, 0, false);
    let caps = MediaCutCaps::default();
    let cuts = host_cuts_from_with_media(&req, true, 0, 16, &[50, 90, 112], 0, 0, &spans, caps);
    assert_eq!(cuts, [(0, 90), (90, 112), (112, 130)]);
}
