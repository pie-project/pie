use super::*;

#[test]
fn cut_every_case() {
    a_long_plain_pass_is_cut_on_page_boundaries();
    only_the_last_cut_runs_the_program();
    a_masked_pass_is_cut_with_its_rows_masks();
    the_last_piece_holds_what_the_program_reads();
    several_lanes_are_cut_and_end_together();
    every_lane_of_a_pass_rides_its_last_fire();
    a_lane_only_in_the_last_piece_is_not_written_before_it();
    a_pass_with_media_is_cut_before_its_first_span();
    a_multi_image_pass_cuts_at_span_boundaries_and_preserves_mrope();
    admission_refuses_indivisible_spans_and_media_limits_by_name();
    the_rest_of_a_pass_is_cut_again_wider();
}

#[test]
fn large_picture_lands_its_last_row_without_renumbering() {
    let mut req = prefill_lane(0, 156, 16);
    let matched = [crate::pipeline::media::MatchedRun {
        lane: 0,
        anchor: 16,
        rows: 129,
        span: synthetic_media_span(129, 516),
    }];
    req.media = crate::pipeline::media::lane_media(&matched, &[156], &[0]);
    let cuts = host_cuts_from_with_media(
        &req,
        true,
        64,
        16,
        &[],
        0,
        0,
        &media_spans_from_matched(&matched, 0),
        MediaCutCaps {
            max_images: 1,
            max_patch_rows: 516,
            split_rows: true,
        },
    );
    assert_eq!(cuts, [(0, 16), (16, 80), (80, 144), (144, 156)]);
    let mut piece = rows_of_lanes(&req, &[Some((144, 156))], true, 16);
    apply_piece_media(&mut piece, &req, &matched, 144, 156);
    assert_eq!(piece.media[0].rows, [516]);
    assert_eq!(piece.media[0].routes[128], 0);
    assert_eq!(
        piece.media[0].routes.iter().filter(|&&r| r != -1).count(),
        1
    );
    assert_eq!(
        piece.media[0].token_positions,
        req.media[0].token_positions[432..468]
    );
}

/// A raise landing mid-pass: what is left from the last cut is cut at
/// the wider share, on the same page boundaries and checkpoint rows.
fn the_rest_of_a_pass_is_cut_again_wider() {
    let req = prefill_lane(5, 200, 16);
    let narrow = host_cuts(&req, true, 32, 16, &[123], 0);
    assert_eq!(narrow[..2], [(0, 27), (27, 59)]);
    assert_eq!(
        host_cuts_from(&req, true, 160, 16, &[123], 0, 59),
        [(59, 123), (123, 200)],
        "the checkpoint row still cuts"
    );
    assert_eq!(
        host_cuts_from(&req, true, 64, 16, &[], 0, 59),
        [(59, 123), (123, 187), (187, 200)]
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

fn only_the_last_cut_runs_the_program() {
    let req = prefill_lane(5, 100, 16);
    let first = rows_of_lanes(&req, &[Some((0, 27))], false, 16);
    let lane = &first.lanes[0];
    assert_eq!(
        (lane.kv.held, lane.tokens.len(), lane.pages.len()),
        (5, 27, 2)
    );
    assert_eq!(lane.tokens[0], 100);
    assert!(matches!(lane.readout, ::engine::Readout::None));
    assert!(
        !first.boundary_program,
        "no program stages before the last fire"
    );
    let tail = rows_of_lanes(&req, &[Some((91, 100))], true, 16);
    let lane = &tail.lanes[0];
    assert_eq!(
        (lane.kv.held, lane.tokens.len(), lane.pages.len()),
        (96, 9, 7)
    );
    assert_eq!(lane.tokens[0], 191);
    assert!(matches!(lane.readout, ::engine::Readout::Last));
    assert!(tail.boundary_program);
}

fn a_pass_with_media_is_cut_before_its_first_span() {
    let mut req = prefill_lane(5, 100, 16);
    assert_eq!(keyed_rows(&req), 100);
    req.media.push(::engine::fire::StepMedia {
        lane: 0,
        rows: vec![10],
        routes: (60..70).chain([-1, -1]).collect(),
        token_positions: (0..300).collect(),
        ..Default::default()
    });
    assert_eq!(keyed_rows(&req), 60, "up to its first media row");
    let wide_cuts = host_cuts(&req, true, 128, 16, &[], 0);
    assert_eq!(wide_cuts, [(0, 59), (59, 100)]);
    let wide_tail = rows_of_lanes(&req, &[Some(wide_cuts[1])], true, 16);
    assert!(
        !wide_tail.media.is_empty(),
        "the last piece carries the image"
    );
    let cuts = host_cuts(&req, true, 32, 16, &[], 0);
    assert_eq!(
        cuts,
        [(0, 27), (27, 59), (59, 91), (91, 100)],
        "cuts before the first span on a page boundary, keeps the span whole, and cuts trailing text"
    );
    let first = rows_of_lanes(&req, &[Some(wide_cuts[0])], false, 16);
    assert!(first.media.is_empty(), "the text before it carries none");
    assert_eq!(keyed_rows(&first), 59);
    let media_piece = rows_of_lanes(&req, &[Some((59, 91))], false, 16);
    assert_eq!(media_piece.media.len(), 1);
    assert_eq!(media_piece.media[0].routes[..2], [1, 2]);
    assert_eq!(
        media_piece.media[0].routes[10], -1,
        "a dropped row stays dropped"
    );
    assert_eq!(media_piece.media[0].token_positions.len(), 3 * 32);
    assert_eq!(media_piece.media[0].token_positions[0], 3 * 59);
    let tail = rows_of_lanes(&req, &[Some((91, 100))], true, 16);
    assert!(
        tail.media.is_empty(),
        "trailing text after the span carries no media"
    );
    assert_eq!(
        tail.lanes[0].positions.len(),
        9,
        "trailing text carries lagged scalar M-RoPE positions"
    );
    assert_eq!(tail.lanes[0].positions[0], 3 * 91);

    req.lanes[0].positions = (0..100).collect();
    assert_eq!(keyed_rows(&req), 0, "rows rotated off their slots");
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
        prefix: vec![1],
        placeholder: 151_655,
        suffix: vec![2],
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
            matched.push(crate::pipeline::media::MatchedRun {
                lane: 0,
                anchor: cursor,
                rows: 64,
                span,
            });
            cursor += 64 + text_gap;
        }
        assert!(cursor <= total_rows);
        req.media = crate::pipeline::media::lane_media(&matched, &[total_rows], &[0]);
        let full_mrope = req.media[0].token_positions.clone();
        assert_eq!(full_mrope.len(), 3 * total_rows as usize);

        let spans = media_spans_from_matched(&matched, 0);
        let caps = MediaCutCaps {
            max_images: 16,
            max_patch_rows: 4096,
            split_rows: false,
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
            apply_piece_media(&mut piece, &req, &matched, from, to);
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
        .map(|i| crate::pipeline::media::MatchedRun {
            lane: 0,
            anchor: 10 + i * 70,
            rows: 64,
            span: synthetic_media_span(64, 256),
        })
        .collect();
    req.media = crate::pipeline::media::lane_media(&matched, &[600], &[0]);
    let spans = media_spans_from_matched(&matched, 0);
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
            split_rows: false,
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

    // Single indivisible span wider than `share` (e.g. concurrent-lane share=64
    // vs 128-row span <= 512 capacity) makes forward progress cleanly.
    let mut wide_req = prefill_lane(0, 260, 16);
    let wide_matched = vec![crate::pipeline::media::MatchedRun {
        lane: 0,
        anchor: 20,
        rows: 128,
        span: synthetic_media_span(128, 512),
    }];
    wide_req.media = crate::pipeline::media::lane_media(&wide_matched, &[260], &[0]);
    let wide_spans = media_spans_from_matched(&wide_matched, 0);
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
        wide_cuts.iter().any(|&(a, b)| a <= 20 && b >= 148),
        "indivisible 128-row span must stay whole: {wide_cuts:?}"
    );
    assert_eq!(wide_cuts.last().unwrap().1, 260);
}

const MEDIA_LIMITS: crate::engine::SchedulerLimits = crate::engine::SchedulerLimits {
    max_forward_requests: 8,
    max_forward_tokens: 512,
    max_page_refs: 64,
    max_context: 4096,
    prefill_rows: 512,
    prefill_lanes: 4,
    max_readouts: 8,
    readout_store: 8,
    max_replayed_rows: 0,
    max_images: 16,
    max_patch_rows: 4096,
    max_clips: 4,
    max_voxel_rows: 1024,
    shapes: None,
};

#[test]
fn a_refused_picture_does_not_charge_the_pipelines_retry() {
    let mut req = prefill_lane(0, 1100, 16);
    req.lanes[0].readout = ::engine::Readout::Rows(vec![10]);
    let matched = [crate::pipeline::media::MatchedRun {
        lane: 0,
        anchor: 10,
        rows: 1024,
        span: synthetic_media_span(1024, 4096),
    }];
    req.media = crate::pipeline::media::lane_media(&matched, &[1100], &[0]);
    let pipeline = Pipeline::new();
    let submit = |req: &crate::engine::FireRequest| -> Result<Option<u64>, String> {
        admit_pass_media(req, &matched, &MEDIA_LIMITS, true)?;
        let cuts = pass_pieces_with_media(
            req,
            true,
            true,
            512,
            16,
            &[],
            &[],
            &media_spans_from_matched(&matched, 0),
            MediaCutCaps {
                max_images: 1,
                max_patch_rows: 4096,
                split_rows: true,
            },
        );
        let fits = admit_cut_width(
            &matched,
            MEDIA_LIMITS.max_forward_tokens,
            widest_piece_rows(&cuts),
        )?;
        Ok(fits.then(|| charge_cut_output(&pipeline, req.readouts() as u64)))
    };
    let refusal = submit(&req).expect_err("the program pins the whole picture to its final fire");
    assert!(
        refusal.contains("1024 token rows") && refusal.contains("can never fit"),
        "{refusal}"
    );

    req.lanes[0].readout = ::engine::Readout::Last;
    assert_eq!(
        submit(&req),
        Ok(Some(1)),
        "only the accepted retry charges output"
    );
}

/// Impossible requests (a single indivisible image span > `max_forward_tokens`
/// or `max_patch_rows`, > `max_images`, or oversized voxel clips) are refused
/// at admission by name with `"can never fit"` (HTTP 400), ahead of cutting
/// and firing, while legal multi-image requests are admitted.
fn admission_refuses_indivisible_spans_and_media_limits_by_name() {
    let limits = MEDIA_LIMITS;

    // 1. Legal 8 x 64px request (total 1143 rows > 512, but each span is 64 <= 512).
    let req_legal = prefill_lane(0, 1143, 16);
    let matched_8: Vec<_> = (0..8)
        .map(|i| crate::pipeline::media::MatchedRun {
            lane: 0,
            anchor: 10 + i * 70,
            rows: 64,
            span: synthetic_media_span(64, 256),
        })
        .collect();
    assert_eq!(
        admit_pass_media(&req_legal, &matched_8, &limits, false),
        Ok(())
    );

    // 2. Single indivisible image span of 1024 token rows > 512 fire rows.
    let req_huge = prefill_lane(0, 1100, 16);
    let matched_huge = vec![crate::pipeline::media::MatchedRun {
        lane: 0,
        anchor: 10,
        rows: 1024,
        span: synthetic_media_span(1024, 4096),
    }];
    let err = admit_pass_media(&req_huge, &matched_huge, &limits, false).unwrap_err();
    assert!(
        err.contains("1024") && err.contains("512") && err.contains("can never fit"),
        "{err}"
    );

    // 3. 17 images > max_images (16), refused at admission BEFORE 512-row fire limit.
    let req_17 = prefill_lane(0, 1300, 16);
    let matched_17: Vec<_> = (0..17)
        .map(|i| crate::pipeline::media::MatchedRun {
            lane: 0,
            anchor: 10 + i * 70,
            rows: 64,
            span: synthetic_media_span(64, 256),
        })
        .collect();
    let err = admit_pass_media(&req_17, &matched_17, &limits, true).unwrap_err();
    assert!(
        err.contains("17 images") && err.contains("16") && err.contains("can never fit"),
        "{err}"
    );

    // 4. Single image exceeding max_patch_rows (5000 > 4096).
    let matched_patch = vec![crate::pipeline::media::MatchedRun {
        lane: 0,
        anchor: 10,
        rows: 256,
        span: synthetic_media_span(256, 5000),
    }];
    let err = admit_pass_media(&req_legal, &matched_patch, &limits, false).unwrap_err();
    assert!(
        err.contains("5000") && err.contains("4096") && err.contains("can never fit"),
        "{err}"
    );

    // 5. Voxel clip limits: > max_clips and single clip > max_voxel_rows.
    let mut req_vox_clips = prefill_lane(0, 32, 16);
    req_vox_clips.voxels.push(::engine::fire::StepVoxels {
        lane: 0,
        clips: vec![[1, 4, 4]; 5],
        payload: Vec::new(),
    });
    let err = admit_pass_media(&req_vox_clips, &[], &limits, false).unwrap_err();
    assert!(
        err.contains("5 voxel clips") && err.contains("4") && err.contains("can never fit"),
        "{err}"
    );

    let mut req_vox_huge = prefill_lane(0, 32, 16);
    req_vox_huge.voxels.push(::engine::fire::StepVoxels {
        lane: 0,
        clips: vec![[8, 16, 16]],
        payload: Vec::new(),
    });
    let err = admit_pass_media(&req_vox_huge, &[], &limits, false).unwrap_err();
    assert!(
        err.contains("2048") && err.contains("1024") && err.contains("can never fit"),
        "{err}"
    );
}

/// The pieces a pass is cut into end together: its last fire holds
/// every lane, and a last piece that left one out is refused by name.
fn every_lane_of_a_pass_rides_its_last_fire() {
    let mut req = prefill_lane(5, 100, 16);
    let other = prefill_lane(0, 40, 16).lanes.remove(0);
    req.lanes.push(other);
    let pieces = pass_pieces(&req, true, true, 32, 16, &[], &[]);
    assert!(pieces.len() > 1);
    assert_eq!(every_lane_in_last_piece(&pieces, 2), Ok(()));
    let short = vec![
        vec![Some((0, 50)), Some((0, 40))],
        vec![Some((50, 100)), None],
    ];
    let refusal = every_lane_in_last_piece(&short, 2).unwrap_err();
    assert!(refusal.contains("a pass of 2 lanes carries 1"), "{refusal}");
}

fn several_lanes_are_cut_and_end_together() {
    let mut req = prefill_lane(5, 100, 16);
    let other = prefill_lane(0, 40, 16).lanes.remove(0);
    req.lanes.push(other);
    let pieces = pass_pieces(&req, true, true, 32, 16, &[], &[]);
    let last = pieces.last().unwrap();
    assert_eq!(
        last,
        &[Some((91, 100)), Some((32, 40))],
        "both lanes' tails"
    );
    assert_eq!(
        pieces[0],
        [Some((0, 11)), None],
        "the short lane starts later"
    );
    for lane in 0..2 {
        let rows: u32 = pieces
            .iter()
            .filter_map(|p| p[lane])
            .map(|(a, b)| b - a)
            .sum();
        assert_eq!(rows, [100, 40][lane], "every row once");
    }
    let first = rows_of_lanes(&req, &pieces[0], false, 16);
    assert_eq!(first.lanes.len(), 1);
    assert!(!first.boundary_program);
    let tail = rows_of_lanes(&req, last, true, 16);
    assert_eq!(tail.lanes.len(), 2);
    assert!(tail.boundary_program);
    assert_eq!(
        pass_pieces(&req, true, false, 32, 16, &[], &[]).len(),
        1,
        "not where the lanes carry recurrent state"
    );
}

fn a_lane_only_in_the_last_piece_is_not_written_before_it() {
    // A prompt cut into pieces beside a decode lane whose one row rides only in the last.
    let mut req = prefill_lane(0, 100, 16);
    let decode = prefill_lane(17, 1, 16).lanes.remove(0);
    req.lanes.push(decode);
    let pieces = pass_pieces(&req, true, true, 32, 16, &[], &[]);
    assert!(pieces.len() > 1, "the prompt is cut");
    let groups = [(0u32, vec![0]), (1u32, vec![1])];
    for (at, piece) in pieces.iter().enumerate() {
        let kept: Vec<usize> = (0..req.lanes.len())
            .filter(|&lane| piece[lane].is_some())
            .collect();
        let piece_groups: Vec<(u32, Vec<usize>)> = groups
            .iter()
            .map(|(ws, lanes)| {
                (
                    *ws,
                    lanes
                        .iter()
                        .filter_map(|lane| kept.iter().position(|k| k == lane))
                        .collect(),
                )
            })
            .collect();
        let last = at + 1 == pieces.len();
        let written = written_groups(&piece_groups);
        assert_eq!(
            written,
            if last { vec![0, 1] } else { vec![0] },
            "piece {at}"
        );
        if !last {
            // what the decode lane's set would have logged here: a write at slot 0, inside
            // the 17 slots it already froze
            let rows = rows_of_lanes(&req, piece, false, 16);
            assert_eq!(written_span_of(&rows, &piece_groups[1].1, 16), (0..0, 0..0));
        }
    }
}

fn the_last_piece_holds_what_the_program_reads() {
    let mut req = prefill_lane(5, 100, 16);
    req.lanes[0].readout = ::engine::Readout::Rows(vec![96, 95]);
    let tail = rows_of_lanes(&req, &[Some((91, 100))], true, 16);
    assert_eq!(tail.lanes[0].readout, ::engine::Readout::Rows(vec![5, 4]));
    req.lanes[0].readout = ::engine::Readout::Rows(vec![60, 99]);
    assert_eq!(
        host_cuts(&req, true, 32, 16, &[], 0),
        [(0, 27), (27, 59), (59, 100)],
        "no cut past the first row read"
    );
    // An output over the lane's last rows: the last piece holds them all.
    let req = prefill_lane(5, 100, 16);
    assert_eq!(
        host_cuts(&req, true, 32, 16, &[], 32),
        [(0, 27), (27, 59), (59, 100)]
    );
}

fn a_masked_pass_is_cut_with_its_rows_masks() {
    let mut req = prefill_lane(5, 100, 16);
    let masks = (0..100)
        .map(|row| ::engine::Mask::new(vec![row, 1], 105))
        .collect();
    req.lanes[0].mask = Some(::engine::Masking::Rows(masks));
    let piece = rows_of_lanes(&req, &[Some((27, 59))], false, 16);
    let Some(::engine::Masking::Rows(masks)) = &piece.lanes[0].mask else {
        panic!("the piece keeps its rows' masks");
    };
    assert_eq!(masks.len(), 32);
    assert_eq!(masks[0].runs, [27, 1], "row 27's own mask");
}
