use crate::pipeline::instance::LaneFacts;

/// A lane of `tokens` tokens whose voxel inputs carry `clips`, its reading
/// reading a token grid of `patch` where it reads one.
fn lane(
    tokens: u32,
    clips: &[[u32; 3]],
    patch: Option<[u32; 3]>,
) -> (crate::engine::FireRequest, LaneFacts) {
    let mut fired: crate::engine::FireLane = ::engine::Lane::decode(0, 0, 1, 0).into();
    fired.tokens = (0..tokens).collect();
    let facts = LaneFacts {
        clips: clips.to_vec(),
        patch,
        ..LaneFacts::default()
    };
    (crate::engine::FireRequest::one(fired), facts)
}

#[test]
fn a_lane_embeds_tokens_beside_its_clips() {
    // its token grid lays a patch a row: a clip of 6 frames over 6 tokens
    let (mut req, facts) = lane(6, &[[6, 1, 1]], Some([1, 1, 1]));
    LaneFacts::stamp(std::slice::from_ref(&facts), &mut req).expect("the lane stamps");
    assert_eq!(req.voxels.len(), 1);
    assert_eq!(
        (req.voxels[0].lane, req.voxels[0].clips.as_slice()),
        (0, &[[6, 1, 1]][..])
    );

    // ... and refuses by name a lane of fewer rows than its clips' patches
    let (mut req, facts) = lane(4, &[[6, 1, 1]], Some([1, 1, 1]));
    let refusal = LaneFacts::stamp(std::slice::from_ref(&facts), &mut req)
        .expect_err("6 patches lie on no 4 rows");
    assert!(
        refusal.contains("lane 0") && refusal.contains("6 patches"),
        "{refusal}"
    );

    // a text beside a picture its reading links by no token grid: no rule between them
    let (mut req, facts) = lane(3, &[[1, 32, 32]], None);
    LaneFacts::stamp(std::slice::from_ref(&facts), &mut req).expect("the lane stamps");
    assert_eq!(req.voxels[0].clips, [[1, 32, 32]]);
}
