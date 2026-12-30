use crate::pipeline::instance::LaneFacts;

/// A lane embedding `tokens` tokens whose voxel inputs carry `clips`, its
/// reading reading a token grid of `patch` where it reads one: fired as a
/// pass that reads kv fires it (`kv`), or as a cacheless pass does.
fn lane(
    kv: bool,
    tokens: u32,
    clips: &[[u32; 3]],
    patch: Option<[u32; 3]>,
) -> (crate::engine::FireRequest, LaneFacts) {
    let mut fired = if kv {
        ::engine::Lane::decode(0, 0, 1, 0)
    } else {
        ::engine::Lane {
            kv_less: true,
            ..::engine::Lane::default()
        }
    };
    fired.tokens = (0..tokens).collect();
    let facts = LaneFacts {
        recordless: false,
        pageless: false,
        clips: clips.to_vec(),
        patch,
        ..LaneFacts::default()
    };
    (crate::engine::FireRequest::one(fired), facts)
}

#[test]
fn a_lane_embeds_tokens_beside_its_clips() {
    for kv in [false, true] {
        let pass = if kv {
            "a kv-reading pass"
        } else {
            "a cacheless pass"
        };

        // its token grid lays a patch a row: a clip of 6 frames over 6 tokens
        let (mut req, facts) = lane(kv, 6, &[[6, 1, 1]], Some([1, 1, 1]));
        LaneFacts::stamp(std::slice::from_ref(&facts), &mut req)
            .unwrap_or_else(|why| panic!("{pass}: the lane stamps: {why}"));
        assert_eq!(req.voxels.len(), 1, "{pass}: the lane keeps its clips");
        assert_eq!(
            (req.voxels[0].lane, req.voxels[0].clips.as_slice()),
            (0, &[[6, 1, 1]][..]),
            "{pass}"
        );

        // ... and refuses by name a lane of fewer rows than its clips' patches
        let (mut req, facts) = lane(kv, 4, &[[6, 1, 1]], Some([1, 1, 1]));
        let refusal = LaneFacts::stamp(std::slice::from_ref(&facts), &mut req)
            .expect_err("6 patches lie on no 4 rows");
        assert!(
            refusal.contains("lane 0") && refusal.contains("6 patches"),
            "{pass}: {refusal}"
        );

        // a text beside a picture its reading links by no token grid: no rule between them
        let (mut req, facts) = lane(kv, 3, &[[1, 32, 32]], None);
        LaneFacts::stamp(std::slice::from_ref(&facts), &mut req)
            .unwrap_or_else(|why| panic!("{pass}: the lane stamps: {why}"));
        assert_eq!(req.voxels[0].clips, [[1, 32, 32]], "{pass}");
    }
}
