//! A deep hybrid's lane leaves rows unfolded and replays them, a few and more
//! than one table of runs holds: each fire's recurrent copies lie in what a
//! frame writes, the load has built and bound all they take, and the rows
//! answer as folded ones do.

use engine::fire::{FoldLen, Lineage, RsVerb};
use poem::Request;

use crate::backend::{Lane, Seated, Shell};
use crate::model_logits::{Fixture, fixture, load_lanes, near};

/// As many layers as the release, each narrow: their copies at a table of the
/// rung's most runs each are past the 1 MiB a WebGPU frame writes.
const MODEL: &str = "qwen35(size=d0p8b,vision=false,hidden=256,q_heads=4,head_dim=64,\
                     rotary_dim=32,k_heads=4,v_heads=8,inter=512)";

/// The lanes a fire may seat: the narrowest rung's rows, whose most runs
/// then take the largest table.
const LANES: u32 = 32;
const TOKENS: u32 = 256;
/// A seat's run holds as many unfolded rows, a page each, as these pages.
const PAGE: u32 = 4;
const CONTEXT: u32 = 1024;

/// The rows folded ahead of those left unfolded.
const FOLDED: u32 = 8;

/// The logits of `tokens`, every row's, on `slot` past the rows it holds.
fn rows(
    shell: &mut Shell,
    fixture: &Fixture,
    (slot, held): (u32, u32),
    tokens: &[u32],
    rs: &RsVerb,
) -> Vec<Vec<f32>> {
    let every: Vec<u32> = (0..tokens.len() as u32).collect();
    let seated = [Seated {
        held: Some(held),
        readout: Some(&every),
        rs,
        ..Seated::of(Lane {
            slot,
            word: (fixture.trace.facts).word(&Request::new(tokens.len() as u32, false)),
            tokens,
        })
    }];
    let read = (shell.fire_seated(&seated))
        .unwrap_or_else(|why| panic!("{} rows past {held}: {why}", tokens.len()));
    (read[0].chunks(read[0].len() / tokens.len()))
        .map(<[f32]>::to_vec)
        .collect()
}

#[test]
fn a_deep_hybrid_s_unfolded_rows_are_copied_within_a_frame() {
    let fixture = fixture(MODEL, None);
    let Some(mut shell) = load_lanes(&fixture, PAGE, CONTEXT, LANES, TOKENS) else {
        return;
    };
    shell.walk_binds().expect("the bind walk");
    let built = shell.compiled();
    shell.bound_serving();
    let page = shell.pools().rs_rows().expect("a hybrid's rs list").tokens;
    let tokens: Vec<u32> = (0..TOKENS).map(|at| (at * 37 + 11) % 256).collect();
    // Two rows, as a drafting chat's; then more than 16 runs, and more than
    // 128, a run a page. (Spans of one length: folded rows alone answer a
    // little otherwise in a fire of another.)
    for (slot, spans) in [(0, [2u32, 2]), (2, [100, 100])] {
        for lane in [slot, slot + 1] {
            let ahead = &tokens[..FOLDED as usize];
            rows(&mut shell, &fixture, (lane, 0), ahead, &RsVerb::Fold);
        }
        let mut held = FOLDED;
        for span in spans {
            let brought = &tokens[held as usize..][..span as usize];
            let unfolded = RsVerb::Buffer {
                pages: vec![0; (held + span).div_ceil(page.max(1)) as usize],
                base: 0,
                folded: FOLDED,
                fold: FoldLen::Host(0),
                lineage: Lineage::Set,
            };
            let kept = rows(&mut shell, &fixture, (slot, held), brought, &unfolded);
            let folded = rows(
                &mut shell,
                &fixture,
                (slot + 1, held),
                brought,
                &RsVerb::Fold,
            );
            near(&format!("{span} rows past {held}"), &kept, &folded);
            held += span;
        }
    }
    assert_eq!(
        shell.compiled(),
        built,
        "a fire built a pipeline of its own"
    );
    assert_eq!(shell.bound_serving(), 0, "a fire bound a group of its own");
}
