#![cfg(feature = "device")]
//! A composition arming gives back for the bodies' allowance is stated eager
//! by its key alone: the key is whole once its fire is prepared, so arming
//! fires it no further. An arming that holds no body fires as many steps as
//! a load that arms nothing, and its serving fires walk eagerly by
//! statement.

use crate::common::Weights;
use crate::common::micro::{self, CONTEXT, PAGE, VOCAB};
use backend_cuda::{Graphs, Knobs, Lane, Seated, Shell};
use engine::fire::Readout;
use engine::live::Tally;
use poem::Request;

const PROMPT: u32 = 24;

#[test]
fn a_composition_given_back_is_stated_without_a_fire() {
    if !crate::common::require_device() {
        return;
    }
    let trace = micro::trace("given-back-micro");
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4111).write(dir.path());

    // A load that arms nothing, and one whose arming holds no body: every
    // composition it reaches is stated, none of them fired.
    let walked = micro::load(
        &trace,
        &path,
        (2, 64),
        CONTEXT,
        4,
        Knobs {
            walked: true,
            ..Knobs::default()
        },
    );
    let walked_fired = walked.steps_fired();
    drop(walked);
    let mut tight = micro::load(
        &trace,
        &path,
        (2, 64),
        CONTEXT,
        4,
        Knobs {
            pin: Some((Graphs::On, None)),
            bodies_belt: Some(0),
            ..Knobs::default()
        },
    );
    let (tight_fired, stated) = (tight.steps_fired(), tight.stated_eager());
    assert!(
        !stated.is_empty(),
        "an arming that holds no body states every composition it reaches"
    );
    assert_eq!(
        tight_fired, walked_fired,
        "the arming that holds no body fired {tight_fired} steps, a load that arms nothing \
         {walked_fired}: a stated composition was fired to learn its key"
    );

    // Its serving fires, a prompt and a decode, walk eagerly by statement:
    // the key learned unfired is the one they compose.
    let pages: Vec<u32> = (0..256 / PAGE).collect();
    let word = |rows: u32| trace.facts.word(&Request::new(rows, false));
    let prompt: Vec<u32> = (0..PROMPT).map(|t| (t * 7 + 11) % VOCAB).collect();
    let fire = |shell: &mut Shell, tokens: &[u32], held: u32| -> Vec<f32> {
        let seated = [Seated {
            pages: &pages,
            held: Some(held),
            ..Seated::of(Lane {
                slot: 0,
                word: word(tokens.len() as u32),
                tokens,
            })
        }];
        shell
            .fire_rows(&seated, &[Readout::Last])
            .expect("the fire serves")
            .swap_remove(0)
    };
    let first = fire(&mut tight, &prompt, 0);
    let next = first
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(at, _)| at as u32);
    fire(&mut tight, &[next], PROMPT);
    let tally = tight.body_stats().tally;
    assert_eq!(
        tally.sealed_declines, 0,
        "no serving fire composes a key arming did not state"
    );
    assert_eq!(
        tight.tallied(Tally::Unrecorded),
        0,
        "no fire walked unstated"
    );
    assert_eq!(
        tight.tallied(Tally::Compiled),
        0,
        "no serving fire captured a body"
    );
}
