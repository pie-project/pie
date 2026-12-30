#![cfg(feature = "device")]

use crate::common::Weights;
use crate::common::micro::{self, CONTEXT, VOCAB};
use backend_cuda::{Graphs, Lane, Recording, Seated, Shell};
use engine::fire::Readout;
use poem::Request;
use poem_compiler::testing;

const LANES: u32 = 4;
const PROMPT: u32 = 31;

fn fire(
    shell: &mut Shell,
    trace: &poem::Trace,
    lanes: &[(u32, &[u32], &[u32], u32)],
) -> Vec<Vec<f32>> {
    let seated: Vec<Seated<'_>> = lanes
        .iter()
        .map(|&(slot, pages, tokens, held)| Seated {
            pages,
            held: Some(held),
            // (the lanes past the first share a page, as one set's)
            set: u64::from(slot.min(1)),
            ..Seated::of(Lane {
                slot,
                word: trace.facts.word(&Request::new(tokens.len() as u32, false)),
                tokens,
            })
        })
        .collect();
    let want: Vec<Readout> = lanes.iter().map(|_| Readout::Last).collect();
    shell.fire_rows(&seated, &want).expect("the fire runs")
}

/// A prompt prefilled into pages 1 and 0 stages write descriptors for its
/// rows; a three-lane decode on page 2 then launches at its bucket of four.
/// Its fourth, padded row writes nothing: a decode over the prompt answers
/// what it answers in a load that never ran the three lanes.
#[test]
fn a_padded_row_writes_nothing() {
    if !crate::common::require_device() {
        return;
    }
    let trace = micro::trace("padded-micro");
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4409).write(dir.path());
    let prompt: Vec<u32> = (0..PROMPT).map(|t| (t * 7 + 11) % VOCAB).collect();
    let prompt_pages = [1u32, 0, 3];
    let other = [2u32];
    let step = [5u32];

    // (its launches run at their bucket, and no fire is bodied)
    let load = || {
        let knobs = backend_cuda::Knobs {
            pin: Some((Graphs::Off, Some(Recording::Shaped))),
            ..backend_cuda::Knobs::default()
        };
        micro::load(&trace, &path, (LANES, 64), CONTEXT, LANES, knobs)
    };
    let mut fresh = load();
    fire(&mut fresh, &trace, &[(0, &prompt_pages, &prompt, 0)]);
    let want = fire(&mut fresh, &trace, &[(0, &prompt_pages, &step, PROMPT)]);
    drop(fresh);

    let mut shell = load();
    fire(&mut shell, &trace, &[(0, &prompt_pages, &prompt, 0)]);
    let (a, b, c) = ([17u32], [23u32], [29u32]);
    fire(
        &mut shell,
        &trace,
        &[(1, &other, &a, 0), (2, &other, &b, 1), (3, &other, &c, 2)],
    );
    let got = fire(&mut shell, &trace, &[(0, &prompt_pages, &step, PROMPT)]);
    let off = testing::worst(&got[0], &want[0]);
    assert!(
        off <= 1e-5,
        "a padded row of the three-lane fire wrote into the prompt's pages ({off} away)"
    );
}
