#![cfg(feature = "device")]
//! An output written over every row of a fire (not gathered at the readout
//! rows) is read back at each lane's own token rows: in a fire mixing a
//! prompt between two decodes, each lane's last row is the row it answers
//! alone, not the row at its index among the fire's readouts.

use crate::common::Weights;
use crate::common::micro::{self, PAGE, VOCAB};
use backend_cuda::{Graphs, Lane, Seated, Shell};
use engine::fire::Readout;
use poem::Request;
use poem_compiler::testing;

const PROMPT: u32 = 40;

fn serve(graphs: Graphs) {
    let trace = micro::trace("row-readout-micro");
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 2209).write(dir.path());
    let mut shell = micro::load(
        &trace,
        &path,
        (4, 64),
        micro::CONTEXT,
        6,
        micro::pinned(graphs),
    );
    let pages: Vec<Vec<u32>> = (0..6u32)
        .map(|slot| {
            let per = 256 / PAGE;
            (slot * per..(slot + 1) * per).collect()
        })
        .collect();
    let word = |rows: u32| trace.facts.word(&Request::new(rows, false));
    let prompt = |salt: u32| -> Vec<u32> {
        (0..PROMPT)
            .map(|t| (t * 7 + 11 + salt * 13) % VOCAB)
            .collect()
    };
    // `(slot, tokens, held)` a lane.
    let fire = |shell: &mut Shell, lanes: &[(u32, &[u32], u32)]| -> Vec<Vec<f32>> {
        let seated: Vec<Seated<'_>> = lanes
            .iter()
            .map(|&(slot, tokens, held)| Seated {
                pages: &pages[slot as usize],
                held: Some(held),
                ..Seated::of(Lane {
                    slot,
                    word: word(tokens.len() as u32),
                    tokens,
                })
            })
            .collect();
        let want: Vec<Readout> = lanes.iter().map(|_| Readout::Last).collect();
        shell.fire_rows(&seated, &want).expect("the fire serves")
    };
    // Decoding lanes in slots 0 and 2, their twins in 3 and 5; the prompt in
    // 1, its twin in 4.
    for slot in 0..6 {
        shell.open(slot).expect("a slot opens");
    }
    for (slot, salt) in [(0, 0), (3, 0), (2, 2), (5, 2)] {
        fire(&mut shell, &[(slot, &prompt(salt), 0)]);
    }
    let (one, fresh, other) = ([5u32], prompt(1)[..24].to_vec(), [9u32]);
    let mixed = fire(
        &mut shell,
        &[(0, &one, PROMPT), (1, &fresh, 0), (2, &other, PROMPT)],
    );
    let alone = [
        fire(&mut shell, &[(3, &one, PROMPT)]).swap_remove(0),
        fire(&mut shell, &[(4, &fresh, 0)]).swap_remove(0),
        fire(&mut shell, &[(5, &other, PROMPT)]).swap_remove(0),
    ];
    for (lane, (a, b)) in alone.iter().zip(&mixed).enumerate() {
        let apart = testing::worst(a, b);
        eprintln!("{graphs:?} lane {lane}: worst {apart}");
        assert!(
            apart < 1e-3,
            "{graphs:?}: lane {lane}'s last row in the mixed fire is not its own ({apart})"
        );
    }
}

#[test]
fn a_mixed_fires_last_rows_are_each_lanes_own() {
    if !crate::common::require_device() {
        return;
    }
    serve(Graphs::Off);
    serve(Graphs::On);
}
