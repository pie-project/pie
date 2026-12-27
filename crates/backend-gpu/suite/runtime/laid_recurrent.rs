//! A recurrent model (LFM3's first layers: two short convolutions, then
//! attention) armed, against the same model walked: a prompt of a length
//! the arm walk lays no fill of, a prompt's last piece behind full ones,
//! and the one-row decodes beside them replay a recorded body with a fill a
//! lay-only pass laid, and answer as the walk does, bit for bit. A pushed
//! row count (an operand's rows, which decide whether a one-row operand is
//! spread over the rows) named another family at every length, and such a
//! fire matched no body.

use crate::backend::{Lane, Seated, Shell};
use crate::model_logits::{CONTEXT, argmax, fixture, load, same, word};

/// Each prompt's pieces, each piece's rows, and a decode after: 40 rows is
/// no length the arm walk lays, nor are the last pieces of 19 behind 32 and
/// behind 64 and 64.
const PROMPTS: [&[u32]; 4] = [&[40], &[32, 19], &[64, 64, 19], &[16, 16, 16, 5]];

/// Every logit row of each prompt's pieces and its decode, each prompt in a
/// seat of its own.
fn serve(shell: &mut Shell, trace: &poem_ir::Trace) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    for (seat, pieces) in PROMPTS.iter().enumerate() {
        let total: u32 = pieces.iter().sum();
        let tokens: Vec<u32> = (0..total)
            .map(|at| (at * 37 + 11 + seat as u32) % 256)
            .collect();
        let mut held = 0u32;
        for &piece in *pieces {
            let got = shell
                .fire_seated(&[Seated {
                    held: Some(held),
                    ..Seated::of(Lane {
                        slot: seat as u32,
                        word: word(trace, piece),
                        tokens: &tokens[held as usize..(held + piece) as usize],
                    })
                }])
                .unwrap_or_else(|why| panic!("{pieces:?}: the piece of {piece} lands: {why}"));
            held += piece;
            rows.extend(got);
        }
        let next = [argmax(rows.last().expect("a row"))];
        let got = shell
            .fire_seated(&[Seated {
                held: Some(held),
                ..Seated::of(Lane {
                    slot: seat as u32,
                    word: word(trace, 1),
                    tokens: &next,
                })
            }])
            .unwrap_or_else(|why| panic!("{pieces:?}: the decode lands: {why}"));
        rows.extend(got);
    }
    rows
}

#[test]
fn a_recurrent_prompt_of_an_unlaid_length_replays_as_its_walk() {
    let fixture = fixture("lfm3", Some(3));
    let Some(mut eager) = load(&fixture, CONTEXT) else {
        return;
    };
    eager.walk_every_fire();
    let want = serve(&mut eager, &fixture.trace);
    drop(eager);

    let Some(mut shell) = load(&fixture, CONTEXT) else {
        return;
    };
    shell.record_bodies(None).expect("the load arms its bodies");
    shell.recorded_serving();
    shell.unkept_serving();
    shell.eager_serving();
    shell.filled_serving();
    shell.laid_serving();
    shell.serving = true;
    let got = serve(&mut shell, &fixture.trace);
    if <crate::backend::Api as backend_gpu::serve::Serve>::RECORDS {
        assert_eq!(
            [
                shell.recorded_serving(),
                shell.unkept_serving(),
                shell.eager_serving(),
                shell.filled_serving(),
            ],
            [0, 0, 0, 0],
            "a serving fire walked (recorded, with no body, stated eager, or for its fill)"
        );
        assert!(
            shell.laid_serving() >= 1,
            "no fire of an unlaid length laid its fill"
        );
    }
    same("the armed recurrence against its walk", &got, &want);
}
