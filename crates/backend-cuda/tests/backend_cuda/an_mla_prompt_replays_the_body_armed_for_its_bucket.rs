//! A prompt of a gated-MLA hybrid (GigaChat 4's miniature: Gated DeltaNet
//! blocks and one MLA block) replays the body its bucket armed, whatever
//! rows each lane of the armed composition held: the MLA plan states its
//! causality by the window's regime, as its kernel launches, so a plan
//! armed over lanes of one row and a served lane of many agree. The
//! replayed prompts, one lane a fire or three in one, answer what the same
//! prompts walked eagerly answer.

use backend_cuda::{Graphs, Knobs, Shell};
use poem::Dtype;

use crate::common::miniature::{self, drift};

/// Three Gated DeltaNet blocks and one MLA block, a few experts, at a
/// narrow width; the MLA's latent and rope dims the release's.
const ENTRY: &str = "gigachat4(dense_inter=512,experts=8,hidden=512,index_heads=4,k_heads=2,\
                     layers=4,mla_heads=16,moe_inter=256,shared_inter=256,top_k=2,v_heads=4,\
                     vocab=4096).poem";
/// As many lanes as the 8-row bucket's rows: arming fires it as eight
/// lanes of one row.
const SLOTS: u32 = 8;
/// The prompts served one lane a fire, then three served in one fire.
const ALONE: [u32; 5] = [2, 8, 21, 46, 200];
const TOGETHER: [u32; 3] = [5, 9, 13];
const TOLERANCE: f32 = 1e-2;

fn prompt(rows: u32, salt: u32) -> Vec<u32> {
    (0..rows).map(|t| (t * 31 + salt * 7 + 3) % 4096).collect()
}

/// Each prompt's last logits, served on fresh slots of `shell`.
fn serve(shell: &mut Shell, trace: &poem::Trace) -> Vec<Vec<f32>> {
    let mut answers = Vec::new();
    for (slot, rows) in (0u32..).zip(ALONE) {
        shell.open(slot).expect("the slot opens");
        let tokens = prompt(rows, slot);
        answers.extend(miniature::fire(shell, trace, &[(slot, &tokens)]));
    }
    let slots: Vec<u32> = (ALONE.len() as u32..).take(TOGETHER.len()).collect();
    let tokens: Vec<Vec<u32>> = slots
        .iter()
        .zip(TOGETHER)
        .map(|(&slot, rows)| prompt(rows, slot))
        .collect();
    let lanes: Vec<(u32, &[u32])> = slots
        .iter()
        .zip(&tokens)
        .map(|(&slot, tokens)| {
            shell.open(slot).expect("the slot opens");
            (slot, tokens.as_slice())
        })
        .collect();
    answers.extend(miniature::fire(shell, trace, &lanes));
    answers
}

fn argmax(row: &[f32]) -> Option<usize> {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(at, _)| at)
}

#[test]
fn an_mla_prompt_replays_the_body_armed_for_its_bucket() {
    if !crate::common::require_device() {
        return;
    }
    let trace = miniature::traced(
        "gigachat4.poem",
        ENTRY,
        &[],
        poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16),
    );
    let knobs = |graphs: bool| Knobs {
        walked: !graphs,
        pin: graphs.then_some((Graphs::On, None)),
        // Its experts seated with the rest, so the lattice arms at load.
        weights_held: true,
        ..Knobs::default()
    };
    let (mut walked, _walked_scratch) =
        miniature::load_with(&trace, "gigachat4-walked", SLOTS, knobs(false));
    let eager = serve(&mut walked, &trace);
    drop(walked);
    let (mut armed, _armed_scratch) =
        miniature::load_with(&trace, "gigachat4-armed", SLOTS, knobs(true));
    let before = armed.body_stats().tally;
    let replayed = serve(&mut armed, &trace);
    let after = armed.body_stats().tally;
    eprintln!("armed serving: {before:?} -> {after:?}");
    assert_eq!(
        after.reshapes - before.reshapes,
        0,
        "a prompt's schedule moved from the body its bucket armed"
    );
    assert_eq!(
        after.hits - before.hits,
        (ALONE.len() + 1) as u64,
        "every prompt fire replays its bucket's body"
    );
    for (at, (got, want)) in replayed.iter().zip(&eager).enumerate() {
        let d = drift(got, want);
        eprintln!("lane {at}: drift {d}");
        assert_eq!(
            argmax(got),
            argmax(want),
            "lane {at} replayed picks another token than walked"
        );
        assert!(
            d <= TOLERANCE,
            "lane {at} replayed answers {d} away from walked"
        );
    }
}
