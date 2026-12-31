//! A GLM-5.4 miniature (its looped layers' later pass reading the first
//! pass's selected latent rows and its own through a window, merged by
//! their log-sum-exp) and a Dots3 NOTE one (its windowed layers' latents
//! 1,024 wide) on the first device: a prompt in one fire answers as the same
//! prompt fed in pieces, short of the window and past it.

use std::path::Path;

use crate::backend::{Lane, Seated, Shell};
use crate::model_logits::{CONTEXT, Fixture, fixture_in, folds_all, load, near, word};

// (every expert taken: a choice near a tie may fall either way as a prompt is
// cut into fires)
const ENTRY: &str = r#"
load("./glm5.poem", glm5 = "model")

def model():
    return glm5(
        size = "v5p4",
        layers = 3,
        experts = 4,
        vocab = 512,
        hidden = 256,
        dense_layers = 1,
        dense_inter = 256,
        heads = 2,
        q_lora_rank = 128,
        kv_lora_rank = 128,
        qk_nope_head_dim = 64,
        qk_rope_head_dim = 64,
        v_head_dim = 64,
        index_heads = 2,
        index_head_dim = 64,
        index_top_k = 32,
        index_offset = 1,
        top_k = 4,
        moe_inter = 128,
        shared_inter = 128,
        loop_start = 1,
        loop_end = 3,
        loop_window = 8,
        drafters = [],
        vision = False,
    )
"#;

#[test]
fn a_looped_mla_layer_answers_alike_in_one_fire_and_a_row_a_fire() {
    let fixture = miniature("glm5_mini", ENTRY);
    let Some(mut shell) = load(&fixture, CONTEXT) else {
        return;
    };
    // Every length up to three windows, a row, two and five a fire: each
    // fire's rows folded into the later passes' rings, two layers' in one
    // record.
    let tokens: Vec<u32> = (0..24u32).map(|at| (at * 37 + 11) % 512).collect();
    for rows in 1..=tokens.len() {
        let mut fed = |slot: u32, step: usize| {
            let mut last = Vec::new();
            for (at, tokens) in tokens[..rows].chunks(step).enumerate() {
                last = shell
                    .fire_seated(&[Seated {
                        held: Some((at * step) as u32),
                        ..Seated::of(Lane {
                            slot,
                            word: word(&fixture.trace, tokens.len() as u32),
                            tokens,
                        })
                    }])
                    .expect("the rows land");
            }
            last
        };
        let whole = fed(0, rows);
        for (slot, step) in [(1, 1), (2, 2), (3, 5)] {
            near(
                &format!("{rows} rows, {step} a fire"),
                &fed(slot, step),
                &whole,
            );
        }
    }
    // A prompt of an odd row count beside a decode, one fire of both.
    let mut fire = |lanes: &[(u32, usize, usize)]| {
        let seated: Vec<Seated<'_>> = lanes
            .iter()
            .map(|&(slot, from, to)| Seated {
                held: Some(from as u32),
                ..Seated::of(Lane {
                    slot,
                    word: word(&fixture.trace, (to - from) as u32),
                    tokens: &tokens[from..to],
                })
            })
            .collect();
        shell.fire_seated(&seated).expect("the rows land")
    };
    let short = fire(&[(0, 0, 3)]);
    fire(&[(1, 0, 19)]);
    let long = fire(&[(1, 19, 20)]);
    fire(&[(2, 0, 19)]);
    for lanes in [[(3, 0, 3), (2, 19, 20)], [(2, 19, 20), (3, 0, 3)]] {
        let got = fire(&lanes);
        let want = lanes.map(|(slot, ..)| {
            if slot == 3 {
                short[0].clone()
            } else {
                long[0].clone()
            }
        });
        near("beside another class's lane", &got, &want);
    }
    two_lanes(&mut shell, &fixture);
}

/// Windowed layers of a 1,024-wide latent a head (the widest a lane holds)
/// between full, indexed ones of a narrower one.
const WIDE: &str = r#"
load("./dots3_note.poem", dots3_note = "model")

def model():
    return dots3_note(
        layers = 4,
        full_layers = [0, 1],
        experts = 4,
        vocab = 512,
        hidden = 256,
        full = struct(
            heads = 2,
            q_lora_rank = 128,
            kv_lora_rank = 512,
            qk_nope_head_dim = 64,
            qk_rope_head_dim = 64,
            v_head_dim = 64,
            theta = 80000000.0,
        ),
        sliding = struct(
            heads = 2,
            q_lora_rank = 128,
            kv_lora_rank = 1024,
            qk_nope_head_dim = 64,
            qk_rope_head_dim = 64,
            v_head_dim = 64,
            theta = 50000.0,
        ),
        window = 9,
        index_heads = 2,
        index_head_dim = 64,
        index_top_k = 32,
        dense_inter = 256,
        top_k = 2,
        moe_inter = 128,
        shared_inter = 128,
        vision = False,
        audio = False,
    )
"#;

#[test]
fn a_latent_of_1024_a_head_answers_alike_in_one_fire_and_over_several() {
    let fixture = miniature("dots3_mini", WIDE);
    if let Some(mut shell) = load(&fixture, CONTEXT) {
        two_lanes(&mut shell, &fixture);
    }
}

/// The model of `entry`, a file beside the shared ones.
fn miniature(name: &str, entry: &str) -> Fixture {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.push((format!("{name}.poem"), entry.to_string()));
    let source = poem::star::Source::files(files).expect("the files are held");
    let program = poem::star::Program::open(&source, &format!("{name}.poem"))
        .unwrap_or_else(|why| panic!("the miniature opens: {why:#}"));
    fixture_in(Some(&program), name, None, "")
}

/// Two lanes of different texts fed together, a row and two a fire, each
/// fire's rows folded into the rings: the last layer's ring ends its lane's
/// record, and a fold past it would land in the other lane's. Each lane
/// against its own text in one fire, at every row.
fn two_lanes(shell: &mut Shell, fixture: &Fixture) {
    let windowed = shell.pools().rings().is_some();
    let every: Vec<u32> = (0..24).collect();
    let texts: [Vec<u32>; 2] =
        [11u32, 23].map(|seed| (0..24u32).map(|at| (at * 37 + seed) % 512).collect());
    let mut fed = |lanes: &[(u32, usize)], step: usize, fold: bool| {
        let mut rows_of = vec![Vec::new(); lanes.len()];
        for at in (0..24).step_by(step) {
            let end = (at + step).min(24);
            let (held, brought) = (at as u32, (end - at) as u32);
            let seated: Vec<Seated<'_>> = lanes
                .iter()
                .map(|&(slot, text)| Seated {
                    held: Some(held),
                    folded: if fold { held } else { 0 },
                    window: folds_all(windowed && fold, held, brought),
                    readout: Some(&every[..brought as usize]),
                    ..Seated::of(Lane {
                        slot,
                        word: word(&fixture.trace, brought),
                        tokens: &texts[text][at..end],
                    })
                })
                .collect();
            // A lane's readout rows come back as its logits, laid end to end.
            let got = shell.fire_seated(&seated).expect("the rows land");
            for (lane, read) in got.iter().enumerate() {
                let width = read.len() / brought as usize;
                rows_of[lane].extend(read.chunks(width).map(<[f32]>::to_vec));
            }
        }
        rows_of
    };
    let whole = fed(&[(0, 0), (1, 1)], 24, false);
    for step in [1, 2] {
        for (lane, got) in fed(&[(2, 0), (3, 1)], step, true).iter().enumerate() {
            near(
                &format!("two lanes, {step} a fire, folded: lane {lane}"),
                got,
                &whole[lane],
            );
        }
    }
}
