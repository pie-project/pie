//! A GLM-5.4 miniature (its looped layers' later pass reading the first
//! pass's selected latent rows and its own through a window, merged by
//! their log-sum-exp) on the first device: a prompt in one fire answers as
//! the same prompt fed in pieces, short of the window and past it.

use std::path::Path;

use crate::backend::{Lane, Seated};
use crate::model_logits::{CONTEXT, fixture_in, load, near, word};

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
        top_k = 2,
        moe_inter = 128,
        shared_inter = 128,
        loop_start = 1,
        loop_end = 3,
        loop_window = 8,
        drafters = [],
    )
"#;

#[test]
fn a_looped_mla_layer_answers_alike_in_one_fire_and_a_row_a_fire() {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.push(("glm5_mini.poem".to_string(), ENTRY.to_string()));
    let source = poem::star::Source::files(files).expect("the files are held");
    let program = poem::star::Program::open(&source, "glm5_mini.poem")
        .unwrap_or_else(|why| panic!("the miniature opens: {why:#}"));
    let fixture = fixture_in(Some(&program), "glm5_mini", None, "");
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
}
