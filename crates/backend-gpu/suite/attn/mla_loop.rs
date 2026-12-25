//! A GLM-5.4 miniature (its looped layers' later pass reading the first
//! pass's selected latent rows and its own through a window, merged by
//! their log-sum-exp) on the first device: a prompt in one fire answers as
//! the same prompt fed a row a fire, past the window.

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
    for (slot, rows) in [(0u32, 3u32), (2, 20)] {
        let tokens: Vec<u32> = (0..rows).map(|at| (at * 37 + 11) % 512).collect();
        let whole = shell
            .fire_seated(&[Seated {
                held: Some(0),
                ..Seated::of(Lane {
                    slot,
                    word: word(&fixture.trace, rows),
                    tokens: &tokens,
                })
            }])
            .expect("the prompt lands");
        let mut last = Vec::new();
        for at in 0..rows as usize {
            last = shell
                .fire_seated(&[Seated {
                    held: Some(at as u32),
                    ..Seated::of(Lane {
                        slot: slot + 1,
                        word: word(&fixture.trace, 1),
                        tokens: &tokens[at..=at],
                    })
                }])
                .expect("a row lands");
        }
        near(&format!("{rows} rows"), &whole, &last);
    }
}
