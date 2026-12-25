//! A GLM-5.4 miniature (its looped layers' later pass reading the first
//! pass's selected latent rows and its own through a window, merged by
//! their log-sum-exp) on the first device: a prompt in one fire answers as
//! the same prompt fed a row a fire, short of the window and past it, its
//! rows folded into the later pass's ring or kept in its buffer.

use std::path::Path;

use crate::backend::{Lane, Seated};
use crate::model_logits::{CONTEXT, fixture_in, folds_all, load, near, word};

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
    let windowed = shell.pools().rings().is_some();
    for rows in [3u32, 20] {
        let tokens: Vec<u32> = (0..rows).map(|at| (at * 37 + 11) % 512).collect();
        // Slot `slot` fed `step` rows a fire, each fire's rows folded where
        // `fold`: the last fire's logits.
        let mut fed = |slot: u32, step: usize, fold: bool| {
            let mut last = Vec::new();
            for (at, tokens) in tokens.chunks(step).enumerate() {
                let (held, brought) = ((at * step) as u32, tokens.len() as u32);
                last = shell
                    .fire_seated(&[Seated {
                        held: Some(held),
                        folded: if fold { held } else { 0 },
                        window: folds_all(windowed && fold, held, brought),
                        ..Seated::of(Lane {
                            slot,
                            word: word(&fixture.trace, brought),
                            tokens,
                        })
                    }])
                    .expect("the rows land");
            }
            last
        };
        let whole = fed(0, rows as usize, false);
        for (slot, step, fold) in [(1, 1, false), (2, 1, true), (3, 2, true)] {
            let got = fed(slot, step, fold);
            near(
                &format!("{rows} rows, {step} a fire, folded {fold}"),
                &got,
                &whole,
            );
        }
    }
}
