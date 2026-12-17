//! Inkling 2 Mini's miniature run on the host from an imported artifact: each
//! prompt prefilled whole and then fed again a token a step, every step's
//! logits written for the Gate A comparison against transformers'
//! (`hf_ref.py` beside the artifact's import). Needs the artifact, so it is
//! ignored in the suite:
//!
//! ```text
//! PIE_INKLING2_ZT=<artifact.zt> PIE_INKLING2_IDS=<ids.json> \
//! PIE_INKLING2_OUT=<logits.f32> [PIE_INKLING2_DEPLOYMENT=<row>] cargo test --release -p backend-cpu \
//!     --test backend_cpu inkling_2 -- --ignored --nocapture
//! ```
//!
//! `ids.json` is a list of prompts' token ids; the output holds, per prompt,
//! the prefill's last row and then each step's row (`len` rows of the head's
//! width), f32.

use std::io::Write;

use backend_cpu::Forward;
use backend_cpu::forward::{Output, Values};
use poem_ir::{Platform, Request, Trace};

const MINI: &str = "inkling2(experts=16,layers=12,size=mini)-bf16-kv-bf16";

fn logits(outs: &[Output]) -> Vec<f32> {
    match outs.iter().find(|o| o.name == "logits") {
        Some(Output {
            values: Values::F32(v),
            ..
        }) => v.clone(),
        _ => panic!("the step reads out no logits"),
    }
}

fn word(trace: &Trace, tokens: usize) -> u64 {
    trace.facts.word(&Request::new(tokens as u32, false))
}

#[test]
#[ignore = "needs an imported Inkling 2 artifact"]
fn inkling_2_mini_logits_for_gate_a() {
    let zt = std::env::var("PIE_INKLING2_ZT").expect("PIE_INKLING2_ZT");
    let ids: Vec<Vec<u32>> = serde_json::from_str(
        &std::fs::read_to_string(std::env::var("PIE_INKLING2_IDS").expect("PIE_INKLING2_IDS"))
            .unwrap(),
    )
    .unwrap();
    let out = std::env::var("PIE_INKLING2_OUT").expect("PIE_INKLING2_OUT");
    // The miniature by default; `PIE_INKLING2_DEPLOYMENT` names another.
    let deployment = std::env::var("PIE_INKLING2_DEPLOYMENT").unwrap_or_else(|_| MINI.to_string());
    let trace = poem_compiler::catalog::deployment(&deployment)
        .expect("the catalog holds the miniature")
        .trace(Platform::Metal);
    let src = ztensor::Source::open(&zt).expect("open the artifact");
    let plane = |name: &str, n: usize| -> Vec<f32> {
        let t = src.tensor(name).unwrap_or_else(|_| {
            let near: Vec<&str> = src
                .names()
                .filter(|n| n.starts_with(&name[..name.len().min(14)]))
                .collect();
            panic!("the artifact holds no `{name}`; near: {near:?}")
        });
        let bytes = t.bytes().expect("read a plane");
        let wide = bytes.len() / n.max(1);
        match wide {
            2 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                .collect(),
            4 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            _ => panic!("`{name}`: {} bytes for {n} values", bytes.len()),
        }
    };
    let mut file = std::fs::File::create(&out).unwrap();
    for prompt in &ids {
        // The whole prompt in one step: its last row.
        let mut whole = Forward::new(trace.clone(), None, &plane).expect("load");
        let last = whole
            .step(prompt, 0, word(&trace, prompt.len()))
            .expect("prefill");
        let row = logits(&last);
        for v in &row {
            file.write_all(&v.to_le_bytes()).unwrap();
        }
        drop(whole);
        // A token a step, each step's row.
        let mut fed = Forward::new(trace.clone(), None, &plane).expect("load");
        for (at, &token) in prompt.iter().enumerate() {
            let step = fed
                .step(&[token], at as u32, word(&trace, 1))
                .expect("step");
            for v in &logits(&step) {
                file.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        eprintln!("inkling2 prompt of {} tokens done", prompt.len());
    }
}
