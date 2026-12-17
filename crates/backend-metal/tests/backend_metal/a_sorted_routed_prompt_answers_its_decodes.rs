#![cfg(target_vendor = "apple")]

//! A quantized mixture's prompt, whose routed MLPs run as the sorted chain
//! (the gate-up leaving its rows sorted in the routed scratch, the SwiGLU and
//! the down reading them there), lands the last row's logits that the same
//! tokens fed one at a time land, each routed row on its own. The SwiGLU
//! between the chained matmuls is the chain's: a `fused.glu` launch over the
//! gate-up's own output reads rows the gate-up never wrote, and every prompt
//! past a routed tile's rows came out noise.

use backend_metal::serve::Seated;
use backend_metal::{Lane, Shell};

use super::a_scattered_pool_serves_the_same_logits::{Load, argmax, deployed_fixture, word};

const CONTEXT: u32 = 256;
/// Qwen3-30B-A3B's miniature: 16 experts, 8 a token. Every prompt length here
/// gives an expert two or more routes, which the profiles' `moe.tile_rows`
/// batch a tile of rows an expert.
const PROMPTS: [u32; 3] = [6, 40, 120];
/// The largest difference of the prompt's last row from the decodes', relative
/// to their largest logit: the two round their bf16 rows apart; noise is O(1).
const SPREAD: f32 = 0.05;

fn spread(want: &[f32], got: &[f32]) -> f32 {
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    want.iter()
        .zip(got)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        / scale
}

/// The logits of `tokens`' last row on `slot`, fed `at_once` tokens a fire.
fn served(
    shell: &mut Shell,
    trace: &poem_ir::Trace,
    slot: u32,
    tokens: &[u32],
    at_once: usize,
) -> Vec<f32> {
    let mut held = 0u32;
    let mut last = Vec::new();
    for fed in tokens.chunks(at_once) {
        let got = shell
            .fire_seated(&[Seated {
                replay_stated: None,
                held: Some(held),
                ..Seated::of(Lane {
                    slot,
                    word: word(trace, fed.len() as u32),
                    tokens: fed,
                })
            }])
            .unwrap_or_else(|why| panic!("{} tokens a fire are served: {why}", fed.len()));
        held += fed.len() as u32;
        last = got.into_iter().next_back().expect("a logits row");
    }
    last
}

#[test]
fn a_sorted_routed_prompt_answers_its_decodes() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let fixture = deployed_fixture("qwen3_moe(experts=16,layers=4,size=30b_a3b)-u4g64-kv-bf16");
    let mut shell = Load {
        context: CONTEXT,
        measure: engine::rates::Measuring::Skip,
        ..Load::default()
    }
    .boot(&fixture)
    .and_then(|mut shell| shell.raise_whole().map(|()| shell))
    .unwrap_or_else(|why| panic!("the shell loads: {why}"));
    for (at, rows) in PROMPTS.into_iter().enumerate() {
        let tokens: Vec<u32> = (0..rows).map(|at| (at * 37 + 11) % 256).collect();
        let (prompt_slot, decode_slot) = (2 * at as u32 % 4, 2 * at as u32 % 4 + 1);
        let prompt = served(
            &mut shell,
            &fixture.trace,
            prompt_slot,
            &tokens,
            tokens.len(),
        );
        let decodes = served(&mut shell, &fixture.trace, decode_slot, &tokens, 1);
        let off = spread(&decodes, &prompt);
        assert!(
            off < SPREAD,
            "a prompt of {rows} rows lands its last row {off} off the decodes' \
             (argmax {} against {})",
            argmax(&prompt),
            argmax(&decodes)
        );
    }
}
