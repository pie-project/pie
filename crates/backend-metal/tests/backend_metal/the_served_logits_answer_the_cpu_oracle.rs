#![cfg(target_vendor = "apple")]

//! A dense model served on Metal, its fused kernels as the `kernels/metal`
//! manifests launch them, answers what the `backend-cpu` oracle answers over
//! the same seeded planes: a prompt, then a fixed script teacher-forced (each
//! step's prefix served whole from a reopened slot, never its own argmax), the
//! same top token at every step and every token's log probability within a
//! bf16 forward's distance of the oracle's.

use std::collections::HashMap;

use backend_metal::Lane;
use poem::Request;

use super::a_scattered_pool_serves_the_same_logits::{fixture_of, load_with, seeded};

const CONTEXT: u32 = 1024;
const PAGE: u32 = 16;
const PROMPT: u32 = 24;
const STEPS: u32 = 8;
/// The widest a bf16 forward's log probability of any token may stray from
/// the f32 oracle's (it strays 0.0005 here).
const LOGPROB: f32 = 0.02;

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&v| f64::from(v - max).exp()).sum();
    let log_sum = sum.ln() as f32 + max;
    logits.iter().map(|&v| v - log_sum).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(at, best), (i, &x)| {
            if x > best { (i, x) } else { (at, best) }
        })
        .0
}

/// The seeded planes as the floats they hold.
fn floats(trace: &poem_ir::Trace) -> HashMap<String, Vec<f32>> {
    seeded(trace)
        .into_iter()
        .filter_map(|(name, _, leaf, bytes)| {
            let values = match leaf {
                ztensor::Leaf::BF16 => crate::common::bf16_floats(&bytes),
                ztensor::Leaf::F32 => bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
                _ => return None,
            };
            Some((name, values))
        })
        .collect()
}

/// Qwen3-0.6B's own shapes (per-head q/k norms, the fused MLP), cut to a
/// few layers. (The oracle has no host forward of Qwen3.5's
/// `ssm.causal_conv1d` nor of Gemma 4's custom masks, so neither is here.)
#[test]
fn the_served_logits_answer_the_cpu_oracle() {
    answers_the_oracle("qwen3-0.6b", 4);
}

fn answers_the_oracle(model: &str, layers: u32) {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let fixture = fixture_of(model, Some(layers));
    let word = |n: u32| fixture.trace.facts.word(&Request::new(n, false));
    let mut tokens: Vec<u32> = (0..PROMPT).map(|at| (11 + at * 37) % 997).collect();
    let script: Vec<u32> = (0..STEPS).map(|at| (5 + at * 53) % 997).collect();

    let planes = floats(&fixture.trace);
    let mut oracle = backend_cpu::Forward::new(fixture.trace.clone(), None, &|name, count| {
        let plane = planes
            .get(name)
            .unwrap_or_else(|| panic!("the oracle reads `{name}`, which is not seeded"));
        assert_eq!(plane.len(), count, "`{name}`");
        plane.clone()
    })
    .expect("the oracle reads every op of the trace")
    .at_context(CONTEXT, PAGE);

    let mut shell = load_with(&fixture, CONTEXT);
    let mut faults = Vec::new();
    for step in 0..=STEPS as usize {
        if step > 0 {
            tokens.push(script[step - 1]);
        }
        shell.open(0).expect("the slot reopens");
        let got = shell
            .fire(&[Lane {
                slot: 0,
                word: word(tokens.len() as u32),
                tokens: &tokens,
            }])
            .expect("the prefix fires")
            .remove(0);
        let backend_cpu::forward::Values::F32(all) = oracle
            .step(&tokens, 0, word(tokens.len() as u32))
            .expect("the oracle reads the prefix")
            .into_iter()
            .find(|o| o.name == "logits")
            .expect("the oracle's logits")
            .values
        else {
            panic!("the oracle's logits are floats");
        };
        let want = &all[all.len() - got.len()..];
        let (top, oracle_top) = (argmax(&got), argmax(want));
        let (got, want) = (log_softmax(&got), log_softmax(want));
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "{model} step {step}: top {top} (oracle {oracle_top}), max |Δlogprob| {worst:.4}"
        );
        if top != oracle_top {
            faults.push(format!(
                "{model} step {step}: the served top token {top} is not the oracle's {oracle_top}"
            ));
        }
        if worst > LOGPROB {
            faults.push(format!(
                "{model} step {step}: a token's log probability strays {worst} from the oracle's"
            ));
        }
    }
    assert!(faults.is_empty(), "{faults:#?}");
}
