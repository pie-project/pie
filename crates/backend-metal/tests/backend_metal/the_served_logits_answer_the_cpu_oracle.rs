#![cfg(target_vendor = "apple")]

//! A dense model served on Metal, its fused kernels as the `kernels/metal`
//! manifests launch them, answers what the `backend-cpu` oracle answers over
//! the same seeded planes: a prompt, then a fixed script teacher-forced (each
//! step's prefix served whole from a reopened slot, never its own argmax), the
//! exact forward's top token at every step, and a distribution as near the
//! exact forward's as the oracle's own bf16 forward is.
//!
//! The yardstick is the exact (f32) forward, not the bf16 one: two bf16
//! forwards that round in different places stray from each other about as
//! far as each strays from the exact one, so no fixed distance between them
//! tells a kernel that rounds once from one that rounds twice. Their distance
//! from the exact forward does.

use std::collections::HashMap;

use backend_metal::Lane;
use poem::Request;

use super::a_scattered_pool_serves_the_same_logits::{fixture_of, load_with, seeded};

const CONTEXT: u32 = 1024;
const PAGE: u32 = 16;
const PROMPT: u32 = 24;
const STEPS: u32 = 8;
/// How much further from the exact forward, in KL over the script, the
/// served distributions may be than the oracle's bf16 ones (1.05 here; an rms
/// row rounded twice made it 1.25).
const KL_OVER_BF16: f64 = 1.15;

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&v| f64::from(v - max).exp()).sum();
    let log_sum = sum.ln() as f32 + max;
    logits.iter().map(|&v| v - log_sum).collect()
}

/// KL(p ‖ q) of two log distributions, `p` the exact forward's.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    p.iter()
        .zip(q)
        .map(|(&lp, &lq)| f64::from(lp.exp()) * f64::from(lp - lq))
        .sum()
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
pub(super) fn floats(trace: &poem_ir::Trace) -> HashMap<String, Vec<f32>> {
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
    answers_the_oracle("qwen3(size=0p6b)", 4);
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
    let forward = || {
        backend_cpu::Forward::new(fixture.trace.clone(), None, &|name, count| {
            let plane = planes
                .get(name)
                .unwrap_or_else(|| panic!("the oracle reads `{name}`, which is not seeded"));
            assert_eq!(plane.len(), count, "`{name}`");
            plane.clone()
        })
        .expect("the oracle reads every op of the trace")
        .at_context(CONTEXT, PAGE)
    };
    let mut oracle = forward();
    let mut exact = forward().exact();
    let logits = |forward: &mut backend_cpu::Forward, tokens: &[u32], rows: usize| {
        let backend_cpu::forward::Values::F32(all) = forward
            .step(tokens, 0, word(tokens.len() as u32))
            .expect("the oracle reads the prefix")
            .into_iter()
            .find(|o| o.name == "logits")
            .expect("the oracle's logits")
            .values
        else {
            panic!("the oracle's logits are floats");
        };
        all[all.len() - rows..].to_vec()
    };

    let mut shell = load_with(&fixture, CONTEXT);
    let mut faults = Vec::new();
    let (mut served_kl, mut bf16_kl) = (0.0f64, 0.0f64);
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
        let bf16 = logits(&mut oracle, &tokens, got.len());
        let truth = logits(&mut exact, &tokens, got.len());
        let (top, want) = (argmax(&got), argmax(&truth));
        let truth = log_softmax(&truth);
        let (served, bf16) = (
            kl(&truth, &log_softmax(&got)),
            kl(&truth, &log_softmax(&bf16)),
        );
        eprintln!(
            "{model} step {step}: top {top} (exact {want}), KL {served:.2e} (bf16 {bf16:.2e})"
        );
        if top != want {
            faults.push(format!(
                "{model} step {step}: the served top token {top} is not the exact forward's {want}"
            ));
        }
        served_kl += served;
        bf16_kl += bf16;
    }
    if served_kl > KL_OVER_BF16 * bf16_kl {
        faults.push(format!(
            "{model}: the served distributions stray {served_kl:.3e} (KL over the script) from \
             the exact forward's, {:.2}x the oracle's bf16 forward's {bf16_kl:.3e}",
            served_kl / bf16_kl
        ));
    }
    assert!(faults.is_empty(), "{faults:#?}");
}
