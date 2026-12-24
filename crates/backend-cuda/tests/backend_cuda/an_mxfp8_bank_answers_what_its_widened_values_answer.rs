#![cfg(all(feature = "device", feature = "cuda"))]

//! A routed bank held as MXFP8 (e4m3 codes, an e8m0 exponent a 32 of each
//! row, no activation quantization) answers the logits the same bank
//! widened to bf16 answers: every MXFP8 value is exact at bf16, so the two
//! differ only by rounding. The down projection's K is 384, twelve
//! exponents a row (three atom columns), as Inkling 2's 1152 is.

use std::path::Path;

use crate::common::{contract_of, fnv};
use backend_cuda::{Graphs, Knobs, Lane, Shell};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, ops, trace_hybrid};
use poem_compiler::Budget;
use poem_ir::{RouteScore, Trace};

const VOCAB: u32 = 64;
const HIDDEN: u64 = 256;
const INTER: u64 = 384;
const EXPERTS: u32 = 8;
const TOP_K: u32 = 4;
const CEILING: u32 = 128;
const PROMPT_LEN: u32 = 24;

struct Moe {
    embed: Weight,
    router: Weight,
    up: Weight,
    down: Weight,
    head: Weight,
}

impl Moe {
    fn new(bank: Dtype) -> Self {
        let e = u64::from(EXPERTS);
        Self {
            embed: Weight::sym("embed", [u64::from(VOCAB), HIDDEN], Dtype::Bf16),
            router: Weight::sym("moe.router", [e, HIDDEN], Dtype::Bf16),
            up: Weight::sym("moe.up", [e, INTER, HIDDEN], bank),
            down: Weight::sym("moe.down", [e, HIDDEN, INTER], bank),
            head: Weight::sym("lm_head", [u64::from(VOCAB), HIDDEN], Dtype::Bf16),
        }
    }
}

impl ForwardHybrid for Moe {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = ops::gather::embed(&inputs.tokens(), &self.embed, VOCAB);
        let r_logits = ops::linear::matmul(&x, &self.router);
        let (routes, weights) = ops::linear::moe_route(
            &r_logits,
            EXPERTS,
            TOP_K,
            RouteScore::Softmax,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        let up = ops::linear::indexed_matmul(&x, &self.up, &routes, TOP_K, None);
        let act = ops::elemwise::gelu(&up, true);
        let down = ops::linear::indexed_matmul(&act, &self.down, &routes, TOP_K, None);
        let combined = ops::linear::weighted_sum(&down, &weights);
        let logits = ops::linear::lm_head(&combined, &self.head);
        poem::output("logits", &logits, None);
    }
}

fn e4m3(code: u8) -> f32 {
    let (sign, exp, man) = (code >> 7, (code >> 3) & 15, f32::from(code & 7));
    let v = if exp == 0 {
        man / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + man / 8.0) * 2f32.powi(i32::from(exp) - 7)
    };
    if sign == 1 { -v } else { v }
}

/// A bank's codes and exponents, seeded by its name: codes short of NaN,
/// exponents 2^-7..2^-2 a 32 of each row.
fn bank(name: &str, count: usize) -> (Vec<u8>, Vec<u8>) {
    let mut seed = fnv(name);
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        seed >> 33
    };
    let codes = (0..count)
        .map(|_| ((next() % 0x70) as u8) | (((next() & 1) as u8) << 7))
        .collect();
    let exps = (0..count / 32).map(|_| 120 + (next() % 6) as u8).collect();
    (codes, exps)
}

fn write(path: &Path, trace: &Trace) {
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    for param in planes {
        let shape = param.shape.clone();
        let count = shape.iter().product::<u64>() as usize;
        let stem = param
            .name
            .strip_suffix(poem_ir::SCALES)
            .unwrap_or(&param.name);
        let (leaf, bytes): (ztensor::Leaf, Vec<u8>) = match param.dtype {
            Dtype::E4m3 => (ztensor::Leaf::E4M3, bank(stem, count).0),
            Dtype::E8m0 => (ztensor::Leaf::E8M0, bank(stem, count * 32).1),
            Dtype::Bf16 if stem.starts_with("moe.up") || stem.starts_with("moe.down") => {
                let (codes, exps) = bank(stem, count);
                let bytes = codes
                    .iter()
                    .enumerate()
                    .flat_map(|(at, &c)| {
                        let v = e4m3(c) * 2f32.powi(i32::from(exps[at / 32]) - 127);
                        ((v.to_bits() >> 16) as u16).to_le_bytes()
                    })
                    .collect();
                (ztensor::Leaf::BF16, bytes)
            }
            Dtype::Bf16 => {
                let mut seed = fnv(&param.name);
                let bytes = (0..count)
                    .flat_map(|_| {
                        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        let v = 0.5 * (((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5);
                        ((v.to_bits() >> 16) as u16).to_le_bytes()
                    })
                    .collect();
                (ztensor::Leaf::BF16, bytes)
            }
            other => panic!(
                "`{}` is {other:?}, which this miniature does not seed",
                param.name
            ),
        };
        writer
            .add(param.name.as_str(), shape, leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the checkpoint closes");
}

fn logits(bank: Dtype) -> Vec<f32> {
    let trace = trace_hybrid(&format!("moe-{bank:?}"), &Moe::new(bank), Platform::Cuda);
    let dir = tempfile::tempdir().expect("scratch dir");
    let container = dir.path().join("model.zt");
    write(&container, &trace);
    let contract = contract_of(&container, &trace);
    let mut budget = Budget::new(1, CEILING);
    budget.buckets = vec![1, 16, 64, CEILING];
    let staged = Shell::stage(backend_cuda::Boot {
        knobs: Knobs {
            pin: Some((Graphs::Off, None)),
            weights: backend_cuda::WeightPin::Dense,
            ..Knobs::default()
        },
        ..crate::common::boot(trace.clone(), &contract, &container, budget, CEILING, 1)
    })
    .expect("model stages");
    let mut shell = staged.finish().expect("model arms");
    shell.open(0).expect("slot opens");
    let prompt: Vec<u32> = (0..PROMPT_LEN).map(|t| (t * 7 + 3) % VOCAB).collect();
    let word = trace.facts.word(&Request::new(PROMPT_LEN, false));
    let mut out = shell
        .fire(&[Lane {
            slot: 0,
            word,
            tokens: &prompt,
        }])
        .expect("fire succeeds");
    out.remove(0)
}

#[test]
fn an_mxfp8_bank_answers_what_its_widened_values_answer() {
    if !crate::common::require_device() {
        return;
    }
    let mx = logits(Dtype::Mxfp8);
    let wide = logits(Dtype::Bf16);
    assert_eq!(mx.len(), wide.len());
    let (mut dot, mut a, mut b) = (0f64, 0f64, 0f64);
    for (&x, &y) in mx.iter().zip(&wide) {
        dot += f64::from(x) * f64::from(y);
        a += f64::from(x) * f64::from(x);
        b += f64::from(y) * f64::from(y);
    }
    let cos = dot / (a.sqrt() * b.sqrt()).max(1e-30);
    eprintln!("mxfp8 vs widened: cos={cos:.6}");
    assert!(
        cos > 0.999,
        "the MXFP8 bank's logits drift from its widened values' (cos {cos})"
    );
}
