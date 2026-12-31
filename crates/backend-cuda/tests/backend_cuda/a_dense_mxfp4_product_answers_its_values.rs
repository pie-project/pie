//! A dense product over MXFP4 codes (e2m1 pairs under an e8m0 exponent a 32
//! of each row, no offset plane) answers the host's product over the values
//! they hold: at a decode's few rows, whose launch reads the codes as they
//! lie, and at a prompt's many, which a widened plane serves.

use std::path::Path;

use crate::common::{contract_of, fnv};
use backend_cuda::{Knobs, Lane, Shell};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, ops, trace_hybrid};
use poem_compiler::Budget;

const VOCAB: u32 = 64;
const K: usize = 384;
const N: usize = 200;
const CEILING: u32 = 512;

struct Dense {
    embed: Weight,
    w: Weight,
}

impl ForwardHybrid for Dense {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = ops::gather::embed(&inputs.tokens(), &self.embed, VOCAB);
        let y = ops::linear::matmul(&x, &self.w);
        poem::output("logits", &ops::rows::read(&y), None);
    }
}

/// Draws after draws, the same from the same `seed`.
fn draws(mut seed: u64) -> impl FnMut() -> u64 {
    move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        seed >> 33
    }
}

/// The weight's codes, two a byte, the low nibble first, its exponents, and
/// the embedding's bf16 values.
fn planes() -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let mut next = draws(fnv("w"));
    let codes = (0..N * K / 2).map(|_| next() as u8).collect();
    let exponents = (0..N * K / 32).map(|_| 120 + (next() % 4) as u8).collect();
    let mut next = draws(fnv("embed"));
    let embed = (0..VOCAB as usize * K)
        .map(|_| (next() % 255) as f32 / 128.0 - 1.0)
        .collect();
    (codes, exponents, embed)
}

fn write(path: &Path, (codes, exponents, embed): &(Vec<u8>, Vec<u8>, Vec<f32>)) {
    let embed: Vec<u8> = (embed.iter())
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    for (name, rows, dtype, planes) in [
        ("embed", VOCAB as usize, Dtype::Bf16, vec![embed.as_slice()]),
        ("w", N, Dtype::Mxfp4, vec![codes.as_slice(), exponents]),
    ] {
        let term = ztensor::Term::parse(dtype.term()).expect("its format is a type");
        writer
            .object(name, |o| {
                o.shape(vec![rows as u64, K as u64])
                    .term(term)
                    .planes(planes)
            })
            .unwrap_or_else(|why| panic!("`{name}` lands: {why}"));
    }
    writer.finish().expect("the checkpoint closes");
}

#[test]
fn a_dense_mxfp4_product_answers_its_values() {
    if !crate::common::require_device() {
        return;
    }
    let model = Dense {
        embed: Weight::sym("embed", [u64::from(VOCAB), K as u64], Dtype::Bf16),
        w: Weight::sym("w", [N as u64, K as u64], Dtype::Mxfp4),
    };
    let trace = trace_hybrid("dense-mxfp4", &model, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = dir.path().join("model.zt");
    let held = planes();
    write(&path, &held);
    let (codes, exponents, embed) = held;
    let weight = |at: usize| {
        let code = codes[at / 2] >> (at % 2 * 4) & 15;
        let value = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
        let value = if code & 8 != 0 { -value } else { value };
        value * 2f64.powi(i32::from(exponents[at / 32]) - 127)
    };
    let contract = contract_of(&path, &trace);
    let mut budget = Budget::new(1, CEILING);
    budget.buckets = vec![1, 4, 64, CEILING];
    let mut shell = Shell::stage(backend_cuda::Boot {
        knobs: Knobs {
            weights: backend_cuda::WeightPin::Dense,
            ..Knobs::default()
        },
        ..crate::common::boot(trace.clone(), &contract, &path, budget, CEILING, 1)
    })
    .and_then(|staged| staged.finish())
    .expect("the model loads");
    for rows in [1, 4, 64, 512] {
        shell.open(0).expect("the slot opens");
        let tokens: Vec<u32> = (0..rows).map(|t| (t * 7 + 3) % VOCAB).collect();
        let got = shell
            .fire(&[Lane {
                slot: 0,
                word: trace.facts.word(&Request::new(rows, false)),
                tokens: &tokens,
            }])
            .unwrap_or_else(|why| panic!("{rows} rows fire: {why}"))
            .remove(0);
        assert_eq!(got.len(), N);
        let x = &embed[tokens[rows as usize - 1] as usize * K..][..K];
        for (n, &got) in got.iter().enumerate() {
            let terms = || (0..K).map(|k| f64::from(x[k]) * weight(n * K + k));
            let (want, size) = (terms().sum::<f64>(), terms().map(f64::abs).sum::<f64>());
            // A bf16's rounding of the sum, and f32's of its terms.
            let slack = want.abs() / 256.0 + size * 1e-5;
            assert!(
                (f64::from(got) - want).abs() <= slack,
                "{rows} rows, column {n}: {got}, and its values answer {want}"
            );
        }
    }
}
