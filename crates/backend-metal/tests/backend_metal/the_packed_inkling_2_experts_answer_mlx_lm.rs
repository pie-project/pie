#![cfg(target_vendor = "apple")]

//! Inkling-2-Mini's routed experts read packed as released (NVFP4 layers,
//! then MXFP8 ones) serve logits at least as near mlx-lm's as the deployment
//! that widens them to bfloat does, off the same release, over the same
//! teacher-forced text.
//!
//! The reference is mlx-lm's reading of the release with its activations
//! in f32: it serves the same NVFP4 and MXFP8 planes packed, dequantized
//! exactly inside its own kernels, so it carries no bfloat rounding and
//! shares neither Pie deployment's. The widened bank rounds each weight
//! (`e2m1 · e4m3 · gain`, its down projection's under the conv residual scale
//! too) to bfloat once on the host; the packed one reads its codes and scales
//! as stored. Both Pie deployments carry bfloat activations, and a routed
//! model's logits move by a top-k choice that a last-bit rounding flips, so
//! no fixed distance tells a faithful packed read from a wrong one.
//!
//! The yardstick is the widened deployment's own distance from the
//! reference, `w`, summed over the text: what a bfloat reading of these
//! planes lands from their exact one. A faithful packed read is another such
//! reading, its distance from the widened one of that same scale (two
//! faithful packed reads, the prompt kernel's and the per-route matvec's,
//! lie further apart than the widened one lies from the reference), so in
//! the distance whose square KL is locally (half the Fisher-Rao one's) it
//! lies within `√w + √w` of the reference: KL at most `4w`. A read of a
//! wrong scale, block, row or gain lands orders past that.
//!
//! Runs off mlx-community's 4-bit release (`PIE_METAL_INKLING2_MLX`, its
//! directory) and mlx-lm's logits over the text
//! (`PIE_METAL_INKLING2_MLX_LOGITS`, written by
//! `scripts/inkling2-mlx-logits.py`). Skips without them.

use std::path::{Path, PathBuf};

use backend_metal::Lane;
use poem::Platform;

use super::a_scattered_pool_serves_the_same_logits::{Fixture, Load, argmax, word};

const PACKED: &str = "inkling2(experts=packed,size=mini)-u4g64-nvfp4-mxfp8-kv-bf16";
const WIDENED: &str = "inkling2(size=mini)-u4g64-kv-bf16";

/// mlx-lm's logits: the text's tokens, and the last `rows.len()` positions'
/// logits.
struct Reference {
    tokens: Vec<u32>,
    rows: Vec<Vec<f32>>,
}

fn reference(path: &Path) -> Reference {
    let bytes = std::fs::read(path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let [count, steps, vocab] = [words[0], words[1], words[2]].map(|v| v as usize);
    let tokens = words[3..3 + count].to_vec();
    let logits = &words[3 + count..];
    assert_eq!(
        logits.len(),
        steps * vocab,
        "{}: its logits",
        path.display()
    );
    let rows = logits
        .chunks(vocab)
        .map(|row| row.iter().map(|&bits| f32::from_bits(bits)).collect())
        .collect();
    Reference { tokens, rows }
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&v| f64::from(v - max).exp()).sum();
    let log_sum = sum.ln() + f64::from(max);
    logits.iter().map(|&v| f64::from(v) - log_sum).collect()
}

/// KL(p ‖ q) over the vocabulary both name.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let vocab = p.len().min(q.len());
    let (p, q) = (log_softmax(&p[..vocab]), log_softmax(&q[..vocab]));
    p.iter()
        .zip(&q)
        .map(|(&lp, &lq)| lp.exp() * (lp - lq))
        .sum()
}

/// Deployment `name`'s logits at the last row of each of `prefixes`, each
/// fired whole from a reopened slot.
fn served(name: &str, release: &Path, prefixes: &[&[u32]]) -> Vec<Vec<f32>> {
    let trace = poem_compiler::catalog::deployment(name)
        .unwrap_or_else(|| panic!("`{name}` is listed"))
        .trace(Platform::Metal);
    let contract = poem_compiler::catalog::repository()
        .contract_for(&trace, release)
        .unwrap_or_else(|why| panic!("`{name}` reads the release: {why}"));
    let fixture = Fixture::over(trace, contract, release.to_path_buf());
    let mut shell = Load::default()
        .boot(&fixture)
        .unwrap_or_else(|why| panic!("`{name}` loads: {why}"));
    // No runtime raises this shell's rung or grows its pool as its lanes
    // do: the widest rung and the whole pool are backed up front.
    shell.raise_whole().expect("the widest rung is backed");
    let segments = shell.pool_chunk_facts().segments.max;
    shell.commit_segments(segments).expect("the pool commits");
    prefixes
        .iter()
        .map(|tokens| {
            shell.open(0).expect("the slot reopens");
            shell
                .fire(&[Lane {
                    slot: 0,
                    word: word(&fixture.trace, tokens.len() as u32),
                    tokens,
                }])
                .expect("the prefix fires")
                .remove(0)
        })
        .collect()
}

#[test]
fn the_packed_inkling_2_experts_answer_mlx_lm() {
    let _device = crate::device_alone();
    let (Some(release), Some(logits)) = (
        std::env::var_os("PIE_METAL_INKLING2_MLX").map(PathBuf::from),
        std::env::var_os("PIE_METAL_INKLING2_MLX_LOGITS").map(PathBuf::from),
    ) else {
        eprintln!(
            "skipping: PIE_METAL_INKLING2_MLX and PIE_METAL_INKLING2_MLX_LOGITS name no release \
             and no mlx-lm logits"
        );
        return;
    };
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let reference = reference(&logits);
    let first = reference.tokens.len() - reference.rows.len() + 1;
    let prefixes: Vec<&[u32]> = (first..=reference.tokens.len())
        .map(|end| &reference.tokens[..end])
        .collect();
    let widened = served(WIDENED, &release, &prefixes);
    let packed = served(PACKED, &release, &prefixes);
    let (mut packed_kl, mut widened_kl) = (0.0f64, 0.0f64);
    let (mut packed_tops, mut widened_tops) = (0usize, 0usize);
    for (step, want) in reference.rows.iter().enumerate() {
        let (p, w) = (kl(want, &packed[step]), kl(want, &widened[step]));
        let top = argmax(want);
        let (pt, wt) = (argmax(&packed[step]), argmax(&widened[step]));
        eprintln!(
            "step {step}: mlx-lm's top {top}, packed {pt} (KL {p:.2e}), widened {wt} (KL {w:.2e})"
        );
        packed_kl += p;
        widened_kl += w;
        packed_tops += usize::from(pt == top);
        widened_tops += usize::from(wt == top);
    }
    eprintln!(
        "over the text: packed KL {packed_kl:.3e}, {packed_tops} tops; widened KL \
         {widened_kl:.3e}, {widened_tops} tops"
    );
    assert!(
        packed_kl <= 4.0 * widened_kl,
        "the packed logits stray {packed_kl:.3e} (KL over the text) from mlx-lm's, past four \
         times the widened deployment's {widened_kl:.3e}"
    );
}
