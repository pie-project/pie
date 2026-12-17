//! The MoE micro served by one rank and by `N` simulated tensor-parallel
//! ranks that cut each routed bank by its experts: each rank holds an even
//! block of whole experts, makes the rows routed to them and zeros for the
//! rest, carries them through the gated unit unreduced, and sums its rows
//! with the others' once after the combine. Every rank's logits are the
//! ones one rank answers, at 2, 4 and 8 ranks, through a prefill and the
//! decode after it.

use std::sync::Arc;

use backend_cpu::forward::{Output, Values};
use backend_cpu::{Exchange, Forward, Group};
use poem_compiler::project::{MeshPlan, project_all_stages};
use poem_compiler::shard::infer::Experts;
use poem_ir::{Dtype, Platform, Request, Trace};

const MICRO: &str = "qwen35(experts=32,layers=4,size=a3b)";

fn fnv(name: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// A whole plane's values by its name: norms near one, the rest small.
fn plane(name: &str, count: usize) -> Vec<f32> {
    let norm = name.ends_with("norm");
    let mut seed = fnv(name);
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            if norm { 1.0 + 0.05 * unit } else { 0.08 * unit }
        })
        .collect()
}

/// `trace` with every activation held f32, so the ranks' sums differ from
/// one rank's only by their order.
fn widened(mut trace: Trace) -> Trace {
    for decl in &mut trace.values {
        if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == Dtype::Bf16
        {
            *dtype = Dtype::F32;
        }
    }
    trace
}

fn word(trace: &Trace, tokens: usize) -> u64 {
    trace.facts.word(&Request::new(tokens as u32, false))
}

const PROMPT: [u32; 9] = [7, 300, 41, 511, 2, 96, 257, 13, 404];
const NEXT: u32 = 77;

fn logits(outs: Vec<Output>) -> Vec<f32> {
    match outs.into_iter().find(|out| out.name == "logits") {
        Some(Output {
            values: Values::F32(v),
            ..
        }) => v,
        _ => Vec::new(),
    }
}

/// The prefill's and the decode's logits of one forward, `group` its rank.
fn steps(trace: &Trace, group: Option<Group>) -> [Vec<f32>; 2] {
    let mut me = Forward::new(trace.clone(), group, &plane).expect("the micro loads");
    let first = me
        .step(&PROMPT, 0, word(trace, PROMPT.len()))
        .expect("the prefill runs");
    let second = me
        .step(&[NEXT], PROMPT.len() as u32, word(trace, 1))
        .expect("the decode runs");
    [logits(first), logits(second)]
}

fn group(trace: &Trace, ranks: usize) -> Vec<[Vec<f32>; 2]> {
    let exchange = Exchange::new(ranks);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..ranks)
            .map(|rank| {
                let exchange = Arc::clone(&exchange);
                scope.spawn(move || steps(trace, Some(Group { rank, exchange })))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a rank ran"))
            .collect()
    })
}

/// How far `got` is from `want`: the root of the mean squared difference
/// over the root of `want`'s mean square.
fn apart(got: &[f32], want: &[f32]) -> f32 {
    let diff: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    (diff / norm).sqrt()
}

#[test]
fn experts_cut_by_their_experts_answer_what_one_rank_answers() {
    let whole = poem_compiler::catalog::trace_of(MICRO, Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
    let one = project_all_stages(&whole, &MeshPlan::new(1, 1, 1))
        .expect("one rank projects")
        .remove(0)
        .trace;
    let want = steps(&widened(one), None);
    for logits in &want {
        assert!(!logits.is_empty(), "one rank reads out its logits");
        assert!(logits.iter().all(|v| v.is_finite()), "one rank's logits");
    }
    for ranks in [2u32, 4, 8] {
        let mesh = MeshPlan::new(1, ranks, 1).with_experts_per_stage(vec![Experts::Cut]);
        let split = project_all_stages(&whole, &mesh)
            .unwrap_or_else(|why| panic!("the micro splits {ranks} ways: {why}"))
            .remove(0)
            .trace;
        assert!(
            poem_compiler::shard::infer::uncut_banks(&split).is_empty(),
            "{ranks} ranks: every routed bank is cut by its experts"
        );
        let got = group(&widened(split), ranks as usize);
        for (r, got) in got.iter().enumerate() {
            for (s, step) in ["prefill", "decode"].iter().enumerate() {
                let off = apart(&got[s], &want[s]);
                assert!(
                    off < 1e-4,
                    "{ranks} ranks: rank {r}'s {step} logits are {off} apart from one rank's"
                );
            }
        }
    }
}
