//! What the rank-group tests share: planes drawn by their names, the ranks as threads whose
//! collectives meet in memory, and a step's logits held to the ones one rank answers.

use std::sync::Arc;

use backend_cpu::forward::{Output, Values};
use backend_cpu::{Exchange, Forward, Group};
use poem_ir::{Dtype, Request, Trace, Ty};

pub const PROMPT: [u32; 9] = [7, 300, 41, 511, 2, 96, 257, 13, 404];
pub const NEXT: u32 = 77;

/// Plane `name`'s `count` values in [-1/2, 1/2), by its name alone.
pub fn drawn(name: &str, count: usize) -> impl Iterator<Item = f32> {
    let mut seed = (name.as_bytes().iter()).fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    (0..count).map(move |_| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    })
}

/// A whole plane's values by its name: norms near one, the rest small.
pub fn plane(name: &str, count: usize) -> Vec<f32> {
    let norm = crate::norm_plane::is_norm_plane(name);
    drawn(name, count)
        .map(|unit| if norm { 1.0 + 0.5 * unit } else { 0.2 * unit })
        .collect()
}

/// `trace` with every activation held f32, so the ranks' sums differ from one rank's only by
/// their order, not by bf16 roundings of the terms.
pub fn widened(mut trace: Trace) -> Trace {
    for decl in &mut trace.values {
        if let Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == Dtype::Bf16
        {
            *dtype = Dtype::F32;
        }
    }
    trace
}

pub fn word(trace: &Trace, tokens: usize) -> u64 {
    trace.facts.word(&Request::new(tokens as u32, false))
}

/// The logits a step reads out, none where it reads out none.
pub fn logits(outs: Vec<Output>) -> Vec<f32> {
    match outs.into_iter().find(|out| out.name == "logits") {
        Some(Output {
            values: Values::F32(v),
            ..
        }) => v,
        _ => Vec::new(),
    }
}

/// What each of `ranks` ranks, a thread each, answers.
pub fn group<T: Send>(ranks: usize, rank: impl Fn(Group) -> T + Sync) -> Vec<T> {
    let exchange = Exchange::new(ranks);
    let run = &rank;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..ranks)
            .map(|rank| {
                let exchange = Arc::clone(&exchange);
                scope.spawn(move || run(Group { rank, exchange }))
            })
            .collect();
        (handles.into_iter())
            .map(|h| h.join().expect("a rank ran"))
            .collect()
    })
}

/// The prefill's and the decode's logits of one forward, `group` its rank.
pub fn steps(trace: &Trace, group: Option<Group>) -> [Vec<f32>; 2] {
    let mut me = Forward::new(trace.clone(), group, &plane).expect("the micro loads");
    let first = me
        .step(&PROMPT, 0, word(trace, PROMPT.len()))
        .expect("the prefill runs");
    let second = me
        .step(&[NEXT], PROMPT.len() as u32, word(trace, 1))
        .expect("the decode runs");
    [logits(first), logits(second)]
}

/// How far `got` is from `want`: the root of the mean squared difference over the root of
/// `want`'s mean square.
pub fn apart(got: &[f32], want: &[f32]) -> f32 {
    let diff: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    (diff / norm).sqrt()
}

/// Every rank of `split` answers `want`, one rank's prefill and decode.
pub fn answers(split: &Trace, ranks: usize, want: &[Vec<f32>; 2]) {
    for (r, got) in group(ranks, |rank| steps(split, Some(rank)))
        .iter()
        .enumerate()
    {
        for (s, step) in ["prefill", "decode"].iter().enumerate() {
            let off = apart(&got[s], &want[s]);
            assert!(
                off < 1e-4,
                "{ranks} ranks: rank {r}'s {step} logits are {off} apart from one rank's"
            );
        }
    }
}
