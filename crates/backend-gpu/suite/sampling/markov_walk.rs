//! `sampling.markov_walk` against a host reference: picks exact, biased
//! logits within a bound.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::sampling::markov_walk::markov_walk;
use poem_ir::Dtype;

use super::{GUARD, read, read_i32, rounded, windowed};
use crate::gpu::{Gpu, noise};

/// A Markov head: `embed`, a row a token, and `head`, a row a column of the
/// logits, each `rank` wide.
pub struct Head<'a> {
    pub embed: &'a [f32],
    pub head: &'a [f32],
    pub rank: usize,
}

/// The biased rows, before any rounding, and the picks. The readout at depth
/// `i` of its block (its position past `ends - block + 1`) adds
/// `head . embed[t]`, `t` the pick of the readout at depth `i - 1`; at depth
/// 0, or where the row before is not that readout, its own token.
///
/// The backends part here, and the picks stand with CUDA where they are the
/// first largest of the f32 sums (Metal's are of the rows as landed), with
/// Metal where a NaN is no value, a row outside its block keeps its logits,
/// and a token of no embedding biases nothing.
pub fn reference(
    logits: &[Vec<f32>],
    tokens: &[i32],
    positions: &[i32],
    ends: &[i32],
    head: &Head<'_>,
    block: i32,
) -> (Vec<Vec<f32>>, Vec<i32>) {
    let place =
        |r: usize| Some(positions[r] - (ends[r] - block + 1)).filter(|d| (0..block).contains(d));
    let (mut biased, mut picks) = (Vec::new(), Vec::new());
    for (r, row) in logits.iter().enumerate() {
        let Some(depth) = place(r) else {
            biased.push(row.clone());
            picks.push(-1);
            continue;
        };
        let follows =
            depth > 0 && r > 0 && ends[r - 1] == ends[r] && place(r - 1) == Some(depth - 1);
        let token = if follows { picks[r - 1] } else { tokens[r] };
        let embedded = usize::try_from(token)
            .ok()
            .and_then(|t| head.embed.get(t * head.rank..(t + 1) * head.rank));
        let mut sums = Vec::new();
        let mut pick: Option<usize> = None;
        for (v, &logit) in row.iter().enumerate() {
            let mut sum = f64::from(logit);
            if let Some(embedded) = embedded {
                for d in 0..head.rank {
                    sum += f64::from(embedded[d]) * f64::from(head.head[v * head.rank + d]);
                }
            }
            let sum = sum as f32;
            sums.push(sum);
            if !sum.is_nan() && pick.is_none_or(|p| sum > sums[p]) {
                pick = Some(v);
            }
        }
        biased.push(sums);
        picks.push(pick.map_or(-1, |p| p as i32));
    }
    (biased, picks)
}

#[test]
fn a_markov_walk_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let (rank, block) = (256usize, 5i32);
    for vocab in [600usize, 601] {
        // Three blocks: one whole; one cut after its third row; one whose
        // first two rows are not read, its next row its own token's. Between
        // them a row before its block's first and one past its last.
        let positions = [
            10, 11, 12, 13, 14, 3, 4, 5, 6, 22, 23, 24, 25, 0, 1, 2, 3, 4,
        ];
        let ends = [
            14, 14, 14, 14, 14, 8, 8, 8, 8, 24, 24, 24, 24, 4, 4, 4, 4, 4,
        ];
        let rows = positions.len();
        let mut tokens: Vec<i32> = (0..rows).map(|r| (r * 37 + 5) as i32 % 600).collect();
        let mut embed: Vec<f32> = noise(3, vocab * rank);
        let mut head: Vec<f32> = noise(5, vocab * rank).iter().map(|v| v / 16.0).collect();
        let mut logits = noise(7, rows * vocab);
        // Row 1 ties its largest at two columns whose biases are alike.
        head.copy_within(50 * rank..51 * rank, 90 * rank);
        (logits[vocab + 50], logits[vocab + 90]) = (4096.0, 4096.0);
        // Row 2 hides columns behind NaNs, and row 3 is NaN alone: its pick,
        // -1, embeds no token for row 4.
        logits[2 * vocab] = f32::NAN;
        logits[2 * vocab + 77] = f32::NAN;
        logits[3 * vocab..4 * vocab].fill(f32::NAN);
        // A block's own token outside the vocabulary.
        tokens[4 + 1] = -3;
        // Row 13 opens a block. Column 30's sum lies a quarter over column
        // 20's 256: bf16 rounds the two to one value, f32 parts them.
        let at = 13;
        tokens[at] = 599;
        embed[599 * rank..600 * rank].fill(0.0);
        embed[599 * rank] = 1.0;
        head[20 * rank] = 0.0;
        head[30 * rank] = 0.25;
        (logits[at * vocab + 20], logits[at * vocab + 30]) = (256.0, 256.0);

        let (embed, embed_v) = gpu.up(&embed);
        let (head, head_v) = gpu.up(&head);
        let table = |buf| Tensor::new(buf, vocab as u32, rank as u32, Dtype::Bf16);
        let weights = Head {
            embed: &embed_v,
            head: &head_v,
            rank,
        };
        let ids = |gpu: &mut Gpu, v: &[i32]| Tensor::new(gpu.up_i32(v), rows as u32, 1, Dtype::I32);
        let (tokens_t, positions_t, ends_t) = (
            ids(&mut gpu, &tokens),
            ids(&mut gpu, &positions),
            ids(&mut gpu, &ends),
        );
        for dtype in [Dtype::Bf16, Dtype::F32] {
            for ahead in [0, vocab, 2 * vocab] {
                let case = format!("{dtype} {vocab} wide, {ahead} values ahead");
                let (_, x, held) = windowed(&mut gpu, &logits, vocab, ahead, dtype);
                let blank = vec![1.0; logits.len()];
                let (plane, y, _) = windowed(&mut gpu, &blank, vocab, ahead, dtype);
                let picks = gpu.up_i32(&vec![-9; rows + 1]);
                gpu.run_windowed(|c| {
                    markov_walk(
                        c,
                        x.into(),
                        tokens_t.into(),
                        positions_t.into(),
                        ends_t.into(),
                        table(embed),
                        table(head),
                        block as u32,
                        y.into(),
                        Tensor::new(picks, rows as u32, 1, Dtype::I32).into(),
                    )
                });
                let held: Vec<Vec<f32>> = held.chunks(vocab).map(<[f32]>::to_vec).collect();
                let (want, mut want_picks) =
                    reference(&held, &tokens, &positions, &ends, &weights, block);
                assert_eq!(want_picks[at], 30, "{case}: the f32 sums part");
                assert_eq!(
                    rounded(want[at][20]).to_bits(),
                    rounded(want[at][30]).to_bits(),
                    "{case}: the rounded sums tie"
                );
                want_picks.push(-9);
                assert_eq!(read_i32(&gpu, picks, rows + 1), want_picks, "{case}");

                let got = read(&gpu, plane, ahead + logits.len() + 4, dtype);
                let (before, rest) = got.split_at(ahead);
                let (got, after) = rest.split_at(logits.len());
                assert!(
                    before.iter().chain(after).all(|&v| v == GUARD),
                    "{case}: the values beside the window stand"
                );
                for (at, (got, want)) in got.iter().zip(want.concat()).enumerate() {
                    let ulp = if dtype == Dtype::F32 {
                        0.0
                    } else {
                        want.abs() / 256.0
                    };
                    let bound = ulp + 1e-4 + want.abs() * 1e-6;
                    assert!(
                        (got.is_nan() && want.is_nan()) || (got - want).abs() <= bound,
                        "{case}: row {}, column {}: {got}, not {want}",
                        at / vocab,
                        at % vocab
                    );
                }
            }
        }
    }
}
