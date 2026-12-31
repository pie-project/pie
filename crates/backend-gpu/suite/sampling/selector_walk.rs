//! `sampling.selector_walk` against a host reference, ids exact.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::sampling::selector_walk::selector_walk;
use poem_ir::Dtype;

use super::{read_i32, windowed};
use crate::gpu::{CSR_AT, Gpu, csr_at, noise};

/// The codebooks: `vocab` rows of `rank`, a predecessor's and a successor's.
pub struct Books<'a> {
    pub pred: &'a [f32],
    pub succ: &'a [f32],
    pub rank: usize,
}

/// One lane's picks, walked from `token`: a row's candidate scores its unary
/// logit and the codebooks' product with the row's hidden, where both ids
/// have a row in them; the first largest is picked and is the next row's
/// predecessor. A NaN is never larger, and nothing is larger than one. The
/// first `first` rows take their first candidate and leave the predecessor.
pub fn reference(
    cand: &[Vec<i32>],
    unary: &[Vec<f32>],
    hp: Option<&[Vec<f32>]>,
    token: i32,
    books: &Books<'_>,
    first: usize,
) -> Vec<i32> {
    let row_of = |book: &[f32], id: i32| -> Option<Vec<f64>> {
        let at = usize::try_from(id).ok()? * books.rank;
        let row = book.get(at..at + books.rank)?;
        Some(row.iter().map(|&v| f64::from(v)).collect())
    };
    let mut prev = token;
    let mut picks = Vec::new();
    for (r, ids) in cand.iter().enumerate() {
        if r < first {
            picks.push(ids[0]);
            continue;
        }
        let mut best = 0;
        let mut best_score = f64::NAN;
        for (c, &id) in ids.iter().enumerate() {
            let mut score = f64::from(unary[r][c]);
            if let (Some(p), Some(s)) = (row_of(books.pred, prev), row_of(books.succ, id)) {
                for d in 0..books.rank {
                    score += p[d] * hp.map_or(1.0, |hp| f64::from(hp[r][d])) * s[d];
                }
            }
            if c == 0 || score > best_score {
                (best, best_score) = (c, score);
            }
        }
        prev = ids[best];
        picks.push(prev);
    }
    picks
}

/// A drafter's walk as a program states it: 16 candidates a row, codebooks
/// of rank 256, with the projected hidden and an anchor row (blocks of 8), and
/// without either (blocks of 15).
#[test]
fn a_selector_walk_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let (vocab, k, rank) = (601usize, 16usize, 256usize);
    let (pred, pred_v) = gpu.up(&noise(3, vocab * rank));
    let mut succ = noise(5, vocab * rank);
    // Ids 40 and 41 follow alike, so they tie where their logits do.
    succ.copy_within(40 * rank..41 * rank, 41 * rank);
    let (succ, succ_v) = gpu.up(&succ);
    let books = Books {
        pred: &pred_v,
        succ: &succ_v,
        rank,
    };
    let book = |buf| Tensor::new(buf, vocab as u32, rank as u32, Dtype::Bf16);
    for (with_hp, first, block) in [(true, 1usize, 8usize), (false, 0, 15)] {
        // A lane of one row, and an empty one, among the blocks.
        let mut indptr = vec![0i32];
        for rows in [block, 1, 0, block, block] {
            indptr.push(indptr[indptr.len() - 1] + rows as i32);
        }
        let rows = indptr[indptr.len() - 1] as usize;
        let mut cand: Vec<Vec<i32>> = (0..rows * k)
            .map(|i| ((i * 7919 + 13) % vocab) as i32)
            .collect::<Vec<_>>()
            .chunks(k)
            .map(<[i32]>::to_vec)
            .collect();
        let mut unary: Vec<Vec<f32>> = noise(7, rows * k).chunks(k).map(<[f32]>::to_vec).collect();
        // Masked candidates, the first among them; a row all masked.
        for c in [0, 4, 15] {
            unary[2][c] = f32::NEG_INFINITY;
        }
        unary[3].fill(f32::NEG_INFINITY);
        // The largest score twice, the earlier id the larger.
        (cand[4][6], cand[4][11]) = (41, 40);
        (unary[4][6], unary[4][11]) = (1e6, 1e6);
        // NaN first, picked; NaN later, passed over.
        unary[5][0] = f32::NAN;
        unary[6][3] = f32::NAN;
        // Ids the codebooks hold no row of: a candidate that wins, so the
        // next row's predecessor, and a lane's own token.
        let second = indptr[3] as usize;
        cand[second + 2][9] = vocab as i32 + 3;
        unary[second + 2][9] = 1e6;
        cand[second + 4][1] = -1;
        let mut tokens: Vec<i32> = (0..rows).map(|r| ((r * 31 + 2) % vocab) as i32).collect();
        tokens[indptr[4] as usize] = -1;

        for ahead in [0, 4 * rank] {
            let (_, hp, hp_v) =
                windowed(&mut gpu, &noise(11, rows * rank), rank, ahead, Dtype::Bf16);
            let hp_v: Vec<Vec<f32>> = hp_v.chunks(rank).map(<[f32]>::to_vec).collect();
            let want: Vec<i32> = indptr
                .windows(2)
                .map(|w| w[0] as usize..w[1] as usize)
                .filter(|lane| !lane.is_empty())
                .flat_map(|lane| {
                    reference(
                        &cand[lane.clone()],
                        &unary[lane.clone()],
                        with_hp.then_some(&hp_v[lane.clone()]),
                        tokens[lane.start],
                        &books,
                        first,
                    )
                })
                .chain([-9])
                .collect();
            for at in CSR_AT {
                let csr = csr_at(&mut gpu, &indptr, at);
                let plane =
                    |buf, width: usize, dtype| Tensor::new(buf, rows as u32, width as u32, dtype);
                let cand = plane(gpu.up_i32(&cand.concat()), k, Dtype::I32);
                let unary = plane(gpu.up_f32(&unary.concat()), k, Dtype::F32);
                let tokens = plane(gpu.up_i32(&tokens), 1, Dtype::I32);
                let picks = gpu.up_i32(&vec![-9; rows + 1]);
                gpu.run_windowed(|c| {
                    selector_walk(
                        c,
                        cand.into(),
                        csr,
                        unary.into(),
                        with_hp.then_some(hp.into()),
                        tokens.into(),
                        book(pred),
                        book(succ),
                        first as u32,
                        plane(picks, 1, Dtype::I32).into(),
                    )
                });
                assert_eq!(
                    read_i32(&gpu, picks, rows + 1),
                    want,
                    "hidden {with_hp}, the CSR at {at}, {ahead} values ahead"
                );
            }
        }
    }
}
