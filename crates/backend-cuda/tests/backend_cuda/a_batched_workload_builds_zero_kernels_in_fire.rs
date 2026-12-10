#![cfg(feature = "device")]
//! Regression gate (CUDA + ROCm): after a loaded, graph-armed shell serves a
//! mixed multi-lane batch workload covering non-bucket decode lane counts
//! (1..=8 including 3, 5, 6, 7), multi-lane mixed decode+prefill steps, and
//! short/medium/long prefills, zero kernel instantiations and zero graph bodies
//! may be built during serving (`Tally::Compiled == 0 && Tally::BuiltInFire == 0`).

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::{Boot, Graphs, Lane, Seated, Shell};
use engine::fire::Readout;
use engine::live::Tally;
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, ops, trace_hybrid};
use poem_compiler::Budget;

const VOCAB: u32 = 128;
const WIDTH: u64 = 256;
const HEAD_DIM: u32 = 256;
const Q_HEADS: u32 = 8;
const KV_HEADS: u32 = 2;
const SM_SCALE: f32 = 0.0625;
const KV_ROW: &str = "kv";
const PAGE: u32 = 16;
const SLOTS: u32 = 10;

/// Miniature GQA + SwiGLU layer matching Qwen3.5's `(hd=256, q_heads=8,
/// kv_heads=2, group=4)` attention and dense linear geometry.
struct BatchGateModel;

impl ForwardHybrid for BatchGateModel {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let kv_plane = u64::from(KV_HEADS) * u64::from(HEAD_DIM);
        spec.kv(KV_ROW, Dtype::Bf16, [kv_plane, kv_plane], HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let q_plane = u64::from(Q_HEADS) * u64::from(HEAD_DIM);
        let kv_plane = u64::from(KV_HEADS) * u64::from(HEAD_DIM);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let q = ops::linear::matmul(&x, &w("q", q_plane, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", kv_plane, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", kv_plane, WIDTH));
        ops::attn::kv_append(
            &k,
            Some(&v),
            inputs.kv(KV_ROW),
            &inputs.write_page(KV_ROW),
            &inputs.write_offset(KV_ROW),
        );
        let a = ops::attn::attend(
            &q, &inputs, KV_ROW, Q_HEADS, KV_HEADS, HEAD_DIM, SM_SCALE, None, None, None, false,
            None, None, false, false,
        );
        let o = ops::linear::matmul(&a, &w("o", WIDTH, q_plane));
        let h = ops::elemwise::residual_add(&o, &x);
        let gate = ops::linear::matmul(&h, &w("gate", WIDTH * 2, WIDTH));
        let up = ops::linear::matmul(&h, &w("up", WIDTH * 2, WIDTH));
        let gated = ops::elemwise::mul(&ops::elemwise::silu(&gate), &up);
        let mlp = ops::linear::matmul(&gated, &w("down", WIDTH, WIDTH * 2));
        let out = ops::elemwise::residual_add(&mlp, &h);
        let logits = ops::linear::lm_head(&out, &table);
        poem::output("logits", &logits, None);
    }
}

#[test]
fn a_batched_workload_builds_zero_kernels_in_fire() {
    if !backend_cuda::device::present() {
        eprintln!("no GPU device: skipping");
        return;
    }
    let trace = trace_hybrid("batch-zero-build-gate", &BatchGateModel, Platform::Cuda);
    let dir = tempfile::tempdir().expect("scratch directory");
    let path = Weights::random(&trace, 9001).write(dir.path());
    let contract = contract_for(&trace, &path).expect("random planes fit trace");

    // Deliberately use power-of-two buckets (omitting 3, 5, 6, 7) so serving
    // multi-lane decodes and mixed steps exercise non-bucket lane counts.
    let mut budget = Budget::new(SLOTS, 128);
    budget.buckets = vec![1, 2, 4, 8, 16, 32, 64, 128];
    let mut shell = Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            pin: Some((Graphs::On, None)),
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(trace.clone(), &contract, &path, budget, 256, SLOTS)
    })
    .expect("shell loads");

    let pages: Vec<Vec<u32>> = (0..SLOTS)
        .map(|slot| {
            let per = 256 / PAGE;
            (slot * per..(slot + 1) * per).collect()
        })
        .collect();
    let word = |rows: u32| trace.facts.word(&Request::new(rows, false));

    let mut held = vec![0u32; SLOTS as usize];
    for slot in 0..SLOTS {
        shell.open(slot).expect("slot opens");
    }

    let fire = |shell: &mut Shell, lanes: &[(u32, &[u32], u32)]| -> Vec<Vec<f32>> {
        let seated: Vec<Seated<'_>> = lanes
            .iter()
            .map(|&(slot, tokens, h)| Seated {
                pages: &pages[slot as usize],
                held: Some(h),
                ..Seated::of(Lane {
                    slot,
                    word: word(tokens.len() as u32),
                    tokens,
                })
            })
            .collect();
        let want: Vec<Readout> = lanes.iter().map(|_| Readout::Last).collect();
        shell
            .fire_rows(&seated, &want)
            .expect("serving fire succeeds")
    };

    // 1. Short (including non-bucket 3/5/6/7), medium, and batched prefills.
    let p_2: Vec<u32> = vec![1, 2];
    let p_3: Vec<u32> = vec![3, 4, 5];
    let p_5: Vec<u32> = vec![6, 7, 8, 9, 10];
    let p_6: Vec<u32> = vec![11, 12, 13, 14, 15, 16];
    let p_7: Vec<u32> = vec![17, 18, 19, 20, 21, 22, 23];
    let p_med: Vec<u32> = (0..19).map(|i| (i * 5 + 3) % VOCAB).collect();
    let p_long: Vec<u32> = (0..41).map(|i| (i * 7 + 11) % VOCAB).collect();

    fire(&mut shell, &[(0, &p_2, 0)]);
    held[0] += p_2.len() as u32;

    // Non-bucket prefill-side row counts (3, 5, 6, 7) inside mixed fires
    // alongside continuing decode lanes.
    let tok = [5u32];
    for (slot, prompt) in [(1u32, &p_3), (2, &p_5), (3, &p_6), (4, &p_7)] {
        let mut mixed: Vec<(u32, &[u32], u32)> =
            (0..slot).map(|d| (d, &tok[..], held[d as usize])).collect();
        mixed.push((slot, prompt, 0));
        fire(&mut shell, &mixed);
        for d in 0..slot {
            held[d as usize] += 1;
        }
        held[slot as usize] += prompt.len() as u32;
    }

    // 2. Mixed fire: 4 continuing decode lanes + 4 fresh prefill lanes
    //    (exact fresh=4, continuing=4 split covering multi-lane prefill x
    //    multi-lane decode near top bucket).
    fire(
        &mut shell,
        &[
            (0, &tok, held[0]),
            (1, &tok, held[1]),
            (2, &tok, held[2]),
            (3, &tok, held[3]),
            (5, &p_med, 0),
            (6, &p_med, 0),
            (7, &p_med, 0),
            (8, &p_med, 0),
        ],
    );
    for h in held.iter_mut().take(4) {
        *h += 1;
    }
    for h in held.iter_mut().skip(5).take(4) {
        *h += p_med.len() as u32;
    }

    // 3. Mixed fire: 5 continuing decode lanes + 1 fresh prefill lane (re-prefill slot 9).
    fire(
        &mut shell,
        &[
            (0, &tok, held[0]),
            (1, &tok, held[1]),
            (2, &tok, held[2]),
            (3, &tok, held[3]),
            (4, &tok, held[4]),
            (9, &p_med, 0),
        ],
    );
    for h in held.iter_mut().take(5) {
        *h += 1;
    }
    held[9] += p_med.len() as u32;

    // Reset slots 6..=9 to exercise fresh=2 continuing=6 and fresh=1 continuing=7/9.
    for slot in 6..SLOTS {
        shell.open(slot).expect("slot reopens");
        held[slot as usize] = 0;
    }

    // 4. Mixed fire: 6 continuing decode lanes + 2 fresh prefill lanes
    //    (exact fresh=2, continuing=6 split where decode-side window.rows == 6).
    fire(
        &mut shell,
        &[
            (0, &tok, held[0]),
            (1, &tok, held[1]),
            (2, &tok, held[2]),
            (3, &tok, held[3]),
            (4, &tok, held[4]),
            (5, &tok, held[5]),
            (6, &p_med, 0),
            (7, &p_long, 0),
        ],
    );
    for h in held.iter_mut().take(6) {
        *h += 1;
    }
    held[6] += p_med.len() as u32;
    held[7] += p_long.len() as u32;

    // 5. Mixed fires: 7 continuing + 1 fresh, then 9 continuing + 1 fresh
    //    (covers both ROCm skinny 1..=8 and CUDA rows_skeleton / ROCm skinnyt 1..=16).
    fire(
        &mut shell,
        &[
            (0, &tok, held[0]),
            (1, &tok, held[1]),
            (2, &tok, held[2]),
            (3, &tok, held[3]),
            (4, &tok, held[4]),
            (5, &tok, held[5]),
            (6, &tok, held[6]),
            (8, &p_med, 0),
        ],
    );
    for h in held.iter_mut().take(7) {
        *h += 1;
    }
    held[8] += p_med.len() as u32;

    fire(
        &mut shell,
        &[
            (0, &tok, held[0]),
            (1, &tok, held[1]),
            (2, &tok, held[2]),
            (3, &tok, held[3]),
            (4, &tok, held[4]),
            (5, &tok, held[5]),
            (6, &tok, held[6]),
            (7, &tok, held[7]),
            (8, &tok, held[8]),
            (9, &p_5, 0),
        ],
    );
    for h in held.iter_mut().take(9) {
        *h += 1;
    }
    held[9] += p_5.len() as u32;

    // 5. Batched decode across EVERY lane count 1..=10 (including 3, 5, 6, 7, 9, 10),
    //    spanning multiple rounds so KV lengths grow across page boundaries.
    for round in 0..3u32 {
        for n_lanes in 1..=SLOTS {
            let batch: Vec<(u32, &[u32], u32)> = (0..n_lanes)
                .map(|slot| (slot, &tok[..], held[slot as usize]))
                .collect();
            let out = fire(&mut shell, &batch);
            assert_eq!(
                out.len(),
                n_lanes as usize,
                "round {round} n_lanes {n_lanes}"
            );
            for slot in 0..n_lanes {
                held[slot as usize] += 1;
            }
        }
    }

    assert_eq!(
        shell.tallied(Tally::Compiled),
        0,
        "serving batch workload must compile 0 bodies/kernels (got {})",
        shell.tallied(Tally::Compiled)
    );
    assert_eq!(
        shell.tallied(Tally::BuiltInFire),
        0,
        "serving batch workload must build 0 unresolved kernel instantiations (got {})",
        shell.tallied(Tally::BuiltInFire)
    );
    assert_eq!(
        shell.tallied(Tally::Unrecorded),
        0,
        "serving batch workload must walk 0 unrecorded fires (got {})",
        shell.tallied(Tally::Unrecorded)
    );
}
