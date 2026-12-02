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
const SLOTS: u32 = 8;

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

    // 1. Short, medium, and batched prefills (exercises cta_tile_q = 16/64/128).
    let p_short: Vec<u32> = vec![1, 2];
    let p_med: Vec<u32> = (0..19).map(|i| (i * 5 + 3) % VOCAB).collect();
    let p_long: Vec<u32> = (0..41).map(|i| (i * 7 + 11) % VOCAB).collect();

    fire(&mut shell, &[(0, &p_short, 0)]);
    held[0] += p_short.len() as u32;

    fire(&mut shell, &[(1, &p_med, 0), (2, &p_long, 0)]);
    held[1] += p_med.len() as u32;
    held[2] += p_long.len() as u32;

    // 2. Mixed steps with 1, 2, 3 decode lanes alongside a short & medium prefill.
    let tok = [5u32];
    fire(&mut shell, &[(0, &tok, held[0]), (3, &p_short, 0)]);
    held[0] += 1;
    held[3] += p_short.len() as u32;

    fire(
        &mut shell,
        &[
            (0, &tok, held[0]),
            (1, &tok, held[1]),
            (2, &tok, held[2]),
            (4, &p_med, 0),
        ],
    );
    for h in held.iter_mut().take(3) {
        *h += 1;
    }
    held[4] += p_med.len() as u32;

    // 3. Mixed step with 5 decode lanes + 1 prefill lane (explicitly covers
    //    5-lane batch decode window alongside prefill).
    fire(
        &mut shell,
        &[
            (0, &tok, held[0]),
            (1, &tok, held[1]),
            (2, &tok, held[2]),
            (3, &tok, held[3]),
            (4, &tok, held[4]),
            (5, &p_med, 0),
        ],
    );
    for h in held.iter_mut().take(5) {
        *h += 1;
    }
    held[5] += p_med.len() as u32;

    // Open remaining two slots via batched prefill.
    fire(&mut shell, &[(6, &p_short, 0), (7, &p_med, 0)]);
    held[6] += p_short.len() as u32;
    held[7] += p_med.len() as u32;

    // 4. Batched decode across EVERY lane count 1..=8 (including 3, 5, 6, 7),
    //    spanning multiple decode steps so KV lengths grow across page boundaries.
    for round in 0..4u32 {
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
