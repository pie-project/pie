#![cfg(target_vendor = "apple")]

//! A row reads its keys between its floor and its ceiling (`attn.paged`'s
//! `floor` and `ceiling`, its last key outright): an encoder-decoder's token
//! reads the tokens past its memory, and the memory before it, both from one
//! kv.

use std::collections::HashMap;

use backend_metal::Lane;
use backend_metal::serve::Seated;
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, ops};

use super::a_picture_reads_on_to_its_ceiling::{
    HEADS, KV_ROW, VOCAB, WIDTH, apart, sm_scale, written,
};
use super::a_scattered_pool_serves_the_same_logits::{fixture_from, load_with, seeded};

/// A row's floor: this many keys behind its own.
const BEHIND: u32 = 5;
/// A row's ceiling, where its position holds it: this many keys behind its own.
const SHORT: u32 = 2;

/// One attention layer whose rows read from a floor to a ceiling behind them.
#[derive(Clone, Copy, Debug)]
struct Micro {
    head_dim: u32,
    ceiled: bool,
}

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS * self.head_dim);
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], self.head_dim);
        spec
    }

    fn forward(&self, inputs: Input) {
        use ops::elemwise::{cast, fill, ge, max, select, sub};
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let plane = u64::from(HEADS * self.head_dim);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", plane, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", plane, WIDTH));
        let pages = inputs.kv(KV_ROW);
        ops::attn::kv_append(
            &k,
            Some(&v),
            pages,
            &inputs.write_page(KV_ROW),
            &inputs.write_offset(KV_ROW),
        );
        let p = cast(&inputs.positions(), Dtype::F32);
        let zero = fill(&p, 0.0);
        let floor = cast(&max(&sub(&p, &fill(&p, BEHIND as f32)), &zero), Dtype::I32);
        let short = fill(&p, SHORT as f32);
        let ceiling = cast(
            &select(&ge(&p, &short), &sub(&p, &short), &fill(&p, -1.0)),
            Dtype::I32,
        );
        let plan = ops::attn::plan(&inputs, HEADS, HEADS, self.head_dim, None);
        let a = ops::attn::paged(
            &q,
            &plan,
            pages,
            self.head_dim,
            HEADS,
            sm_scale(self.head_dim),
            ops::attn::PagedOpts {
                causal: true,
                floor: Some(&floor),
                ceiling: self.ceiled.then_some(&ceiling),
                ..Default::default()
            },
        )
        .unwrap()
        .0;
        let h = ops::linear::matmul(&a, &w("o", WIDTH, plane));
        poem::output("logits", &ops::linear::lm_head(&h, &table), None);
    }
}

// Two lanes of a prompt and then a token a fire, at a head width stamped and
// one read within a wider: each row read out reads from its floor to its
// ceiling, or to its own key where it states none.
#[test]
fn a_row_reads_from_its_floor_to_its_ceiling() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let lanes = [(43u32, [40usize, 1, 1, 1]), (36, [33, 1, 1, 1])]
        .map(|(rows, fires)| {
            (
                (0..rows).map(|at| (at * 5 + at / 7) % VOCAB).collect(),
                fires,
            )
        })
        .map(|(tokens, fires): (Vec<u32>, _)| (tokens, fires));
    for (head_dim, ceiled) in [(64, true), (64, false), (32, true)] {
        let micro = Micro { head_dim, ceiled };
        let trace = poem::trace_hybrid("bounds-micro", &micro, Platform::Metal);
        let fixture = fixture_from(trace, "bounds-micro");
        let planes: HashMap<String, Vec<f32>> = seeded(&fixture.trace)
            .into_iter()
            .map(|(name, _, _, bytes)| (name, crate::common::bf16_floats(&bytes)))
            .collect();
        let mut shell = load_with(&fixture, 256);
        for slot in 0..lanes.len() {
            shell.open(slot as u32).expect("the slot opens");
        }
        for fire in 0..4 {
            let from = |lane: &(Vec<u32>, [usize; 4])| lane.1[..fire].iter().sum::<usize>();
            let seated: Vec<Seated<'_>> = (lanes.iter().enumerate())
                .map(|(slot, lane)| {
                    let rows = &lane.0[from(lane)..][..lane.1[fire]];
                    Seated {
                        held: Some(from(lane) as u32),
                        ..Seated::of(Lane {
                            slot: slot as u32,
                            word: (fixture.trace.facts)
                                .word(&Request::new(rows.len() as u32, false)),
                            tokens: rows,
                        })
                    }
                })
                .collect();
            let got = shell.fire_seated(&seated).expect("the fire runs");
            for (lane, got) in lanes.iter().zip(&got) {
                let held = from(lane) + lane.1[fire];
                let at = held - 1;
                let last = if ceiled { at - SHORT as usize } else { at };
                let answer = |reads: &dyn Fn(usize) -> bool| {
                    written(&planes, head_dim as usize, &lane.0, at, held, reads)
                };
                let got = &got[..VOCAB as usize];
                let off = apart(
                    got,
                    &answer(&|j| (at - BEHIND as usize..=last).contains(&j)),
                );
                let causal = apart(got, &answer(&|_| true));
                assert!(off < 0.02, "{micro:?} fire {fire}: {off} away");
                assert!(
                    causal > 0.1,
                    "{micro:?} fire {fire}: {causal} from every key"
                );
            }
        }
    }
}
