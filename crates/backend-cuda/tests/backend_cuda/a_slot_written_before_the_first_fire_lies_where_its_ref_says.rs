#![cfg(feature = "device")]
//! A snapshot written back before the load's first fire lies in the slots its
//! refs name, where the fires after it read them.

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::{Boot, Graphs, Shell};
use engine::chunk::{SlotKind, SlotRole};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops};
use poem_compiler::Budget;

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 2;
const KV_ROW: &str = "kv";
const LANES: u32 = 4;

struct Micro;

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", plane, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", plane, WIDTH));
        ops::attn::kv_append(
            &k,
            Some(&v),
            inputs.kv(KV_ROW),
            &inputs.write_page(KV_ROW),
            &inputs.write_offset(KV_ROW),
        );
        let a = ops::attn::attend(
            &q, &inputs, KV_ROW, HEADS, HEADS, HEAD_DIM, 0.125, None, None, None, false, None,
            None, false, false,
        );
        let h = ops::linear::matmul(&a, &w("o", WIDTH, plane));
        let logits = ops::linear::lm_head(&h, &table);
        poem::output("logits", &logits, None);
    }
}

#[test]
fn a_slot_written_before_the_first_fire_lies_where_its_ref_says() {
    if !crate::common::require_device() {
        return;
    }
    let trace = poem::trace_hybrid("slots-by-ref", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4252).write(dir.path());
    let contract = contract_for(&trace, &path).expect("the random planes fit the trace");
    let mut shell = Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            pin: Some((Graphs::Off, None)),
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &path, Budget::new(LANES, 64), 64, LANES)
    })
    .expect("the shell loads");
    let facts = shell.chunk_facts().expect("the chunk facts");
    shell
        .commit_segments(facts.segments.committed.max(1))
        .expect("the first segment commits");
    let list = (facts.shapes.iter())
        .find(|shape| shape.role == SlotRole::State && matches!(shape.kind, SlotKind::List { .. }))
        .expect("the load pages its kv");
    // Two slots of the third chunk, then one of the second: no order the
    // engine would seat them in.
    let per = list.slots_per_chunk;
    let slots = [2 * per + per - 1, 2 * per, per].map(|slot| (list.id, slot));
    let bytes: Vec<Vec<u8>> = (1u8..=3)
        .map(|fill| {
            (0..list.slot_bytes)
                .map(|at| fill.wrapping_mul(31) ^ (at % 251) as u8)
                .collect()
        })
        .collect();
    shell.write_slots(&slots, &bytes).expect("the slots write");
    // As the first fire that names refs does.
    shell.take_refs();
    let read = shell.read_slots(&slots).expect("the slots read");
    assert!(read == bytes, "each slot holds what was written by its ref");

    let short = [vec![0u8; 16]];
    assert!(shell.write_slots(&slots[..1], &short).is_err());
    assert!(shell.write_slots(&slots, &bytes[..2]).is_err());
    let read = shell.read_slots(&slots).expect("the slots read");
    assert!(read == bytes, "a refused write writes nothing");
}
