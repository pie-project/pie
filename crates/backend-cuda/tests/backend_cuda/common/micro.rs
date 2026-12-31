//! One attention layer over its tokens' embeddings, its logits over every
//! row: what a test of the engine's own work, no op's, serves.

use std::path::Path;

use backend_cuda::{Boot, Graphs, Knobs, Shell};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Value, Weight, ops};
use poem_compiler::Budget;
use poem_ir::Trace;

pub const VOCAB: u32 = 64;
pub const WIDTH: u64 = 128;
pub const HEAD_DIM: u32 = 64;
pub const HEADS: u32 = 2;
pub const KV_ROW: &str = "kv";
pub const PAGE: u32 = 16;
/// The tokens a slot holds, where a test states no other.
pub const CONTEXT: u32 = 256;

/// The layer, its attention taking a lane's mask where `masks`.
pub struct Layer {
    pub masks: bool,
}

/// The kv row of `heads` of `head_dim`.
pub fn kv(spec: &mut StateRows, heads: u32, head_dim: u32) {
    let plane = u64::from(heads * head_dim);
    spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], head_dim);
}

pub fn w(name: &str, out: u64, inner: u64) -> Weight {
    Weight::sym(name, [out, inner], Dtype::Bf16)
}

/// `x`'s queries, its keys and values appended to the kv row.
pub fn projected(inputs: &Input, x: &Value, plane: u32) -> Value {
    let plane = u64::from(plane);
    let q = ops::linear::matmul(x, &w("q", plane, WIDTH));
    let k = ops::linear::matmul(x, &w("k", plane, WIDTH));
    let v = ops::linear::matmul(x, &w("v", plane, WIDTH));
    ops::attn::kv_append(
        &k,
        Some(&v),
        inputs.kv(KV_ROW),
        &inputs.write_page(KV_ROW),
        &inputs.write_offset(KV_ROW),
    );
    q
}

/// `x` attending its lane's keys, projected back.
pub fn attended(inputs: &Input, x: &Value, masks: bool) -> Value {
    let plane = HEADS * HEAD_DIM;
    let q = projected(inputs, x, plane);
    let a = ops::attn::attend(
        &q, inputs, KV_ROW, HEADS, HEADS, HEAD_DIM, 0.125, None, None, None, masks, None, None,
        false, false,
    );
    ops::linear::matmul(&a, &w("o", WIDTH, u64::from(plane)))
}

impl ForwardHybrid for Layer {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        kv(&mut spec, HEADS, HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let h = attended(&inputs, &x, self.masks);
        poem::output("logits", &ops::linear::lm_head(&h, &table), None);
    }
}

pub fn trace(name: &str) -> Trace {
    poem::trace_hybrid(name, &Layer { masks: false }, Platform::Cuda)
}

pub fn masked_trace(name: &str) -> Trace {
    poem::trace_hybrid(name, &Layer { masks: true }, Platform::Cuda)
}

/// `trace` from `path` for fires of `(lanes, tokens)` over `slots` slots of
/// `context` tokens, every slot open.
pub fn load(
    trace: &Trace,
    path: &Path,
    (lanes, tokens): (u32, u32),
    context: u32,
    slots: u32,
    knobs: Knobs,
) -> Shell {
    let contract = super::contract_of(path, trace);
    let budget = Budget::new(lanes, tokens);
    let mut shell = Shell::load(Boot {
        knobs,
        ..super::boot(trace.clone(), &contract, path, budget, context, slots)
    })
    .expect("the layer loads");
    for slot in 0..slots {
        shell.open(slot).expect("a slot opens");
    }
    shell
}

/// The knobs of a load whose fires `graphs` says how to run.
pub fn pinned(graphs: Graphs) -> Knobs {
    Knobs {
        pin: Some((graphs, None)),
        ..Knobs::default()
    }
}
