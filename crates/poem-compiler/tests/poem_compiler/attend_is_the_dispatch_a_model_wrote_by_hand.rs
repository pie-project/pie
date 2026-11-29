//! `ops.attn.attend` records what a model's hand-written dispatch did: the
//! same plans over the same lanes, the same kernels on the same rows. A
//! model that calls it traces to the same computation.

use poem_compiler::catalog::{one_rank, replacing, trace_of};
use poem_ir::{Dtype, Platform, canon};

/// Llama 3's forward as it was written before `attend`: its plans made up
/// front, its kinds of lane told apart by hand.
const BY_HAND: &str = r#"
load("//lib/elemwise.poem", "residual_add")
load("//lib/mlp.poem", "gating", "glu")
load("//lib/norm.poem", "rmsnorm")

def forward(m, inputs):
    plan = ops.attn.plan(inputs, m.q_heads, m.kv_heads, m.head_dim, None)
    mask = inputs.mask()
    positions = inputs.positions()
    scaling = rope_scaling({
        "rope_type": "llama3",
        "factor": m.rope.factor,
        "low_freq_factor": m.rope.low_freq_factor,
        "high_freq_factor": m.rope.high_freq_factor,
        "original_max_position_embeddings": m.rope.original_max_position,
    })
    y = ops.gather.embed(inputs.tokens(), m.embed, m.vocab)
    routes = inputs.adapter_routes()

    def block(l, w, y):
        x = rmsnorm(y, w.attn_norm, m.eps)
        o = attention_by_hand(x, inputs, m, plan, mask, positions, scaling, w)
        adapted = fact.has(fact.Adapter)
        o = ops.linear.lora_correct(x.on(adapted), w.lora_a, w.lora_b, routes, o.on(adapted))
        y = residual_add(o, y)
        x = rmsnorm(y, w.mlp_norm, m.eps)
        f = ops.linear.matmul(glu(ops.linear.matmul(x, w.mlp.gate), gating.swiglu(), up = ops.linear.matmul(x, w.mlp.up)), w.mlp.down)
        return residual_add(f, y)

    y = inputs.fold_layers(m.layers, y, block)
    x = rmsnorm(y, m.final_norm, m.eps)
    x = ops.gather.gather_rows(x, inputs.readout_rows())
    logits = ops.linear.lm_head(x, m.head)
    draft_self(logits)
    output("logits", logits)

def attention_by_hand(x, inputs, m, plan, mask, positions, scaling, w):
    a = w.attn
    pages = inputs.kv(a.kv)
    d = m.head_dim
    q, k, v = ops.linear.matmul(x, a.q), ops.linear.matmul(x, a.k), ops.linear.matmul(x, a.v)
    q, k = ops.elemwise.rope(q, positions, d, m.theta, rotary.full(), k = k, scaling = scaling)
    ops.attn.kv_append(k, v, pages, inputs.write_page(a.kv), inputs.write_offset(a.kv))

    o = ops.attn.paged(q, plan, pages, None, d, m.kv_heads, m.sm_scale, mask = mask)
    ops.attn.capture_scores(q, inputs, a.kv, m.q_heads, m.kv_heads, d, m.sm_scale, observe = 32)
    return ops.linear.matmul(o, a.o)
"#;

#[test]
fn attend_is_the_dispatch_a_model_wrote_by_hand() {
    for id in ["llama31-8b", "llama33-70b-mini-l4"] {
        for (w, kv) in [(Dtype::Bf16, Dtype::Bf16), (Dtype::Bf16, Dtype::E4m3)] {
            let stock = trace_of(id, w, kv, Platform::Cuda);
            let by_hand = replacing(id, "forward", BY_HAND)
                .unwrap_or_else(|why| panic!("{why}"))
                .trace(id, &one_rank(w, kv), id, Platform::Cuda)
                .unwrap_or_else(|why| panic!("{id}: {why:#}"));
            assert_eq!(
                canon::difference(&by_hand, &stock),
                None,
                "{id} at {w:?}/{kv:?}"
            );
        }
    }
}
