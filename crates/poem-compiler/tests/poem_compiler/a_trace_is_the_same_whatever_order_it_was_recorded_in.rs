//! `poem_ir::canon` names a trace's values by what defines them, so a forward
//! that records the same ops in another order is the same trace, and one that
//! computes something else is not.

use poem_compiler::catalog::{one_rank, replacing, trace_of};
use poem_ir::{Dtype, Platform, canon};

const ID: &str = "llama31-8b";

fn traced(forward: &str) -> poem_ir::Trace {
    replacing(ID, "forward", forward)
        .unwrap_or_else(|why| panic!("{why}"))
        .trace(ID, &one_rank(Dtype::Bf16, Dtype::Bf16), ID, Platform::Cuda)
        .unwrap_or_else(|why| panic!("{why:#}"))
}

/// Llama 3's forward with its dispatch written by hand, its attention plans
/// made after the embedding rather than before it.
const PLANS_LATER: &str = r#"
load("//lib/elemwise.poem", "residual_add")
load("//lib/mlp.poem", "gating", "glu")
load("//lib/norm.poem", "rmsnorm")

def forward(m, inputs):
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
    plan = ops.attn.plan(inputs, m.q_heads, m.kv_heads, m.head_dim, None)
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
fn a_trace_is_the_same_whatever_order_it_was_recorded_in() {
    let stock = trace_of(ID, Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
    assert_eq!(canon::difference(&stock, &stock), None, "a trace is itself");

    let later = traced(PLANS_LATER);
    assert_ne!(
        stock.nodes, later.nodes,
        "the plans were recorded elsewhere"
    );
    assert_eq!(
        canon::difference(&stock, &later),
        None,
        "and it is the same trace"
    );

    // The final norm at another epsilon is another computation.
    let unlike = traced(&PLANS_LATER.replace(
        "x = rmsnorm(y, m.final_norm, m.eps)",
        "x = rmsnorm(y, m.final_norm, m.eps * 2.0)",
    ));
    let why = canon::difference(&stock, &unlike).expect("a changed op is a changed trace");
    assert!(
        why.contains("nodes"),
        "named by the node that differs: {why}"
    );
}
