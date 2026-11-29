//! `poem_ir::canon` names a trace's values by what defines them, so a forward
//! that records the same ops in another order is the same trace, and one that
//! computes something else is not.

use poem_compiler::catalog::{one_rank, replacing, trace_of};
use poem_ir::{Dtype, Platform, canon};

const ID: &str = "llama31-8b";

fn traced(replacement: &str) -> poem_ir::Trace {
    replacing(ID, "model", replacement)
        .unwrap_or_else(|why| panic!("{why}"))
        .trace(ID, &one_rank(Dtype::Bf16, Dtype::Bf16), ID, Platform::Cuda)
        .unwrap_or_else(|why| panic!("{why:#}"))
}

/// Llama 3's forward with its dispatch written by hand, its attention plans
/// made after the embedding rather than before it.
const PLANS_LATER: &str = r#"
load("//lib/elemwise.poem", "residual_add")
load("//lib/mlp.poem", "gating", "glu")
load("//lib/norm.poem", _rmsnorm = "rmsnorm")

def model(c, deploy):
    base = whole_model(c, deploy)
    sm_scale = f32(1.0 / f32(sqrt(c.head_dim)))

    def attention_by_hand(x, inputs, plan, mask, positions, scaling, w):
        a = w.attn
        pages = inputs.kv(a.kv)
        d = c.head_dim
        q, k, v = ops.linear.matmul(x, a.q), ops.linear.matmul(x, a.k), ops.linear.matmul(x, a.v)
        q, k = ops.elemwise.rope(q, positions, d, c.theta, rotary.full(), k = k, scaling = scaling)
        ops.attn.kv_append(k, v, pages, inputs.write_page(a.kv), inputs.write_offset(a.kv))

        o = ops.attn.paged(q, plan, pages, None, d, c.kv_heads, sm_scale, mask = mask)
        ops.attn.capture_scores(q, inputs, a.kv, c.q_heads, c.kv_heads, d, sm_scale, observe = 32)
        return ops.linear.matmul(o, a.o)

    def forward(s, inputs):
        mask = inputs.mask()
        positions = inputs.positions()
        scaling = rope_scaling({
            "rope_type": "llama3",
            "factor": c.rope_factor,
            "low_freq_factor": c.rope_low_freq_factor,
            "high_freq_factor": c.rope_high_freq_factor,
            "original_max_position_embeddings": c.rope_original_max_position,
        })
        y = ops.gather.embed(inputs.tokens(), s.embed, c.vocab)
        plan = ops.attn.plan(inputs, c.q_heads, c.kv_heads, c.head_dim, None)
        routes = inputs.adapter_routes()

        def block(l, w, y):
            x = _rmsnorm(y, w.attn_norm.w, c.eps)
            o = attention_by_hand(x, inputs, plan, mask, positions, scaling, w)
            adapted = fact.has(fact.Adapter)
            o = ops.linear.lora_correct(x.on(adapted), w.lora_a, w.lora_b, routes, o.on(adapted))
            y = residual_add(o, y)
            x = _rmsnorm(y, w.mlp_norm.w, c.eps)
            f = ops.linear.matmul(glu(ops.linear.matmul(x, w.mlp.gate), gating.swiglu(), up = ops.linear.matmul(x, w.mlp.up)), w.mlp.down)
            return residual_add(f, y)

        y = inputs.fold_layers(s.layers, y, block)
        x = _rmsnorm(y, s.final_norm.w, c.eps)
        x = ops.gather.gather_rows(x, inputs.readout_rows())
        logits = ops.linear.lm_head(x, s.head)
        proposal = logits.on(fact.drafts())
        output("mtp.logits", proposal)
        output("mtp.drafts", ops.sampling.argmax([proposal, proposal, proposal, proposal]))
        draft_depth(1)
        output("logits", logits)

    return module(base, forward)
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
        "x = _rmsnorm(y, s.final_norm.w, c.eps)",
        "x = _rmsnorm(y, s.final_norm.w, c.eps * 2.0)",
    ));
    let why = canon::difference(&stock, &unlike).expect("a changed op is a changed trace");
    assert!(
        why.contains("nodes"),
        "named by the node that differs: {why}"
    );
}
