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
        plan = ops.attn.plan(inputs, c.q_heads, c.kv_heads, c.head_dim, None)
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
fn attend_is_the_dispatch_a_model_wrote_by_hand() {
    for id in ["llama31-8b", "llama33-70b-mini-l4"] {
        for (w, kv) in [(Dtype::Bf16, Dtype::Bf16), (Dtype::Bf16, Dtype::E4m3)] {
            let stock = trace_of(id, w, kv, Platform::Cuda);
            let by_hand = replacing(id, "model", BY_HAND)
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
