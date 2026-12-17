# How a release of InfiX-V1 is read onto the program `models/infix.poem`
# makes: each weight under its canonical name, the path of its field in
# the model's state.

load("./lib/codec.star", "read_expr", "read_weight")

# How an InfiX-V1 checkpoint is laid out: Transformers' safetensors under
# `model.`, its routed experts stacked (`moe.gate_proj`) or each expert's
# legs apart.

def read_stacked_experts(b, w, names):
    """The routed bank `w` from each expert's leg `names[e]`, stacked."""

    def stacked():
        dims = list(w.shape)
        if w.cut_axis != None:
            dims[w.cut_axis] = -1
        return concat(0, [src(k) for k in names]).transmute(dims, stored(names[0]))

    read_expr(b, w, names, stacked)

def read_hf(b, s):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_weight(b, s.final_norm.w, "model.norm.weight")
    read_weight(b, s.head, "lm_head.weight")
    probing = not b.reads_weights
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read_weight(b, w.attn_norm.w, n("input_layernorm.weight"))
        read_weight(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        a = w.attn
        read_weight(b, a.q, n("self_attn.q_proj.weight"))
        read_weight(b, a.k, n("self_attn.k_proj.weight"))
        read_weight(b, a.v, n("self_attn.v_proj.weight"))
        read_weight(b, a.o, n("self_attn.o_proj.weight"))
        read_weight(b, a.q_norm.w, n("self_attn.q_norm.weight"))
        read_weight(b, a.k_norm.w, n("self_attn.k_norm.weight"))
        read_weight(b, a.sinks, n("self_attn.softmax_offset"))
        f = w.mlp
        if not hasattr(f, "router"):
            read_weight(b, f.gate, n("mlp.gate_proj.weight"))
            read_weight(b, f.up, n("mlp.up_proj.weight"))
            read_weight(b, f.down, n("mlp.down_proj.weight"))
            continue
        read_weight(b, f.router, n("moe.gate.weight"))
        read_weight(b, f.bias, n("moe.router_bias"))
        # While probed, both: the checkpoint holds one.
        stacked = has(n("moe.gate_proj.weight"))
        if probing or stacked:
            read_weight(b, f.gate, n("moe.gate_proj.weight"))
            read_weight(b, f.up, n("moe.up_proj.weight"))
            read_weight(b, f.down, n("moe.down_proj.weight"))
        if probing or not stacked:
            count = f.gate.shape[0]
            e = lambda leaf: [n("mlp.experts.{}.{}.weight".format(i, leaf)) for i in range(count)]
            read_stacked_experts(b, f.gate, e("gate_proj"))
            read_stacked_experts(b, f.up, e("up_proj"))
            read_stacked_experts(b, f.down, e("down_proj"))
        read_weight(b, f.shared.gate, n("share_expert.gate_proj.weight"))
        read_weight(b, f.shared.up, n("share_expert.up_proj.weight"))
        read_weight(b, f.shared.down, n("share_expert.down_proj.weight"))

def checkpoints(b, s, m):
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.embed_tokens.weight") and has("model.layers.0.self_attn.softmax_offset"),
            extra = read_hf,
        ),
    ]
