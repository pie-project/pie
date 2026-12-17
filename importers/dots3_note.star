# How a release of Dots3 NOTE is read onto the program
# `models/dots3_note.poem` makes. Each weight is read under its canonical
# name, the path of its field in the model's state.

load("./lib/codec.star", "read_expr", "read_weight")

# How a Dots3 NOTE checkpoint is laid out: Transformers' names, each
# expert's projections a tensor of their own. The q and kv latents' rescale
# (`apply_mla_qkv_lora_rescale`) is folded into their norms.

def read_attention(b, a, c, cfg, at):
    q_a_scale = sqrt(c.hidden / cfg.q_lora_rank)
    kv_a_scale = sqrt(c.hidden / cfg.kv_lora_rank)
    q_a_norm = at("self_attn.q_a_layernorm.weight")
    kv_a_norm = at("self_attn.kv_a_layernorm.weight")
    read_weight(b, a.q_a_proj, at("self_attn.q_a_proj.weight"))
    read_expr(b, a.q_a_norm.w, q_a_norm, lambda: src(q_a_norm).scale(q_a_scale))
    read_weight(b, a.q_b_proj, at("self_attn.q_b_proj.weight"))
    read_weight(b, a.kv_a_proj, at("self_attn.kv_a_proj_with_mqa.weight"))
    read_expr(b, a.kv_a_norm.w, kv_a_norm, lambda: src(kv_a_norm).scale(kv_a_scale))
    read_weight(b, a.k_pe_norm.w, at("self_attn.k_rope_only_layernorm.weight"))
    read_weight(b, a.kv_b_proj, at("self_attn.kv_b_proj.weight"))
    read_weight(b, a.gate, at("self_attn.g_proj.weight"))
    read_weight(b, a.o_proj, at("self_attn.o_proj.weight"))
    ix = a.indexer
    if ix == None:
        return
    read_weight(b, ix.q_proj, at("self_attn.indexer.wq_b.weight"))
    read_weight(b, ix.k_proj, at("self_attn.indexer.wk.weight"))
    read_weight(b, ix.weights_proj, at("self_attn.indexer.weights_proj.weight"))
    read_weight(b, ix.k_norm.w, at("self_attn.indexer.k_norm.weight"))
    read_weight(b, ix.k_norm.bias, at("self_attn.indexer.k_norm.bias"))

def read_bank(b, w, leaf, proj):
    """The routed bank `w` from each expert's `proj`, stacked."""
    names = [leaf(e, proj) for e in range(w.shape[0])]

    def stacked():
        held = stored(names[0])
        return concat(0, [src(n).transmute([1] + w.shape[1:], held) for n in names])

    read_expr(b, w, names, stacked)

def read_hf(b, s, c):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_weight(b, s.final_norm.w, "model.norm.weight")
    read_weight(b, s.head, "lm_head.weight")
    for l, layer in enumerate(s.layers):
        at = lambda tail: "model.layers.{}.{}".format(l, tail)
        cfg = c.full if l in c.full_layers else c.sliding
        read_weight(b, layer.attn_norm.w, at("input_layernorm.weight"))
        read_weight(b, layer.mlp_norm.w, at("post_attention_layernorm.weight"))
        read_attention(b, layer.attn, c, cfg, at)
        f = layer.mlp
        if not hasattr(f, "router"):
            read_weight(b, f.gate, at("mlp.gate_proj.weight"))
            read_weight(b, f.up, at("mlp.up_proj.weight"))
            read_weight(b, f.down, at("mlp.down_proj.weight"))
            continue
        read_weight(b, f.router, at("mlp.gate.weight"))
        read_weight(b, f.bias, at("mlp.gate.e_score_correction_bias"))
        leaf = lambda e, proj: at("mlp.experts.{}.{}.weight".format(e, proj))
        for w, proj in [(f.gate, "gate_proj"), (f.up, "up_proj"), (f.down, "down_proj")]:
            read_bank(b, w, leaf, proj)
        read_weight(b, f.shared.gate, at("mlp.shared_experts.gate_proj.weight"))
        read_weight(b, f.shared.up, at("mlp.shared_experts.up_proj.weight"))
        read_weight(b, f.shared.down, at("mlp.shared_experts.down_proj.weight"))

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            # Its latent attention's rope-only key norm is its own.
            recognizes = lambda ckpt: has("model.layers.0.self_attn.k_rope_only_layernorm.weight"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
