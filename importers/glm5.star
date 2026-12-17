# How a release of GLM-5 or GLM-5.3 is read onto the program
# `models/glm5.poem` makes: Transformers' names, each expert's projections a
# tensor of their own, GLM-5.3's draft head the layer after the last: bf16,
# the release's 128-square block FP8 (`*_scale_inv`), or ModelOpt's export
# (attention and shared experts bf16, the dense MLP per-tensor e4m3, the
# routed experts NVFP4). Each weight is read under its canonical name, the
# path of its field in the model's state.

load("./lib/codec.star", "bank", "dequantized", "kept", "land", "read_tensor", "read_weight")

def named(a, at):
    """`a`'s weights, each beside the name `at` gives its transformers leaf,
    in the order a checkpoint lists them."""
    out = [
        (a.q_a_proj, at("self_attn.q_a_proj.weight")),
        (a.q_a_norm.w, at("self_attn.q_a_layernorm.weight")),
        (a.q_b_proj, at("self_attn.q_b_proj.weight")),
        (a.kv_a_proj, at("self_attn.kv_a_proj_with_mqa.weight")),
        (a.kv_a_norm.w, at("self_attn.kv_a_layernorm.weight")),
        (a.kv_b_proj, at("self_attn.kv_b_proj.weight")),
        (a.o_proj, at("self_attn.o_proj.weight")),
    ]
    ix = a.indexer
    if ix != None:
        out.extend([
            (ix.q_proj, at("self_attn.indexer.wq_b.weight")),
            (ix.k_proj, at("self_attn.indexer.wk.weight")),
            (ix.weights_proj, at("self_attn.indexer.weights_proj.weight")),
            (ix.k_norm.w, at("self_attn.indexer.k_norm.weight")),
            (ix.k_norm.bias, at("self_attn.indexer.k_norm.bias")),
        ])
    return out

def read_experts(b, w, names, part = None):
    """A routed bank: as the release stores it where `w` keeps its encoding,
    else each expert dequantized to bf16 and encoded to `w`'s dtype."""
    if not b.reads_weights:
        b.reads_leaf(w, names)
        if part != None:
            b.reads_part(part, names)
        return
    if w == None:
        return
    if kept(w):
        bank(b, w, [[name] for name in names])
    else:
        land(b, w, concat(0, [dequantized(b, name).transmute([1] + w.shape[1:], raw(dtype.bf16)) for name in names]))

def read_moe(b, at, f, part = None):
    read_tensor(b, f.router, at("mlp.gate.weight"), part = part)
    if f.bias != None:
        read_tensor(b, f.bias, at("mlp.gate.e_score_correction_bias"), part = part)
    for w, leaf in [(f.gate, "gate_proj"), (f.up, "up_proj"), (f.down, "down_proj")]:
        read_experts(b, w, [at("mlp.experts.{}.{}.weight".format(e, leaf)) for e in range(w.shape[0])], part = part)
    for w, leaf in [(f.shared.gate, "gate_proj"), (f.shared.up, "up_proj"), (f.shared.down, "down_proj")]:
        read_weight(b, w, at("mlp.shared_experts.{}.weight".format(leaf)), quantized = "widen", part = part)

def read_mtp(b, s, hidden):
    """GLM-5.3's draft head, the layer after the last, as the part `mtp`:
    its fused `eh_proj` dequantized and cut in two."""
    if not hasattr(s, "mtp"):
        return
    m = s.mtp
    at = lambda tail: "model.layers.{}.{}".format(len(s.layers), tail)
    t = lambda w, name: read_tensor(b, w, at(name), part = "mtp")
    t(m.enorm.w if m != None else None, "enorm.weight")
    t(m.hnorm.w if m != None else None, "hnorm.weight")
    eh = at("eh_proj.weight")
    if not b.reads_weights:
        for w in [m.e_proj, m.h_proj] if m != None else [None]:
            b.reads_leaf(w, eh)
        b.reads_part("mtp", eh)
    elif m != None:
        whole = dequantized(b, eh)
        land(b, m.e_proj, whole.slice(1, 0, hidden))
        land(b, m.h_proj, whole.slice(1, hidden, hidden))
    t(m.attn_norm.w if m != None else None, "input_layernorm.weight")
    t(m.mlp_norm.w if m != None else None, "post_attention_layernorm.weight")
    if m == None:
        # Probed with the part cut: the names its attention and experts
        # read, as a checkpoint holding it spells them.
        return
    for w, name in named(m.attn, at):
        read_weight(b, w, name, quantized = "widen", part = "mtp")
    read_moe(b, at, m.mlp, part = "mtp")
    t(m.norm.w, "shared_head.norm.weight")

def read(b, s):
    read_tensor(b, s.embed, "model.embed_tokens.weight")
    read_tensor(b, s.final_norm.w, "model.norm.weight")
    read_tensor(b, s.head, "lm_head.weight")
    for l, layer in enumerate(s.layers):
        at = lambda tail: "model.layers.{}.{}".format(l, tail)
        read_tensor(b, layer.attn_norm.w, at("input_layernorm.weight"))
        read_tensor(b, layer.mlp_norm.w, at("post_attention_layernorm.weight"))
        for w, name in named(layer.attn, at):
            read_weight(b, w, name, quantized = "widen")
        f = layer.mlp
        if hasattr(f, "router"):
            read_moe(b, at, f)
        else:
            read_weight(b, f.gate, at("mlp.gate_proj.weight"), quantized = "widen")
            read_weight(b, f.up, at("mlp.up_proj.weight"), quantized = "widen")
            read_weight(b, f.down, at("mlp.down_proj.weight"), quantized = "widen")
    read_mtp(b, s, s.final_norm.w.shape[0])

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [checkpoint(
        "hf",
        recognizes = lambda ckpt: has("model.layers.0.self_attn.kv_a_proj_with_mqa.weight"),
        # DeepSeek-V3.2 stores the same names, and GLM-5 the same names
        # at GLM-5.3's extents: the configuration tells them, under the key
        # of Transformers 4 and that of 5.
        states = {"rope_theta": c.theta, "rope_parameters.rope_theta": c.theta},
        extra = read,
    )]
