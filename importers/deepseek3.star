# How a release of DeepSeek-V3, R1 or V3.2 is read onto the program
# `models/deepseek3.poem` makes: Hugging Face safetensors under `model.`,
# 128-square block FP8 beside `*_scale_inv`, or bf16, each expert its own
# tensors. Each weight is read under its canonical name, the path of its
# field in the model's state.

load("./lib/codec.star", "bank", "dequantized", "kept", "land", "read_tensor", "read_weight")

def read_experts(b, w, names):
    """A routed bank: as the release stores it where `w` keeps its encoding,
    else each expert dequantized to bf16 and encoded to `w`'s dtype."""
    if not b.reads_weights:
        b.reads_leaf(w, names)
        return
    if kept(w):
        bank(b, w, [[name] for name in names])
    else:
        land(b, w, concat(0, [dequantized(b, name).transmute([1] + w.shape[1:], raw(dtype.bf16)) for name in names]))

def read(b, s):
    w = lambda leaf, name: read_weight(b, leaf, name, quantized = "widen")
    read_tensor(b, s.embed, "model.embed_tokens.weight")
    read_tensor(b, s.final_norm.w, "model.norm.weight")
    read_tensor(b, s.head, "lm_head.weight")
    for l, layer in enumerate(s.layers):
        at = lambda tail: "model.layers.{}.{}".format(l, tail)
        read_tensor(b, layer.attn_norm.w, at("input_layernorm.weight"))
        read_tensor(b, layer.mlp_norm.w, at("post_attention_layernorm.weight"))
        a = layer.attn
        pairs = [
            (a.q_a_proj, "self_attn.q_a_proj.weight"),
            (a.q_a_norm.w, "self_attn.q_a_layernorm.weight"),
            (a.q_b_proj, "self_attn.q_b_proj.weight"),
            (a.kv_a_proj, "self_attn.kv_a_proj_with_mqa.weight"),
            (a.kv_a_norm.w, "self_attn.kv_a_layernorm.weight"),
            (a.kv_b_proj, "self_attn.kv_b_proj.weight"),
            (a.o_proj, "self_attn.o_proj.weight"),
        ]
        ix = a.indexer
        if ix != None:
            pairs += [
                (ix.q_proj, "self_attn.indexer.wq_b.weight"),
                (ix.k_proj, "self_attn.indexer.wk.weight"),
                (ix.weights_proj, "self_attn.indexer.weights_proj.weight"),
                (ix.k_norm.w, "self_attn.indexer.k_norm.weight"),
                (ix.k_norm.bias, "self_attn.indexer.k_norm.bias"),
            ]
        for leaf, name in pairs:
            w(leaf, at(name))
        f = layer.mlp
        if not hasattr(f, "router"):
            w(f.gate, at("mlp.gate_proj.weight"))
            w(f.up, at("mlp.up_proj.weight"))
            w(f.down, at("mlp.down_proj.weight"))
            continue
        read_tensor(b, f.router, at("mlp.gate.weight"))
        read_tensor(b, f.bias, at("mlp.gate.e_score_correction_bias"))
        for bk, leaf in [(f.gate, "gate_proj"), (f.up, "up_proj"), (f.down, "down_proj")]:
            read_experts(b, bk, [at("mlp.experts.{}.{}.weight".format(e, leaf)) for e in range(bk.shape[0])])
        w(f.shared.gate, at("mlp.shared_experts.gate_proj.weight"))
        w(f.shared.up, at("mlp.shared_experts.up_proj.weight"))
        w(f.shared.down, at("mlp.shared_experts.down_proj.weight"))

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [checkpoint(
        "hf",
        recognizes = lambda ckpt: has("model.embed_tokens.weight") and has("model.layers.0.self_attn.kv_a_proj_with_mqa.weight"),
        # GLM-5 stores the same names: its configuration tells it, under the
        # key of Transformers 4 and that of 5.
        states = {"rope_theta": c.theta, "rope_parameters.rope_theta": c.theta},
        extra = read,
    )]
