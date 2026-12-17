# How a release of GLM-4.5, 4.6 or 4.7 is read onto the program
# `models/glm4.poem` makes: Transformers' safetensors under `model.`, each
# expert apart: as released (bf16), as Z.ai releases it in FP8 (a scale a
# row, dequantized as read) or as NVIDIA's ModelOpt exports it in NVFP4. The
# draft layer stored after the last is not read. Each weight is read under
# its canonical name, the path of its field in the model's state.

load("./lib/codec.star", "read_bank", "read_weight")

def read(b, s):
    """A Transformers checkpoint under `model.`: each expert apart, a dense
    layer's MLP `mlp.`, a routed one's router, score bias and shared expert
    beside its banks. A leg stored quantized where its weight is not is
    dequantized as it is read."""
    w = lambda leaf, name: read_weight(b, leaf, name, quantized = "widen")
    w(s.embed, "model.embed_tokens.weight")
    w(s.final_norm.w, "model.norm.weight")
    w(s.head, "lm_head.weight")
    for l, layer in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        a = layer.attn
        w(layer.attn_norm.w, n("input_layernorm.weight"))
        for p, name in [(a.q, "q_proj"), (a.k, "k_proj"), (a.v, "v_proj")]:
            w(p.w, n("self_attn.{}.weight".format(name)))
            w(p.bias, n("self_attn.{}.bias".format(name)))
        w(a.o, n("self_attn.o_proj.weight"))
        if hasattr(a, "q_norm"):
            w(a.q_norm.w, n("self_attn.q_norm.weight"))
            w(a.k_norm.w, n("self_attn.k_norm.weight"))
        w(layer.mlp_norm.w, n("post_attention_layernorm.weight"))
        f = layer.mlp
        if not hasattr(f, "router"):
            w(f.gate, n("mlp.gate_proj.weight"))
            w(f.up, n("mlp.up_proj.weight"))
            w(f.down, n("mlp.down_proj.weight"))
            continue
        w(f.router, n("mlp.gate.weight"))
        w(f.bias, n("mlp.gate.e_score_correction_bias"))
        w(f.shared.gate, n("mlp.shared_experts.gate_proj.weight"))
        w(f.shared.up, n("mlp.shared_experts.up_proj.weight"))
        w(f.shared.down, n("mlp.shared_experts.down_proj.weight"))
        e = lambda i, leg: n("mlp.experts.{}.{}.weight".format(i, leg))
        count = f.gate.shape[0]
        for bank, leg in [(f.gate, "gate_proj"), (f.up, "up_proj"), (f.down, "down_proj")]:
            read_bank(b, bank, [[e(i, leg)] for i in range(count)])

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    last = "model.layers.{}.mlp.gate.e_score_correction_bias".format(len(s.layers) - 1)
    return [checkpoint(
        "hf",
        recognizes = lambda ckpt: has("model.layers.0.self_attn.q_proj.bias") and has(last),
        extra = read,
    )]
