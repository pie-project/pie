# How a release of the Phi-4 family is read onto the program `models/phi4.poem`
# makes: Transformers' Phi3ForCausalLM safetensors, which store each layer's
# `qkv_proj` and `gate_up_proj` fused. Each weight is read under its canonical
# name, the path of its field in the model's state.

load("./lib/codec.star", "read_fused", "read_weight")

def read_hf(b, s):
    """Transformers' Phi3ForCausalLM, under `model.`: each layer's
    `qkv_proj` and `gate_up_proj` fused."""
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_weight(b, s.final_norm.w, "model.norm.weight")
    if s.head != None:
        read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read_weight(b, w.attn_norm.w, n("input_layernorm.weight"))
        read_weight(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_fused(b, [w.attn.q, w.attn.k, w.attn.v], n("self_attn.qkv_proj.weight"))
        read_weight(b, w.attn.o, n("self_attn.o_proj.weight"))
        read_fused(b, [w.mlp.gate, w.mlp.up], n("mlp.gate_up_proj.weight"))
        read_weight(b, w.mlp.down, n("mlp.down_proj.weight"))

def checkpoints(b, s, m):
    """The formats a Phi-4 release is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("model.embed_tokens.weight")
                and has("model.layers.0.self_attn.qkv_proj.weight")
                and has("model.layers.0.mlp.gate_up_proj.weight")
            ),
            extra = read_hf,
        ),
    ]
