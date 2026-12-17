# How a release of Qwen 3 Embedding is read onto the program `models/qwen3_embed.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "plain_decoder", "read_weight")

def read_hf(b, s, p):
    read_weight(b, s.embed, p + "embed_tokens.weight")
    read_weight(b, s.final_norm.w, p + "norm.weight")
    if s.head != None:
        read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}layers.{}.{}".format(p, l, leaf)
        read_weight(b, w.attn_norm.w, n("input_layernorm.weight"))
        read_weight(b, w.attn.q, n("self_attn.q_proj.weight"))
        read_weight(b, w.attn.k, n("self_attn.k_proj.weight"))
        read_weight(b, w.attn.v, n("self_attn.v_proj.weight"))
        read_weight(b, w.attn.o, n("self_attn.o_proj.weight"))
        read_weight(b, w.attn.q_norm.w, n("self_attn.q_norm.weight"))
        read_weight(b, w.attn.k_norm.w, n("self_attn.k_norm.weight"))
        read_weight(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, w.mlp.gate, n("mlp.gate_proj.weight"))
        read_weight(b, w.mlp.up, n("mlp.up_proj.weight"))
        read_weight(b, w.mlp.down, n("mlp.down_proj.weight"))

def checkpoints(b, s, m):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("embed_tokens.weight") and has("layers.0.self_attn.q_norm.weight"),
            extra = lambda b, s: read_hf(b, s, ""),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: plain_decoder(normed = True),
            extra = lambda b, s: read_hf(b, s, "model."),
        ),
    ]
