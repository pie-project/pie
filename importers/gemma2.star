# How a release of the Gemma 2 family is read onto the program
# `models/gemma2.poem` makes: Hugging Face `Gemma2ForCausalLM`
# (`model.embed_tokens.weight`, `model.layers.{l}.*`, `model.norm.weight`).
# Each weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/codec.star", "read_tensor")

def read_hf(b, s):
    read = lambda w, name: read_tensor(b, w, name)
    read(s.embed, "model.embed_tokens.weight")
    read(s.final_norm.w, "model.norm.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read(w.attn_norm.w, n("input_layernorm.weight"))
        read(w.post_attn_norm.w, n("post_attention_layernorm.weight"))
        read(w.pre_ffw_norm.w, n("pre_feedforward_layernorm.weight"))
        read(w.post_ffw_norm.w, n("post_feedforward_layernorm.weight"))
        read(w.attn.q, n("self_attn.q_proj.weight"))
        read(w.attn.k, n("self_attn.k_proj.weight"))
        read(w.attn.v, n("self_attn.v_proj.weight"))
        read(w.attn.o, n("self_attn.o_proj.weight"))
        read(w.mlp.gate, n("mlp.gate_proj.weight"))
        read(w.mlp.up, n("mlp.up_proj.weight"))
        read(w.mlp.down, n("mlp.down_proj.weight"))

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("model.embed_tokens.weight") and
                has("model.layers.0.pre_feedforward_layernorm.weight") and
                not has("model.layers.0.self_attn.q_norm.weight")
            ),
            extra = read_hf,
        ),
    ]
