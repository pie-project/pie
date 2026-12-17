# How a release of the Qwen 2.5 family is read onto the program
# `models/qwen25.poem` makes: Hugging Face safetensors under `model.`,
# recognized by its biased q/k/v projections without per-head q/k norms or
# experts. Each weight is read under its canonical name, the path of its
# field in the model's state.

load("./lib/codec.star", "plain_decoder", "read_weight")
load("./lib/rope.star", "turns_at")

def read_hf(b, s):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_weight(b, s.final_norm.w, "model.norm.weight")
    if s.head != None:
        read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read_weight(b, w.attn_norm.w, n("input_layernorm.weight"))
        for proj in ["q", "k", "v"]:
            p = getattr(w.attn, proj)
            read_weight(b, p.w, n("self_attn.{}_proj.weight".format(proj)))
            read_weight(b, p.bias, n("self_attn.{}_proj.bias".format(proj)))
        read_weight(b, w.attn.o, n("self_attn.o_proj.weight"))
        read_weight(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, w.mlp.gate, n("mlp.gate_proj.weight"))
        read_weight(b, w.mlp.up, n("mlp.up_proj.weight"))
        read_weight(b, w.mlp.down, n("mlp.down_proj.weight"))

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: plain_decoder(biased = True),
            states = turns_at(m.dims.theta),
            extra = read_hf,
        ),
    ]
