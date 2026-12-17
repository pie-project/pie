# How a release of the Nanbeige 4.3 family is read onto the program
# `models/nanbeige4.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "plain_decoder", "read_weight")

# How a Nanbeige 4.3 checkpoint is laid out: Transformers' safetensors under
# `model.`, as released (bf16).

def read_hf(b, s):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_weight(b, s.final_norm.w, "model.norm.weight")
    read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read_weight(b, w.attn_norm.w, n("input_layernorm.weight"))
        read_weight(b, w.attn.q, n("self_attn.q_proj.weight"))
        read_weight(b, w.attn.k, n("self_attn.k_proj.weight"))
        read_weight(b, w.attn.v, n("self_attn.v_proj.weight"))
        read_weight(b, w.attn.o, n("self_attn.o_proj.weight"))
        read_weight(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, w.mlp.gate, n("mlp.gate_proj.weight"))
        read_weight(b, w.mlp.up, n("mlp.up_proj.weight"))
        read_weight(b, w.mlp.down, n("mlp.down_proj.weight"))

def checkpoints(b, s, m):
    """The formats a Nanbeige 4.3 release is read in, onto the model `m`."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: plain_decoder(),
            # A Llama stores the same names: its configuration tells it, the
            # rope's turn under the key of Transformers 4 and that of 5.
            states = {"rope_theta": c.theta, "rope_parameters.rope_theta": c.theta},
            extra = read_hf,
        ),
    ]
