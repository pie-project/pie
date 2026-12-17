# How a release of the LiquidAI LFM3 family is read onto the program
# `models/lfm3.poem` makes: Hugging Face safetensors (`model.`) or mlx_lm's
# export (`language_model.model.`, 4-bit in groups of 64), the head tied to
# the table in both. Each weight is read under its canonical name, the path
# of its field in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor", "squeezed")

def read_trunk(b, s, trunk):
    tensor = lambda w, name: read_tensor(b, w, name)
    tensor(s.embed, trunk + "embed_tokens.weight")
    tensor(s.final_norm.w, trunk + "embedding_norm.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}layers.{}.{}".format(trunk, l, leaf)
        tensor(w.operator_norm.w, n("operator_norm.weight"))
        tensor(w.post_operator_norm.w, n("post_operator_norm.weight"))
        tensor(w.ffn_norm.w, n("ffn_norm.weight"))
        tensor(w.post_ffn_norm.w, n("post_ffn_norm.weight"))
        tensor(w.mlp.gate, n("feed_forward.w1.weight"))
        tensor(w.mlp.up, n("feed_forward.w3.weight"))
        tensor(w.mlp.down, n("feed_forward.w2.weight"))
        if w.conv != None:
            tensor(w.conv.in_proj, n("conv.in_proj.weight"))
            conv = n("conv.conv.weight")
            read_expr(b, w.conv.conv, conv, lambda: squeezed(conv))
            tensor(w.conv.out_proj, n("conv.out_proj.weight"))
        else:
            a = w.attn
            tensor(a.q_proj, n("self_attn.q_proj.weight"))
            tensor(a.k_proj, n("self_attn.k_proj.weight"))
            tensor(a.v_proj, n("self_attn.v_proj.weight"))
            tensor(a.gate_proj, n("self_attn.gate_proj.weight"))
            tensor(a.o_proj, n("self_attn.o_proj.weight"))
            tensor(a.q_norm.w, n("self_attn.q_norm.weight"))
            tensor(a.k_norm.w, n("self_attn.k_norm.weight"))

def checkpoints(b, s, m):
    """Hugging Face's safetensors under `model.`, mlx_lm's under
    `language_model.model.`; the head tied to the table in both."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    layout = lambda kind, trunk: checkpoint(
        kind,
        recognizes = lambda ckpt: has(trunk + "embedding_norm.weight") and has(trunk + "layers.0.post_operator_norm.weight"),
        extra = lambda b, s: read_trunk(b, s, trunk),
    )
    return [
        layout("hf", "model."),
        layout("mlx", "language_model.model."),
    ]

