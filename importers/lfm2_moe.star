# How a release of the LiquidAI LFM2 MoE family is read onto the program
# `models/lfm2_moe.poem` makes: Transformers' safetensors (each expert
# apart) or mlx_lm's export (the experts stacked under `switch_mlp`). Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/codec.star", "read_expr", "read_tensor", "squeezed")

def read_bank(b, w, names):
    """A routed bank from each expert's plane, stacked on its leading axis."""
    def expr():
        dims = list(w.shape)
        if w.cut_axis != None:
            dims[w.cut_axis] = -1
        return concat(0, [src(n) for n in names]).transmute(dims, stored(names[0]))

    read_expr(b, w, names, expr)

def read_release(b, s, mlx):
    tensor = lambda w, name: read_tensor(b, w, name)
    tensor(s.embed, "model.embed_tokens.weight")
    tensor(s.final_norm.w, "model.embedding_norm.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        tensor(w.op_norm.w, n("operator_norm.weight"))
        tensor(w.mlp_norm.w, n("ffn_norm.weight"))
        if w.attn != None:
            a = w.attn
            tensor(a.q, n("self_attn.q_proj.weight"))
            tensor(a.k, n("self_attn.k_proj.weight"))
            tensor(a.v, n("self_attn.v_proj.weight"))
            tensor(a.o, n("self_attn.out_proj.weight"))
            tensor(a.q_norm.w, n("self_attn.q_layernorm.weight"))
            tensor(a.k_norm.w, n("self_attn.k_layernorm.weight"))
        else:
            v = w.conv
            tensor(v.in_proj, n("conv.in_proj.weight"))
            # The taps 1024 times the checkpoint's (see `short_conv`).
            conv = n("conv.conv.weight")
            read_expr(b, v.w, conv, lambda: squeezed(conv).scale(1024.0))
            tensor(v.out_proj, n("conv.out_proj.weight"))
        f = w.mlp
        if not hasattr(f, "router"):
            # mlx_lm names the dense legs as transformers' MLPs do.
            legs = ["gate_proj", "up_proj", "down_proj"] if mlx else ["w1", "w3", "w2"]
            tensor(f.gate, n("feed_forward.{}.weight".format(legs[0])))
            tensor(f.up, n("feed_forward.{}.weight".format(legs[1])))
            tensor(f.down, n("feed_forward.{}.weight".format(legs[2])))
            continue
        tensor(f.router, n("feed_forward.gate.weight"))
        tensor(f.bias, n("feed_forward.expert_bias"))
        if mlx:
            tensor(f.gate, n("feed_forward.switch_mlp.gate_proj.weight"))
            tensor(f.up, n("feed_forward.switch_mlp.up_proj.weight"))
            tensor(f.down, n("feed_forward.switch_mlp.down_proj.weight"))
        else:
            count = f.gate.shape[0]
            expert = lambda leg: [n("feed_forward.experts.{}.{}.weight".format(e, leg)) for e in range(count)]
            read_bank(b, f.gate, expert("w1"))
            read_bank(b, f.up, expert("w3"))
            read_bank(b, f.down, expert("w2"))

def checkpoints(b, s, m):
    """Transformers' safetensors, each expert apart, or mlx_lm's, the
    experts stacked under `switch_mlp`; told apart by the first routed
    layer's banks."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    first = "model.layers.{}.feed_forward.".format(c.dense_layers)
    trunk = lambda: has("model.embed_tokens.weight") and has("model.layers.0.conv.in_proj.weight")
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: trunk() and has(first + "expert_bias") and not has(first + "switch_mlp.down_proj.weight"),
            extra = lambda b, s: read_release(b, s, False),
        ),
        checkpoint(
            "mlx",
            recognizes = lambda ckpt: trunk() and has(first + "switch_mlp.down_proj.weight"),
            extra = lambda b, s: read_release(b, s, True),
        ),
    ]
