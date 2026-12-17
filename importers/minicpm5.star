# How a release of MiniCPM-5 MoE is read onto the program
# `models/minicpm5.poem` makes: Transformers' safetensors under `model.`,
# each expert's legs apart, or (mlx_lm's) each leg's experts stacked under
# `mlp.switch_mlp.`. Each weight is read under its canonical name, the path
# of its field in the model's state.

load("./lib/codec.star", "read_expr", "read_weight")

def read_bank(b, w, names):
    """The routed bank `w` from each expert's leg `names[e]`, stacked."""

    def stacked():
        dims = list(w.shape)
        if w.cut_axis != None:
            dims[w.cut_axis] = -1
        return concat(0, [src(n) for n in names]).transmute(dims, stored(names[0]))

    read_expr(b, w, names, stacked)

def read_hf(b, s):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_weight(b, s.final_norm.w, "model.norm.weight")
    read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read_weight(b, w.attn_norm.w, n("input_layernorm.weight"))
        read_weight(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        a = w.attn
        read_weight(b, a.qg_proj, n("self_attn.q_proj.weight"))
        read_weight(b, a.k_proj, n("self_attn.k_proj.weight"))
        read_weight(b, a.v_proj, n("self_attn.v_proj.weight"))
        read_weight(b, a.o_proj, n("self_attn.o_proj.weight"))
        f = w.mlp
        if not hasattr(f, "router"):
            read_weight(b, f.gate, n("mlp.gate_proj.weight"))
            read_weight(b, f.up, n("mlp.up_proj.weight"))
            read_weight(b, f.down, n("mlp.down_proj.weight"))
        else:
            count = f.gate.shape[0]
            e = lambda leg: [n("mlp.experts.{}.{}.weight".format(i, leg)) for i in range(count)]
            read_weight(b, f.router, n("mlp.gate.weight"))
            read_weight(b, f.bias, n("mlp.gate.e_score_correction_bias"))
            if has(n("mlp.switch_mlp.gate_proj.weight")):
                # mlx_lm's stacked banks.
                read_weight(b, f.gate, n("mlp.switch_mlp.gate_proj.weight"))
                read_weight(b, f.up, n("mlp.switch_mlp.up_proj.weight"))
                read_weight(b, f.down, n("mlp.switch_mlp.down_proj.weight"))
            else:
                read_bank(b, f.gate, e("gate_proj"))
                read_bank(b, f.up, e("up_proj"))
                read_bank(b, f.down, e("down_proj"))
            read_weight(b, f.shared.gate, n("mlp.shared_experts.gate_proj.weight"))
            read_weight(b, f.shared.up, n("mlp.shared_experts.up_proj.weight"))
            read_weight(b, f.shared.down, n("mlp.shared_experts.down_proj.weight"))

def checkpoints(b, s, m):
    """The formats a MiniCPM-5 MoE release is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            # GLM-4.5-Air stores these names too, its projections biased;
            # MiMo-V2-Flash too, its windowed layers holding attention sinks.
            recognizes = lambda ckpt: (
                has("model.layers.1.mlp.gate.e_score_correction_bias")
                and has("model.layers.0.self_attn.q_proj.weight")
                and not has("model.layers.0.self_attn.q_proj.bias")
                and not has("model.layers.1.self_attn.attention_sink_bias")
            ),
            extra = read_hf,
        ),
    ]
