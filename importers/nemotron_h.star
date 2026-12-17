# How a release of the Nemotron-3 family is read onto the program
# `models/nemotron_h.poem` makes: Hugging Face names under `backbone.` (a
# release's bf16, or modelopt's mixed-precision export), or mlx_lm's
# conversion (the experts stacked under `switch_mlp`). Each weight is read
# under its canonical name, the path of its field in the model's state.

load("./lib/codec.star", "read_bank", "read_expr", "read_tensor", "read_weight")

# How it is laid out: Hugging Face names under `backbone.`.
# Super as modelopt's mixed-precision export stores it: routed experts NVFP4 an
# expert a tensor, the projections it quantized e4m3 under one scale, one shared
# expert's down projection NVFP4 (widened here), the rest bf16. Ultra's release:
# every plane bf16, an expert a tensor. mlx_lm.convert's checkpoint: experts
# stacked (`switch_mlp.fc1` / `fc2`) with quantized scales and biases beside them.

BF = raw(dtype.bf16)

def read_experts(b, w, stems):
    """A routed bank: NVFP4 legs as the export stores them, or bf16 planes
    stacked on the leading axis."""
    names = [s + ".weight" for s in stems]
    if not b.reads_weights:
        b.reads_leaf(w, names)
        return
    if w.dtype != dtype.bf16:
        read_bank(b, w, [[n] for n in names])
        return

    def stacked():
        dims = list(w.shape)
        # A bank cut across ranks reads its rank's share; a whole one, every row.
        if w.cut_axis != None:
            dims[w.cut_axis] = -1
        return concat(0, [src(n) for n in names]).transmute(dims, BF)

    read_expr(b, w, names, stacked)

def read_release(b, s, c, mlx):
    inner = c.mamba_heads * c.mamba_head_dim
    conv_dim = inner + 2 * c.groups * c.state_dim
    plain = lambda w, name: read_tensor(b, w, name)
    widen = lambda w, name: read_weight(b, w, name, quantized = "widen")
    plain(s.embed, "backbone.embeddings.weight")
    plain(s.final_norm.w, "backbone.norm_f.weight")
    plain(s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        at = lambda leaf: "backbone.layers.{}.{}".format(l, leaf)
        mixer = lambda leaf: at("mixer." + leaf)
        plain(w.norm.w, at("norm.weight"))
        if w.mamba != None:
            k = w.mamba
            widen(k.in_proj, mixer("in_proj.weight"))
            conv = mixer("conv1d.weight")
            if b.reads_weights:
                b.push(tensor(k.conv.w.name, src(conv).transmute([conv_dim, c.conv_kernel], BF), BF))
            else:
                b.reads_leaf(k.conv.w, conv)
            plain(k.conv.bias, mixer("conv1d.bias"))
            plain(k.a_log, mixer("A_log"))
            plain(k.dt_bias, mixer("dt_bias"))
            plain(k.d, mixer("D"))
            plain(k.norm, mixer("norm.weight"))
            widen(k.out_proj, mixer("out_proj.weight"))
        elif w.attn != None:
            a = w.attn
            plain(a.q, mixer("q_proj.weight"))
            plain(a.k, mixer("k_proj.weight"))
            plain(a.v, mixer("v_proj.weight"))
            widen(a.o, mixer("o_proj.weight"))
        elif w.mlp != None:
            p = w.mlp
            widen(p.up, mixer("up_proj.weight"))
            widen(p.down, mixer("down_proj.weight"))
        else:
            f = w.moe
            plain(f.router, mixer("gate.weight"))
            plain(f.bias, mixer("gate.e_score_correction_bias"))
            if f.down_latent != None:
                widen(f.down_latent, mixer("fc1_latent_proj.weight"))
                widen(f.up_latent, mixer("fc2_latent_proj.weight"))
            if mlx:
                plain(f.up, mixer("switch_mlp.fc1.weight"))
                plain(f.down, mixer("switch_mlp.fc2.weight"))
            else:
                count = f.up.shape[0]
                expert = lambda e, leaf: mixer("experts.{}.{}".format(e, leaf))
                read_experts(b, f.up, [expert(e, "up_proj") for e in range(count)])
                read_experts(b, f.down, [expert(e, "down_proj") for e in range(count)])
            widen(f.shared_up, mixer("shared_experts.up_proj.weight"))
            widen(f.shared_down, mixer("shared_experts.down_proj.weight"))

def checkpoints(b, s, m):
    """NVIDIA's safetensors, each expert apart, or mlx_lm's: told by its
    stacked experts (one may leave the table bf16), or, where no layer is
    routed, by its table's scales."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    routed = c.pattern.find("E")
    stacked = "backbone.layers.{}.mixer.switch_mlp.fc1.weight".format(routed)
    mlx = lambda: has(stacked) if routed >= 0 else has("backbone.embeddings.scales")
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("backbone.embeddings.weight") and not mlx(),
            extra = lambda b, s: read_release(b, s, c, False),
        ),
        checkpoint(
            "mlx",
            recognizes = lambda ckpt: has("backbone.embeddings.weight") and mlx(),
            extra = lambda b, s: read_release(b, s, c, True),
        ),
    ]
