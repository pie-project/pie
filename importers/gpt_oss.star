# How a release of the gpt-oss family is read onto the program
# `models/gpt_oss.poem` makes: Transformers' release (each layer's experts
# one bank of MXFP4 bytes, gate and up rows interleaved) or mlx_lm's (the
# experts split into `gate_proj`/`up_proj`/`down_proj` words beside their
# exponents), and the DFlash drafter's weights under `aux.`. Each weight is
# read under its canonical name, the path of its field in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor")

# How it is laid out. Transformers banks each layer's
# experts as `gate_up_proj_blocks` bytes; mlx_lm splits them into
# `gate_proj`/`up_proj`/`down_proj` words.

HF_CODES = dtype.u8
MLX_CODES = dtype.u32

# A bank's rows: its axis 1 (`[experts, rows, ...]`).
BANK_ROWS = 1

def stored_as(w, plane, want):
    if stored(plane) != raw(want):
        fail("`{}`: `{}` is stored {}, and this spelling of the bank carries it as raw {}".format(
            w.name, plane, stored(plane), want))

def bank_planes(w, blocks, scales, codes, lay):
    """The bank `w` (MXFP4) from its `blocks` codes and its `scales`
    exponents, each laid out by `lay`."""
    stored_as(w, blocks, codes)
    stored_as(w, scales, dtype.u8)
    e8m0 = encoding(dtype.e8m0)
    return [
        tensor(w.name, lay(src(blocks).transmute(w.shape, grouped(w))), grouped(w)),
        tensor(
            scales_name(w.name),
            lay(src(scales).transmute(scales_shape(w), e8m0)),
            e8m0,
            shape = scales_shape(w),
            scaling = w,
        ),
    ]

def banked_split(w, stem, codes):
    """The bank `w` (MXFP4) from mlx_lm's `{stem}.weight` words beside its
    `{stem}.scales` exponents."""
    e8m0 = encoding(dtype.e8m0)
    weight_ = stem + ".weight"
    scales = stem + ".scales"
    stored_as(w, weight_, codes)
    stored_as(w, scales, dtype.u8)
    return [
        tensor(w.name, src(weight_).transmute(list(w.shape), grouped(w)), grouped(w)),
        tensor(scales_name(w.name), src(scales).transmute(list(scales_shape(w)), e8m0), e8m0, shape = scales_shape(w), scaling = w),
    ]

def deinterleaved(e, rows):
    return concat(BANK_ROWS, [e.stride(BANK_ROWS, 0, rows, 2), e.stride(BANK_ROWS, 1, rows, 2)])

def read_dflash(b, s):
    """The DFlash head, shipped apart and merged in under `aux.`: its norms
    stored as their multipliers, its fused `fc` one slice a tap."""
    d = getattr(s, "dflash", None)
    if d == None:
        return
    part = "dflash"
    tensor_ = lambda w, name: read_tensor(b, w, name, part = part)
    norm = lambda w, name: read_expr(b, w, name, lambda: src(name).bias(-1.0), part = part)
    norm(d.hidden_norm.w, "aux.hidden_norm.weight")
    span = d.fc[0].shape[1]
    for i, fc in enumerate(d.fc):
        read_expr(b, fc, "aux.fc.weight", lambda: src("aux.fc.weight").slice(1, span * i, span), part = part)
    for l, block in enumerate(d.blocks):
        n = lambda leaf: "aux.layers.{}.{}".format(l, leaf)
        a = block.attn
        norm(block.mixer_norm.w, n("input_layernorm.weight"))
        for proj, leaf in [(a.q_proj, "q_proj"), (a.k_proj, "k_proj"), (a.v_proj, "v_proj"), (a.o_proj, "o_proj")]:
            tensor_(proj.w, n("self_attn.{}.weight".format(leaf)))
            tensor_(proj.bias, n("self_attn.{}.bias".format(leaf)))
        norm(a.q_norm.w, n("self_attn.q_norm.weight"))
        norm(a.k_norm.w, n("self_attn.k_norm.weight"))
        norm(block.mlp_norm.w, n("post_attention_layernorm.weight"))
        tensor_(block.mlp.gate, n("mlp.gate_proj.weight"))
        tensor_(block.mlp.up, n("mlp.up_proj.weight"))
        tensor_(block.mlp.down, n("mlp.down_proj.weight"))
    norm(d.norm.w, "aux.norm.weight")

def read_experts(b, mlp, ck, codes):
    """A layer's experts and their biases: Transformers' one bank of bytes,
    gate and up rows interleaved, or mlx_lm's split words."""
    if not b.reads_weights:
        # While probed, each bank's planes noted.
        if codes == HF_CODES:
            gate_up = ck("mlp.experts.gate_up_proj_blocks")
            b.reads_leaf(mlp.gate, gate_up)
            b.reads_leaf(mlp.up, gate_up)
            b.reads_leaf(mlp.gate_bias, ck("mlp.experts.gate_up_proj_bias"))
            b.reads_leaf(mlp.up_bias, ck("mlp.experts.gate_up_proj_bias"))
            b.reads_leaf(mlp.down, ck("mlp.experts.down_proj_blocks"))
            b.reads_leaf(mlp.down_bias, ck("mlp.experts.down_proj_bias"))
        else:
            for bank, bias, leg in [(mlp.gate, mlp.gate_bias, "gate_proj"), (mlp.up, mlp.up_bias, "up_proj"), (mlp.down, mlp.down_bias, "down_proj")]:
                stem = ck("mlp.experts." + leg)
                b.reads_leaf(bank, stem + ".weight")
                b.reads_leaf(bias, stem + ".bias")
        return
    if codes == HF_CODES:
        # Each expert's gate and up rows interleaved, a gate row first.
        rows = mlp.gate.shape[1]
        legs = joined(mlp.gate.name)
        blocks, scales = ck("mlp.experts.gate_up_proj_blocks"), ck("mlp.experts.gate_up_proj_scales")
        if legs == None:
            # Not joined (an import naming no deployment): each leg its rows.
            b.extend(bank_planes(mlp.gate, blocks, scales, codes, lambda e: e.stride(BANK_ROWS, 0, rows, 2)))
            b.extend(bank_planes(mlp.up, blocks, scales, codes, lambda e: e.stride(BANK_ROWS, 1, rows, 2)))
        elif legs.legs != [mlp.gate.name, mlp.up.name]:
            fail("`{}` interleaves the gate and up rows, and the compiler joins `{}` as {}".format(blocks, mlp.gate.name, legs.legs))
        else:
            b.extend(bank_planes(
                join([mlp.gate, mlp.up], legs.name, axis = BANK_ROWS),
                blocks,
                scales,
                codes,
                lambda e: deinterleaved(e, rows),
            ))
        bias = src(ck("mlp.experts.gate_up_proj_bias"))
        b.read_expr(mlp.gate_bias, bias.stride(BANK_ROWS, 0, rows, 2))
        b.read_expr(mlp.up_bias, bias.stride(BANK_ROWS, 1, rows, 2))
        b.extend(bank_planes(
            mlp.down,
            ck("mlp.experts.down_proj_blocks"),
            ck("mlp.experts.down_proj_scales"),
            codes,
            lambda e: e,
        ))
        b.read(mlp.down_bias, ck("mlp.experts.down_proj_bias"))
    else:
        for bank, bias, leg in [(mlp.gate, mlp.gate_bias, "gate_proj"), (mlp.up, mlp.up_bias, "up_proj")]:
            b.extend(banked_split(bank, ck("mlp.experts." + leg), codes))
            b.read(bias, ck("mlp.experts.{}.bias".format(leg)))
        b.extend(banked_split(mlp.down, ck("mlp.experts.down_proj"), codes))
        b.read(mlp.down_bias, ck("mlp.experts.down_proj.bias"))

def read_release(b, s, codes):
    read_tensor(b, s.embed, "model.embed_tokens.weight")
    read_tensor(b, s.final_norm.w, "model.norm.weight")
    read_tensor(b, s.head, "lm_head.weight")
    for l, layer in enumerate(s.layers):
        ck = lambda what: "model.layers.{}.{}".format(l, what)
        attn = layer.attn
        mlp = layer.mlp
        read_tensor(b, layer.attn_norm.w, ck("input_layernorm.weight"))
        read_tensor(b, layer.mlp_norm.w, ck("post_attention_layernorm.weight"))
        for x in ["q", "k", "v"]:
            proj = getattr(attn, x)
            read_tensor(b, proj.w, ck("self_attn.{}_proj.weight".format(x)))
            read_tensor(b, proj.bias, ck("self_attn.{}_proj.bias".format(x)))
        read_tensor(b, attn.o_proj.w, ck("self_attn.o_proj.weight"))
        read_tensor(b, attn.o_proj.bias, ck("self_attn.o_proj.bias"))
        read_tensor(b, attn.sinks, ck("self_attn.sinks"))
        read_tensor(b, mlp.router.w, ck("mlp.router.weight"))
        read_tensor(b, mlp.router.bias, ck("mlp.router.bias"))
        read_experts(b, mlp, ck, codes)
    read_dflash(b, s)

def checkpoints(b, s, m):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    codes = lambda probe, want: lambda ckpt: has(probe) and stored(probe) == raw(want)
    return [
        checkpoint(
            "hf",
            recognizes = codes("model.layers.0.mlp.experts.gate_up_proj_blocks", HF_CODES),
            extra = lambda b, s: read_release(b, s, HF_CODES),
        ),
        checkpoint(
            "mlx",
            recognizes = codes("model.layers.0.mlp.experts.gate_proj.weight", MLX_CODES),
            extra = lambda b, s: read_release(b, s, MLX_CODES),
        ),
    ]
