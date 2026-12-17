# How a release of Muse Spark is read onto the program
# `models/muse_spark.poem` makes: transformers' names (each layer's experts
# one stacked bank a leg: bf16, or modelopt's NVFP4 under its scales), AMD
# Quark's MXFP4 release (one plane an expert and leg) or mlx's 4-bit cut
# (each leg one stacked bank of affine codes). Each weight is read under its
# canonical name, the path of its field in the model's state.

load("./lib/codec.star", "read_fused", "read_stacked_bank", "read_tensor")

def probed(b, w, names):
    """Whether the reads are probed, `w`'s tensors `names` noted if so: a
    reader below reads nothing then."""
    if b.reads_weights:
        return False
    b.reads_leaf(w, names)
    return True

def read_over(b, w, name, over):
    if not probed(b, w, name):
        b.read_over(w, name, over)

def quark_bank(b, w, planes):
    """A bank `[experts, rows, cols]` from one plane an expert: bf16 rows
    stacked, or MXFP4 codes with their exponents."""
    if probed(b, w, planes):
        return
    rows, cols = w.shape[1], w.shape[2]
    if w.dtype != dtype.mxfp4:
        b.read_expr(w, concat(0, [src(p) for p in planes]).transmute(list(w.shape), encoding(dtype.bf16)))
        return
    codes = []
    scales = []
    for part in planes:
        scale = part + "_scale"
        if not has(scale):
            fail("`{}`: `{}` holds MXFP4 codes and the checkpoint holds no `{}`".format(w.name, part, scale))
        codes.append(src(part).transmute([1, rows, cols], encoding(dtype.mxfp4)))
        scales.append(src(scale).transmute([1, rows, cols // 32], encoding(dtype.e8m0)))
    counted = scales_shape(w)
    b.extend([
        tensor(w.name, concat(0, codes), encoding(dtype.mxfp4)),
        tensor(scales_name(w.name), concat(0, scales), encoding(dtype.e8m0), shape = counted, scaling = w),
    ])

def read_spark(b, s, c):
    trunk = "model.language_model."
    probing = not b.reads_weights
    at = lambda leaf: trunk + leaf
    read_tensor(b, s.embed, at("embed_tokens.weight"))
    # The head's input multiplier folded into the final norm's weight.
    read_over(b, s.final_norm.w, at("norm.weight"), lambda x: x.scale(c.output_multiplier))
    read_tensor(b, s.lm_head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}layers.{}.{}".format(trunk, l, leaf)
        read_tensor(b, w.attn_norm.w, n("input_layernorm.weight"))
        read_tensor(b, w.q, n("self_attn.q_proj.weight"))
        read_tensor(b, w.k, n("self_attn.k_proj.weight"))
        read_tensor(b, w.v, n("self_attn.v_proj.weight"))
        read_tensor(b, w.g, n("self_attn.gate_proj.weight"))
        read_tensor(b, w.o_proj, n("self_attn.o_proj.weight"))
        read_tensor(b, w.attn_gate, n("post_attention_residual_gate.gate"))
        read_tensor(b, w.pre_ffw_norm.w, n("pre_feedforward_layernorm.weight"))
        # A post norm's scale is stored as its offset from one.
        read_over(b, w.post_ffw_scale, n("post_feedforward_layernorm.weight"), lambda x: x.bias(1.0))
        read_tensor(b, w.ffw_gate, n("post_feedforward_residual_gate.gate"))
        f = w.mlp
        # The router's output multiplier folded into its weight, as vLLM does.
        read_over(b, f.router, n("mlp.gate.weight"), lambda x: x.scale(c.output_multiplier))
        read_tensor(b, f.router_bias, n("mlp.gate.e_score_correction_bias"))
        read_tensor(b, f.pool, n("mlp.pre_expert_proj.weight"))
        read_tensor(b, f.pool_norm.w, n("mlp.pre_expert_norm.weight"))
        read_over(b, f.expert_scale, n("mlp.experts.post_expert_norm.weight"), lambda x: x.bias(1.0))
        read_tensor(b, f.unpool, n("mlp.post_expert_proj.weight"))
        # Which layout the experts are stored in is chosen by what the
        # checkpoint holds; probing, each is noted.
        mlx = has(n("mlp.experts.gate_proj.weight"))
        fused = has(n("mlp.experts.gate_up_proj"))
        if mlx:
            # mlx's 4-bit cut: each leg one stacked bank, as mlx-lm loads it
            read_tensor(b, f.gate, n("mlp.experts.gate_proj.weight"))
            read_tensor(b, f.up, n("mlp.experts.up_proj.weight"))
            read_tensor(b, f.down, n("mlp.experts.down_proj.weight"))
            continue
        if not fused:
            experts = f.gate.shape[0]
            for bank, leg in [(f.gate, "gate"), (f.up, "up"), (f.down, "down")]:
                quark_bank(b, bank, [n("mlp.experts.{}.{}_proj.weight".format(e, leg)) for e in range(experts)])
            continue
        gate_up, down = n("mlp.experts.gate_up_proj"), n("mlp.experts.down_proj")
        if probing or f.down.dtype == dtype.bf16:
            read_fused(b, [f.gate, f.up], gate_up, axis = 1)
            read_tensor(b, f.down, down)
        else:
            j = joined(f.gate.name)
            if j != None:
                read_stacked_bank(b, join([f.gate, f.up], j.name, axis = 1), gate_up, legs = 2)
            else:
                # Not joined (an import naming no deployment): each leg its
                # rows of the stack.
                nvfp4_leg(b, f.gate, gate_up, 0)
                nvfp4_leg(b, f.up, gate_up, 1)
            read_stacked_bank(b, f.down, down)

def nvfp4_leg(b, w, stem, leg):
    """The routed bank `w`, the `leg`th of the two (gate, up) unsloth's
    NVFP4 release stacks under `stem` (`[experts, 2 * rows, cols / 2]` e2m1
    pairs): its rows of the codes and of the e4m3 scales a 16, its column of
    the `[experts, 2]` tensor scales landed once a row, and the expert's
    input scale (its first leg's, as both legs read one activation)."""
    if w.dtype not in [dtype.nvfp4, dtype.nvfp4a4]:
        fail("`{}`: this checkpoint's experts are NVFP4, and this deployment reads them as {}; import the deployment that keeps them NVFP4".format(w.name, w.dtype))
    count, rows = w.shape[0], w.shape[1]
    f32 = raw(dtype.f32)
    b.extend([
        tensor(w.name + ".pairs", src(stem).slice(1, leg * rows, rows), raw(dtype.u8), internal = True),
        tensor(w.name, out(w.name + ".pairs").transmute(w.shape, grouped(w)), grouped(w)),
        tensor(scales_name(w.name), src(stem + "_weight_scale").slice(1, leg * rows, rows), raw(dtype.e4m3), shape = scales_shape(w), scaling = w),
        tensor(global_scales_name(w.name), src(stem + "_weight_scale_2").slice(1, leg, 1).gather(1, [0] * rows), f32, shape = [count, rows], tensor_scaling = w),
        tensor(input_scales_name(w.name), src(stem + "_input_scale").slice(1, 0, 1).transmute([count], f32), f32, shape = [count]),
    ])

def checkpoints(b, s, m):
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [checkpoint(
        "hf",
        # Its first residual gate: every multimodal release under
        # `model.language_model.` holds the table.
        recognizes = lambda checkpoint: has("model.language_model.layers.0.post_attention_residual_gate.gate"),
        extra = lambda b, s: read_spark(b, s, c),
    )]
