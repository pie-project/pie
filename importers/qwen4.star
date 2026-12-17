# How a release of Qwen 4 (and Qwen 3.8 Flash Next, its layout) is read onto
# the program `models/qwen4.poem` makes. Each weight is read under its
# canonical name, the path of its field in the model's state.

load("./lib/codec.star", "at_path", "flattened", "nvfp4_bank", "product", "read_bank", "read_expr", "read_fused", "read_tensor", "squeezed")

# How a Qwen 3.8 Flash Next checkpoint is laid out: transformers' names,
# modelopt's NVFP4 export of them (each expert its own e2m1 planes, the
# n-gram table e4m3 under one scale), or mlx_lm's, with the hyper-connections,
# the n-gram embedding and the draft head beside the trunk; or mlx_vlm's, the
# same names but `shards.{i}` n-gram parts and its norms as released, without
# the `+ 1` mlx_lm folds in; or mlx-community's later conversions, which keep
# transformers' `model.` trunk.

LAYOUTS = [
    struct(
        kind = "hf",
        trunk = "model.language_model.",
        head = "lm_head.weight",
        tower = "model.visual.",
        mlx = False,
        nvfp4 = True,
        shard = "shard_{}",
        folded = False,
        vlm = False,
    ),
    struct(
        kind = "hf",
        trunk = "model.language_model.",
        head = "lm_head.weight",
        tower = "model.visual.",
        mlx = False,
        nvfp4 = False,
        shard = "shard_{}",
        folded = False,
        vlm = False,
    ),
    struct(
        kind = "mlx",
        trunk = "language_model.model.",
        head = "language_model.lm_head.weight",
        tower = "vision_tower.",
        mlx = True,
        nvfp4 = False,
        shard = "shard_{}",
        folded = True,
        vlm = False,
    ),
    struct(
        kind = "mlx",
        trunk = "language_model.model.",
        head = "language_model.lm_head.weight",
        tower = "vision_tower.",
        mlx = True,
        nvfp4 = False,
        shard = "shards.{}",
        folded = False,
        vlm = True,
    ),
    # mlx-community's Qwen4-35B-A3B-4bit: transformers' `model.` trunk with
    # the tower beside it, `ngram_embedding.{i}` parts, norms folded as
    # mlx_lm folds them, and no draft head.
    struct(
        kind = "mlx",
        trunk = "model.",
        head = "lm_head.weight",
        tower = "model.vision_tower.",
        mlx = True,
        nvfp4 = False,
        shard = "{}",
        folded = True,
        vlm = False,
    ),
]

CHANNELS = 3

def recognizes(c, layers, layout):
    """`layout` is recognized by its embedding, its hyper-connection stream
    width and layer count; modelopt's, which shares transformers' names, by
    the e4m3 scales of its first expert; mlx_vlm's, which shares mlx_lm's,
    by the name of its first n-gram part."""
    scaled = lambda: has(layout.trunk + "layers.0.mlp.experts.0.gate_proj.weight_scale")
    part = "ple.ple_embedding.ngram_embedding.shards.0.weight"
    vlm = lambda: any([has(layout.trunk + "layers.{}.{}".format(l, part)) for l in range(8)])
    hc_norm = layout.trunk + "hyper_connection_mixer.hc_norm.weight"
    last_layer = layout.trunk + "layers.{}.mlp.gate.weight".format(layers - 1)
    past_layer = layout.trunk + "layers.{}.mlp.gate.weight".format(layers)
    return lambda ckpt: (
        has(layout.trunk + "embed_tokens.weight")
        and has(hc_norm)
        and shape(hc_norm) == [c.streams * c.hidden]
        and has(last_layer)
        and not has(past_layer)
        and scaled() == layout.nvfp4
        and vlm() == layout.vlm
    )

def norm_of(layout):
    """Read norm weights, subtracting 1.0 for MLX-exported `(1 + w)` checkpoints."""
    if layout.mlx and layout.folded:
        return lambda name: src(name).bias(-1.0)
    return lambda name: src(name)

def read_rows(b, w, name, start, rows, part = None):
    """`w` from rows `start .. start + rows` of the tensor `name`:
    `b.read_rows`, its tensor noted while the reads are probed."""
    if not b.reads_weights:
        b.reads_leaf(w, name)
        if part != None:
            b.reads_part(part, name)
        return
    if w == None and part != None:
        return
    b.read_rows(w, name, start, rows)

def read_nvfp4_bank(b, w, experts, part = None):
    """The routed bank `w` from each expert's NVFP4 legs: `codec.nvfp4_bank`."""
    if not b.reads_weights:
        b.reads_leaf(w, [[stem + ".weight" for stem in legs] for legs in experts])
        if part != None:
            b.reads_part(part, experts, prefix = True)
        return
    if w == None and part != None:
        return
    nvfp4_bank(b, w, experts)

def read_tower(b, t, prefix, channels_last):
    """The vision tower, the part `vision`, under `prefix`."""
    v = lambda s: prefix + s
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    patch = v("patch_embed.proj.weight")
    want = t.patch_embed.w.shape if t != None else None

    def patch_embed():
        flat = flattened(patch, want, broadcast = True)
        # mlx_vlm's convolution is stored channels-last; a release that
        # stores it already flat keeps transformers' order.
        if channels_last and len(shape(patch)) > 2:
            per = want[1] // CHANNELS
            flat = flat.gather(1, [j * CHANNELS + ch for ch in range(CHANNELS) for j in range(per)])
        return flat

    read_expr(b, at_path(t, "patch_embed.w"), patch, patch_embed, part = "vision")
    tensor(at_path(t, "patch_embed.bias"), v("patch_embed.proj.bias"))
    tensor(at_path(t, "pos_embed"), v("pos_embed.weight"))
    blocks = t.blocks if t != None else []
    for l, blk in enumerate(blocks):
        n = lambda s: v("blocks.{}.{}".format(l, s))
        for w, name in [
            (blk.norm1.w, "norm1.weight"),
            (blk.norm1.bias, "norm1.bias"),
            (blk.qkv.w, "attn.qkv.weight"),
            (blk.qkv.bias, "attn.qkv.bias"),
            (blk.proj.w, "attn.proj.weight"),
            (blk.proj.bias, "attn.proj.bias"),
            (blk.norm2.w, "norm2.weight"),
            (blk.norm2.bias, "norm2.bias"),
            (blk.fc1.w, "mlp.linear_fc1.weight"),
            (blk.fc1.bias, "mlp.linear_fc1.bias"),
            (blk.fc2.w, "mlp.linear_fc2.weight"),
            (blk.fc2.bias, "mlp.linear_fc2.bias"),
        ]:
            tensor(w, n(name))
    for path, name in [
        ("merger.norm.w", "merger.norm.weight"),
        ("merger.norm.bias", "merger.norm.bias"),
        ("merger.fc1.w", "merger.linear_fc1.weight"),
        ("merger.fc1.bias", "merger.linear_fc1.bias"),
        ("merger.fc2.w", "merger.linear_fc2.weight"),
        ("merger.fc2.bias", "merger.linear_fc2.bias"),
    ]:
        tensor(at_path(t, path), v(name))

def reader(b, root, part):
    """How the weights below `root` (a layer, or the part `part`'s head,
    which may be cut: `None`) are read, each by its dotted path."""
    w = lambda path: at_path(root, path)
    return struct(
        tensor = lambda path, name: read_tensor(b, w(path), name, part = part),
        expr = lambda path, name, expr: read_expr(b, w(path), name, expr, part = part),
        rows = lambda path, name, start, rows: read_rows(b, w(path), name, start, rows, part = part),
        fused = lambda paths, name, axis: read_fused(b, [w(p) for p in paths], name, axis = axis, part = part),
        bank = lambda path, experts: read_bank(b, w(path), experts, part = part),
        nvfp4_bank = lambda path, experts: read_nvfp4_bank(b, w(path), experts, part = part),
    )

def read_attn(r, a, n, norm):
    r.tensor(a + "qg_proj", n("self_attn.q_proj.weight"))
    r.tensor(a + "k_proj", n("self_attn.k_proj.weight"))
    r.tensor(a + "v_proj", n("self_attn.v_proj.weight"))
    r.tensor(a + "o_proj", n("self_attn.o_proj.weight"))
    for leg in ["q_norm", "k_norm"]:
        name = n("self_attn.{}.weight".format(leg))
        r.expr(a + leg + ".w", name, lambda: norm(name))

def read_gdn(r, n):
    r.tensor("gdn.in_qkv", n("linear_attn.in_proj_qkv.weight"))
    r.tensor("gdn.in_z", n("linear_attn.in_proj_z.weight"))
    r.tensor("gdn.in_b", n("linear_attn.in_proj_b.weight"))
    r.tensor("gdn.in_a", n("linear_attn.in_proj_a.weight"))
    conv = n("linear_attn.conv1d.weight")
    r.expr("gdn.conv.w", conv, lambda: squeezed(conv))
    r.tensor("gdn.dt_bias", n("linear_attn.dt_bias"))
    r.tensor("gdn.a_log", n("linear_attn.A_log"))
    r.tensor("gdn.norm", n("linear_attn.norm.weight"))
    r.tensor("gdn.out_proj", n("linear_attn.out_proj.weight"))

def read_routed(r, n, layout, num_experts, probing):
    r.tensor("mlp.router", n("mlp.gate.weight"))
    expert = lambda e, leg: n("mlp.experts.{}.{}_proj".format(e, leg))
    if has(expert(0, "gate") + ".weight_scale_inv"):
        # The FP8 releases' experts, and the MTP head's in NVFP4 ones: one by
        # one, under 128-square block factors.
        for leg in ["gate", "up", "down"]:
            r.bank("mlp." + leg, [[expert(e, leg) + ".weight"] for e in range(num_experts)])
    elif layout.nvfp4:
        for leg in ["gate", "up", "down"]:
            r.nvfp4_bank("mlp." + leg, [[expert(e, leg)] for e in range(num_experts)])
    elif layout.mlx:
        for leg in ["gate", "up", "down"]:
            r.tensor("mlp." + leg, n("mlp.switch_mlp.{}_proj.weight".format(leg)))
    else:
        # The release stores each expert's gate rows, then its up rows.
        r.fused(["mlp.gate", "mlp.up"], n("mlp.experts.gate_up_proj"), 1)
        r.tensor("mlp.down", n("mlp.experts.down_proj"))
    for leg in ["gate", "up", "down"]:
        r.tensor("mlp.shared." + leg, n("mlp.shared_expert.{}_proj.weight".format(leg)))
    r.tensor("mlp.shared_gate", n("mlp.shared_expert_gate.weight"))

def read_mixer(r, at_, norm, site, c, injects, probing):
    """A hyper-connection's mix-in (at the dotted path `at_`), and its
    injection if it has one."""
    hc_norm = site + ".hc_norm.weight"
    r.expr(at_ + "norm.w", hc_norm, lambda: norm(hc_norm))
    down = site + ".input_mix_weight_down.weight"
    inject = site + ".block_inject_weight.weight"
    rows = c.lowrank
    r.tensor(at_ + "up", site + ".input_mix_weight_up.weight")
    if probing or has(inject) or shape(down)[0] == rows:
        r.tensor(at_ + "down", down)
        if injects:
            r.tensor(at_ + "inject", inject)
        if not probing:
            return
    # mlx-community's conversions fold the injection into the mix-in:
    # its rows follow the low-rank rows in one quantized projection.
    r.rows(at_ + "down", down, 0, rows)
    if injects:
        r.rows(at_ + "inject", down, rows, c.streams)

def read_layer(r, attn, n, layout, norm, c, num_experts, probing, indexed = True):
    if attn:
        read_attn(r, "attn.", n, norm)
        if indexed:
            r.tensor("indexer.qk_proj", n("self_attn.indexer.index_qk_proj.weight"))
            for leg, name in [("q_norm", "q_layernorm"), ("k_norm", "k_layernorm")]:
                key = n("self_attn.indexer.{}.weight".format(name))
                r.expr("indexer.{}.w".format(leg), key, lambda: norm(key))
    else:
        read_gdn(r, n)
    read_mixer(r, "attn_res.", norm, n("attn_hyper_connection"), c, True, probing)
    read_mixer(r, "mlp_res.", norm, n("mlp_hyper_connection"), c, True, probing)
    read_routed(r, n, layout, num_experts, probing)

def read_e4m3_shards(b, w, shards, scale):
    """`w`'s e4m3 codes, the shards joined byte for byte, under the one
    stored scale read as f32 (a one-value plane, as the artifact's scalar is
    four bytes)."""
    f32_raw = raw(dtype.f32)
    if product(shape(scale)) != 1:
        fail("`{}`: `{}` is stored {}, and a per-tensor scale is one value".format(w.name, scale, shape(scale)))
    codes = grouped(w)
    parts = [src(shard).transmute(shape(shard), codes) for shard in shards]
    factor = src(scale)
    if stored(scale) != f32_raw:
        factor = factor.cast(f32_raw)
    b.extend([
        tensor(w.name, concat(0, parts), codes, shape = w.shape),
        tensor(scales_name(w.name), factor, f32_raw, shape = shape(scale), scaling = w),
    ])

def read_e4m3_table(b, w, shards, scale):
    """`w` from e4m3 shards under one stored scale: the shards joined as
    stored beside the scale, or each shard widened and scaled to bf16."""
    for shard in shards:
        if stored(shard) != raw(dtype.e4m3):
            fail("`{}`: `{}` is stored {}, and this checkpoint's n-gram shards are e4m3".format(w.name, shard, stored(shard)))
    if w.dtype == dtype.e4m3tensor:
        read_e4m3_shards(b, w, shards, scale)
        return
    if w.dtype != dtype.bf16:
        fail("`{}`: the n-gram table is stored e4m3 under one scale and is read as it is or at bf16, not {}".format(w.name, w.dtype))
    at_ = w.name + ".scale"
    factor = src(scale).transmute([1, 1], stored(scale))
    if stored(scale) != raw(dtype.bf16):
        factor = factor.cast(raw(dtype.bf16))
    parts = [tensor(at_, factor, raw(dtype.bf16), shape = [1, 1], internal = True)]
    for i, shard in enumerate(shards):
        wide = "{}.wide{}".format(w.name, i)
        parts.append(tensor(wide, src(shard).cast(raw(dtype.bf16)), raw(dtype.bf16), internal = True))
        parts.append(tensor("{}.shard{}".format(w.name, i), out(wide).scale_by(out(at_)), raw(dtype.bf16), internal = True))
    parts.append(tensor(w.name, concat(0, [out("{}.shard{}".format(w.name, i)) for i in range(len(shards))]), raw(dtype.bf16), shape = w.shape))
    b.extend(parts)

def read(b, s, c, layout):
    probing = not b.reads_weights
    norm = norm_of(layout)
    trunk = lambda tail: layout.trunk + tail
    num_experts = s.layers[0].mlp.gate.shape[0]

    b.read(s.embed, trunk("embed_tokens.weight"))
    b.read(s.head, layout.head)

    for l, w in enumerate(s.layers):
        n = lambda tail: trunk("layers.{}.{}".format(l, tail))
        read_layer(reader(b, w, None), w.attn != None, n, layout, norm, c, num_experts, probing)

    # The draft head, the part `mtp`: one layer, its attention without an
    # indexer, and its own mixer.
    mtp = getattr(s, "mtp", None)
    if hasattr(s, "mtp") and (probing or mtp != None):
        r = reader(b, mtp, "mtp")
        n = lambda tail: "mtp." + tail
        r.tensor("norm_embed.w", n("pre_fc_norm_embedding.weight"))
        r.tensor("norm_hidden.w", n("pre_fc_norm_hidden.weight"))
        r.tensor("fc_embed", n("fc_embedding.weight"))
        fc = n("fc_hidden.weight")
        r.expr("fc_hidden", fc, lambda: concat(0, [src(fc) for _ in range(c.streams)]))
        block = reader(b, at_path(mtp, "block"), "mtp")
        read_layer(block, True, lambda tail: "mtp.layers.0." + tail, layout, norm, c, num_experts, probing, indexed = False)
        read_mixer(r, "mixer.", norm, n("hyper_connection_mixer"), c, False, probing)

    if hasattr(s, "tower"):
        read_tower(b, s.tower, layout.tower, layout.mlx)

    p = s.ple
    n = lambda tail: trunk("layers.{}.ple.{}".format(c.ple_layer, tail))
    shards = [n("ple_embedding.ngram_embedding.{}.weight".format(layout.shard.format(i))) for i in range(c.ple_split_parts)]
    table_scale = n("ple_embedding.ngram_embedding.weight_scale")
    if probing:
        # Every shard's codes lie under the one scale beside them.
        b.reads_leaf(p.table, shards, yields = dtype.e4m3tensor if has(table_scale) else None)
    elif has(table_scale):
        read_e4m3_table(b, p.table, shards, table_scale)
    elif layout.shard == "{}":
        # One table a head, each its prime's rows, the model's padding
        # to a round count left off.
        heads = (c.ple_ngram - 1) * c.ple_heads_per_ngram
        tables = [n("ple_embedding.ngram_embedding.{}.weight".format(i)) for i in range(heads)]
        b.read_concat_padded(p.table, tables)
    else:
        b.read_concat(p.table, shards)
    b.read(p.key_proj, n("key_proj.weight"))
    b.read(p.value_proj, n("value_proj.weight"))
    for leg in ["norm_key", "norm_query", "norm_conv"]:
        b.read_expr(getattr(p, leg).w, norm(n(leg + ".weight")))
    b.read_expr(p.conv.w, squeezed(n("conv1d.weight")))

    read_mixer(reader(b, s, None), "mixer.", norm, trunk("hyper_connection_mixer"), c, False, probing)

def checkpoints(b, s, m):
    c = m.dims
    # Qwen 4's release holds its ranks, and no `tokenizer.json` beside them.
    b.read_tokenizer(s.tokenizer, ["tokenizer.json", "tiktoken.model"])
    layers = len(s.layers)

    def format(layout):
        return checkpoint(
            layout.kind,
            recognizes = recognizes(c, layers, layout),
            extra = lambda b, s: read(b, s, c, layout),
        )

    return [format(layout) for layout in LAYOUTS]
