# How a release of Qwen3-VL is read onto the program `models/qwen3_vl.poem`
# makes: Hugging Face safetensors (the trunk under `model.language_model.`, the
# ViT under `model.visual.`, block FP8 where the release stores it) and
# mlx_vlm's conversion (`language_model.model.` and `vision_tower.`, the patch
# convolution channels last). Each weight is read under its canonical name, the
# path of its field in the model's state.

load("./lib/codec.star", "flattened", "kept", "land", "read_bank", "read_expr", "read_fused", "read_tensor", "read_weight")

def pick(m, f):
    return getattr(m, f) if m != None else None

def read_tower(b, t, visual, channels_last):
    """The tower `t` (None where the part is cut) from `visual`; its patch
    convolution channels last where `channels_last` (mlx_vlm's)."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    weight = lambda w, name: read_weight(b, w, name, part = "vision")
    v = lambda leaf: visual + leaf

    def biased(m, stem):
        weight(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def ln(m, stem):
        tensor(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def merger(mg, stem):
        ln(pick(mg, "norm"), stem + ".norm")
        biased(pick(mg, "fc1"), stem + ".linear_fc1")
        biased(pick(mg, "fc2"), stem + ".linear_fc2")

    patch = v("patch_embed.proj.weight")
    pe = pick(pick(t, "patch_embed"), "w")

    def patch_embed():
        flat = flattened(patch, pe.shape)
        if channels_last:
            # mlx_vlm stores the convolution [out, t, h, w, channels]; the
            # tower reads transformers' [out, channels, t, h, w].
            channels = shape(patch)[-1]
            per = pe.shape[1] // channels
            flat = flat.gather(1, [j * channels + ch for ch in range(channels) for j in range(per)])
        return flat

    read_expr(b, pe, patch, patch_embed, part = "vision")
    tensor(pick(pick(t, "patch_embed"), "bias"), v("patch_embed.proj.bias"))
    tensor(pick(t, "pos_embed"), v("pos_embed.weight"))
    for i, blk in enumerate(t.blocks if t != None else []):
        bn = lambda leaf: v("blocks.{}.{}".format(i, leaf))
        ln(blk.norm1, bn("norm1"))
        biased(blk.qkv, bn("attn.qkv"))
        biased(blk.proj, bn("attn.proj"))
        ln(blk.norm2, bn("norm2"))
        biased(blk.fc1, bn("mlp.linear_fc1"))
        biased(blk.fc2, bn("mlp.linear_fc2"))
    for i, dm in enumerate(t.deepstack if t != None else []):
        merger(dm, v("deepstack_merger_list.{}".format(i)))
    merger(pick(t, "merger"), v("merger"))

def transposed(name, count, at, width, rows, cols, enc):
    """The stacked `[experts, cols, ...]` tensor `name`, each expert's
    columns `[at, at + width)` (all of them where `width` is None) laid
    `[rows, cols]`: Transformers' transposed bank as a routed bank's, the
    whole bank transposed at once."""
    whole = src(name)
    if width != None:
        whole = whole.slice(2, at, width)
    return whole.permute([count, cols, rows], [0, 2, 1], enc)

def transposed_each(b, w, name, count, at, width, rows, cols, enc):
    """[`transposed`], an expert at a time: each expert's leg transposed as
    a tensor of its own (a transpose lowers on one plane, not within a
    join), the bank their join."""
    parts = []
    for e in range(count):
        p = src(name).slice(0, e, 1)
        if width != None:
            p = p.slice(2, at, width)
        own = "{}.{}".format(w.name, e)
        p = p.transmute([cols, rows], enc).permute([cols, rows], [1, 0], enc)
        b.push(tensor(own, p, enc, shape = [rows, cols], internal = True))
        parts.append(out(own))
    return concat(0, parts).transmute([count, rows, cols], enc)

def transposed_fp8(b, c, f, gu, dn, count):
    """The routed banks of a block-FP8 release stored fused and transposed
    (Qwen3-VL-30B-A3B-Instruct-FP8): `gate_up_proj` `[experts, hidden,
    2 * inter]` and `down_proj` `[experts, inter, hidden]` e4m3, each beside
    its `_scale_inv` f32 factors a 128-square block. Each leg's codes and
    its factors are transposed alike; kept, they land as the release's own
    FP8, else dequantized and read at the bank's dtype."""
    h, i = c.hidden, c.inter
    # Joined, gate and up are each expert's stored `[hidden, 2 * inter]`
    # transposed whole, gate's rows then up's.
    j = joined(f.gate.name)
    if j != None and j.legs == [f.gate.name, f.up.name]:
        legs = [(join([f.gate, f.up], j.name, axis = 1), gu, 0, None, h)]
    else:
        legs = [(f.gate, gu, 0, i, h), (f.up, gu, i, i, h)]
    legs.append((f.down, dn, 0, None, i))
    for w, name, at, width, cols in legs:
        rows = w.shape[1]
        if shape(name + "_scale_inv") != [count, (shape(name)[1] + 127) // 128, (shape(name)[2] + 127) // 128]:
            fail("`{}`: `{}` holds FP8 codes whose block factors `{}_scale_inv` are not one a 128-square block".format(w.name, name, name))
        codes = transposed_each(b, w, name, count, at, width, rows, cols, encoding(dtype.e4m3))
        factors = transposed(name + "_scale_inv", count, at // 128, None if width == None else width // 128, rows // 128, cols // 128, encoding(dtype.f32))
        if kept(w):
            b.extend([
                tensor(w.name, codes, encoding(dtype.e4m3), shape = list(w.shape)),
                tensor(scales_name(w.name), factors, encoding(dtype.f32), shape = [count, rows // 128, cols // 128]),
            ])
        else:
            flat, blocks = [count * rows, cols], [count * rows // 128, cols // 128]
            f32 = raw(dtype.f32)
            b.extend([
                tensor(w.name + ".codes", codes, encoding(dtype.e4m3), shape = list(w.shape), internal = True),
                tensor(w.name + ".factors", factors, f32, shape = [count, rows // 128, cols // 128], internal = True),
                tensor(w.name + ".f32", out(w.name + ".codes").transmute(flat, encoding(dtype.e4m3)).cast(f32), f32, shape = flat, internal = True),
                tensor(w.name + ".scaled", out(w.name + ".f32").scale_by(out(w.name + ".factors").transmute(blocks, f32)), f32, shape = flat, internal = True),
                tensor(w.name + ".bf16", out(w.name + ".scaled").cast(raw(dtype.bf16)), raw(dtype.bf16), shape = flat, internal = True),
            ])
            land(b, w, out(w.name + ".bf16").transmute(list(w.shape), raw(dtype.bf16)))

def read_moe(b, c, f, n):
    """A routed MLP `f`: expert by expert where the release stores them so
    (or `f` keeps its codes); else the banks a release stores fused, gate
    and up joined along their rows, or Transformers' transposed `[experts,
    in, out]`."""
    read_weight(b, f.router, n("mlp.gate.weight"))
    count = f.gate.shape[0]
    probing = not b.reads_weights
    gu = n("mlp.experts.gate_up_proj")
    dn = n("mlp.experts.down_proj")
    split = probing or has(n("mlp.experts.0.gate_proj.weight")) or (kept(f.gate) and not has(gu))
    if not probing and not split and stored(gu) == raw(dtype.e4m3):
        transposed_fp8(b, c, f, gu, dn, count)
        return
    if split:
        e = lambda i, s: n("mlp.experts.{}.{}.weight".format(i, s))
        read_bank(b, f.gate, [[e(i, "gate_proj")] for i in range(count)])
        read_bank(b, f.up, [[e(i, "up_proj")] for i in range(count)])
        read_bank(b, f.down, [[e(i, "down_proj")] for i in range(count)])
    if probing or not split:
        if probing or shape(gu)[1] == 2 * c.inter:
            read_fused(b, [f.gate, f.up], gu, axis = 1)
            read_tensor(b, f.down, dn)
        if probing or shape(gu)[1] != 2 * c.inter:
            def permuted(name, at, width, rows, cols):
                enc = stored(name)
                parts = []
                for e in range(count):
                    p = src(name).slice(0, e, 1)
                    if width != None:
                        p = p.slice(2, at, width)
                    parts.append(p.permute([1, rows, cols], [0, 2, 1], enc))
                return concat(0, parts)

            read_expr(b, f.gate, gu, lambda: permuted(gu, 0, c.inter, c.hidden, c.inter))
            read_expr(b, f.up, gu, lambda: permuted(gu, c.inter, c.inter, c.hidden, c.inter))
            read_expr(b, f.down, dn, lambda: permuted(dn, 0, None, c.inter, c.hidden))

def read_safetensors(b, s, c, lm, head, visual, channels_last):
    read_weight(b, s.embed, lm + "embed_tokens.weight")
    b.read(s.final_norm.w, lm + "norm.weight")
    if s.head != None:
        read_weight(b, s.head, head)
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}layers.{}.{}".format(lm, l, leaf)
        b.read(w.attn_norm.w, n("input_layernorm.weight"))
        b.read(w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, w.attn.q_proj, n("self_attn.q_proj.weight"), quantized = "read")
        read_weight(b, w.attn.k_proj, n("self_attn.k_proj.weight"), quantized = "read")
        read_weight(b, w.attn.v_proj, n("self_attn.v_proj.weight"), quantized = "read")
        read_weight(b, w.attn.o_proj, n("self_attn.o_proj.weight"), quantized = "read")
        b.read(w.attn.q_norm.w, n("self_attn.q_norm.weight"))
        b.read(w.attn.k_norm.w, n("self_attn.k_norm.weight"))
        if c.routed:
            read_moe(b, c, w.mlp, n)
        else:
            read_weight(b, w.mlp.gate, n("mlp.gate_proj.weight"), quantized = "read")
            read_weight(b, w.mlp.up, n("mlp.up_proj.weight"), quantized = "read")
            read_weight(b, w.mlp.down, n("mlp.down_proj.weight"), quantized = "read")
    read_tower(b, s.tower, visual, channels_last)

def read_mlx(b, s, c):
    # A quantized release lands as the deployment that keeps its codes, not
    # widened into a bf16 one.
    q = "language_model.model.layers.0.self_attn.q_proj"
    if b.reads_weights and has(q + ".scales") and s.layers[0].attn.q_proj.dtype == dtype.bf16:
        fail("`{}` is stored quantized; this deployment would widen it to bf16".format(q + ".weight"))
    read_safetensors(b, s, c, "language_model.model.", "language_model.lm_head.weight", "vision_tower.", True)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.language_model.layers.0.self_attn.q_norm.weight") and has("model.visual.patch_embed.proj.weight"),
            extra = lambda b, s: read_safetensors(b, s, c, "model.language_model.", "lm_head.weight", "model.visual.", False),
        ),
        # mlx_vlm's conversion: `language_model.model.` and `vision_tower.`
        # names, the patch convolution channels last.
        checkpoint(
            "mlx",
            recognizes = lambda ckpt: has("language_model.model.layers.0.self_attn.q_norm.weight") and has("vision_tower.patch_embed.proj.weight"),
            extra = lambda b, s: read_mlx(b, s, c),
        ),
    ]
