# How a release of GLM-5.3-Flash is read onto the program
# `models/glm5_next.poem` makes: Transformers' names
# (`model.language_model.`, the tower under `model.visual.`, the draft head
# the layer after the last), the release's FP8 (128-square blocks beside
# `*_scale_inv`) or mlx's codes. The older package's overlay of an imported
# artifact (`aux.`) is no source a program reads: an artifact is refused
# until it can be. Each weight is read under its canonical name, the path of
# its field in the model's state.

load("./lib/codec.star", "bank", "dequantized", "flattened", "kept", "land", "product", "read_expr", "read_tensor", "read_weight", "squeezed")

# Reading a checkpoint: each weight from its tensor, as the release keeps it
# (`hf`, its FP8 dequantized where the deployment holds another dtype) or
# as mlx stores it.

def reader(hf):
    """How weights are read: from the release (`hf`) or mlx's codes."""
    return struct(hf = hf)

def one(b, r, w, name, part = None):
    """A weight as stored, or as its codec reads another encoding."""
    read_weight(b, w, name, quantized = "read", part = part)

def leg(b, r, w, name, part = None):
    """A projection the older package joins with its siblings: from the
    release, as stored where `w` keeps its encoding, else dequantized to
    bf16 and encoded to `w`'s dtype; from mlx, as stored."""
    if not b.reads_weights:
        b.reads_leaf(w, name)
        if part != None:
            b.reads_part(part, name)
        return
    if w == None:
        return
    if r.hf and kept(w):
        read_weight(b, w, name)
    elif r.hf and not (stored(name) == raw(dtype.bf16) and w.dtype == dtype.bf16):
        land(b, w, dequantized(b, name))
    else:
        b.read(w, name)

def bank_of(b, r, w, rows, part = None):
    """A routed bank `w`, an expert a row of `rows` (each the names its rows
    join from): as stored where it keeps the release's encoding, else each
    expert dequantized and stacked; mlx's codes stacked."""
    names = [n for row in rows for n in row]
    if not b.reads_weights:
        b.reads_leaf(w, names)
        if part != None:
            b.reads_part(part, names)
        return
    if w == None:
        return
    if not r.hf:
        # The importer's own: each expert's codes, scales and biases.
        b.read_stack(w, rows)
    elif kept(w):
        bank(b, w, rows)
    else:
        each = product(w.shape) // w.shape[0]

        def expert(names):
            legs = [dequantized(b, name) for name in names]
            return (concat(0, legs) if len(legs) > 1 else legs[0]).transmute([1, each], raw(dtype.bf16))

        land(b, w, concat(0, [expert(names) for names in rows]).transmute(w.shape, raw(dtype.bf16)))

def read_mla(b, r, n, a, part = None):
    for w, name in [
        (a.q_a_proj, "self_attn.q_a_proj.weight"),
        (a.q_b_proj, "self_attn.q_b_proj.weight"),
        (a.kv_a_proj, "self_attn.kv_a_proj_with_mqa.weight"),
        (a.kv_b_proj, "self_attn.kv_b_proj.weight"),
        (a.o_proj, "self_attn.o_proj.weight"),
    ]:
        one(b, r, w, n(name), part)
    ix = a.indexer
    for w, name in [
        (ix.wq_b, "self_attn.indexer.wq_b.weight"),
        (ix.wk, "self_attn.indexer.wk.weight"),
        (ix.weights_proj, "self_attn.indexer.weights_proj.weight"),
    ]:
        one(b, r, w, n(name), part)
    for w, name in [
        (a.q_a_norm.w, "self_attn.q_a_layernorm.weight"),
        (a.kv_a_norm.w, "self_attn.kv_a_layernorm.weight"),
        (ix.k_norm.w, "self_attn.indexer.k_norm.weight"),
        (ix.k_norm.bias, "self_attn.indexer.k_norm.bias"),
        (ix.kpool_ape, "self_attn.indexer.index_kpool_compress_ape"),
        (ix.kpool_gate, "self_attn.indexer.index_kpool_compress_gate"),
    ]:
        read_tensor(b, w, n(name), part = part)

def read_kda(b, r, n, k, c):
    for w, p in [(k.q, "q"), (k.k, "k"), (k.v, "v")]:
        leg(b, r, w, n("self_attn.{}_proj.weight".format(p)))
    convs = [n("self_attn.{}_conv1d.weight".format(p)) for p in ["q", "k", "v"]]
    read_expr(b, k.conv.w, convs, lambda: concat(0, [squeezed(name) for name in convs]))
    for w, name in [(k.f_a, "f_a_proj"), (k.f_b, "f_b_proj"), (k.g_a, "g_a_proj"), (k.g_b, "g_b_proj"), (k.b, "b_proj"), (k.o_proj, "o_proj")]:
        one(b, r, w, n("self_attn.{}.weight".format(name)))
    dt = n("self_attn.dt_bias")
    read_expr(b, k.dt_bias, dt, lambda: src(dt).transmute([c.kda_heads, c.kda_head_dim], encoding(dtype.f32)))
    read_tensor(b, k.a_log, n("self_attn.A_log"))
    read_tensor(b, k.o_norm, n("self_attn.o_norm.weight"))

def read_moe(b, r, n, f, part = None):
    count = f.gate.shape[0] if f.gate != None else 0
    read_tensor(b, f.router, n("mlp.gate.weight"), part = part)
    read_tensor(b, f.bias, n("mlp.gate.e_score_correction_bias"), part = part)
    for w, which in [(f.gate, "gate"), (f.up, "up"), (f.down, "down")]:
        bank_of(b, r, w, [[n("mlp.experts.{}.{}_proj.weight".format(e, which))] for e in range(count)], part)
    leg(b, r, f.shared.gate, n("mlp.shared_experts.gate_proj.weight"), part)
    leg(b, r, f.shared.up, n("mlp.shared_experts.up_proj.weight"), part)
    one(b, r, f.shared.down, n("mlp.shared_experts.down_proj.weight"), part)

def read_tower(b, r, t, c):
    v = lambda leaf: "model.visual." + leaf
    part = "vision"
    t_ = lambda w, name: read_tensor(b, w, v(name), part = part)
    patch_width = 3 * c.vision_temporal * c.vision_patch * c.vision_patch
    pe = v("patch_embed.proj.weight")
    read_expr(b, t.patch_embed.w if t != None else None, pe, lambda: flattened(pe, [c.vision_hidden, patch_width], broadcast = True), part = part)
    t_(t.patch_embed.bias if t != None else None, "patch_embed.proj.bias")
    if t == None:
        # Probed with the part cut: its first tensors name it.
        return
    for l, blk in enumerate(t.blocks):
        n = lambda leaf: "blocks.{}.{}".format(l, leaf)
        for w, name in [
            (blk.norm1.w, "norm1.weight"),
            (blk.qkv.w, "attn.qkv.weight"),
            (blk.qkv.bias, "attn.qkv.bias"),
            (blk.q_norm.w, "attn.q_norm.weight"),
            (blk.k_norm.w, "attn.k_norm.weight"),
            (blk.proj.w, "attn.proj.weight"),
            (blk.proj.bias, "attn.proj.bias"),
            (blk.norm2.w, "norm2.weight"),
            (blk.gate, "mlp.gate_proj.weight"),
            (blk.gate_bias, "mlp.gate_proj.bias"),
            (blk.up, "mlp.up_proj.weight"),
            (blk.up_bias, "mlp.up_proj.bias"),
            (blk.down, "mlp.down_proj.weight"),
            (blk.down_bias, "mlp.down_proj.bias"),
        ]:
            t_(w, n(name))
    t_(t.post_norm.w, "post_layernorm.weight")
    ds = v("downsample.weight")

    def downsample():
        vh, k = c.vision_hidden, c.vision_merge
        out = t.downsample.w.shape[0]
        flat = flattened(ds, [out, vh * k * k], broadcast = True)
        return flat.gather(1, [ch * k * k + kk for kk in range(k * k) for ch in range(vh)])

    read_expr(b, t.downsample.w, ds, downsample, part = part)
    t_(t.downsample.bias, "downsample.bias")
    mg = t.merger
    for w, name in [
        (mg.proj, "merger.proj.weight"),
        (mg.norm.w, "merger.post_projection_norm.weight"),
        (mg.norm.bias, "merger.post_projection_norm.bias"),
        (mg.gate, "merger.gate_proj.weight"),
        (mg.up, "merger.up_proj.weight"),
        (mg.down, "merger.down_proj.weight"),
    ]:
        t_(w, name)

def read_mtp(b, r, s, c):
    """The draft head, the layer after the last, as the part `mtp`: its
    fused `eh_proj` cut in two."""
    m = s.mtp
    n = lambda leaf: "model.language_model.layers.{}.{}".format(c.layers, leaf)
    part = "mtp"
    t = lambda w, name: read_tensor(b, w, n(name), part = part)
    t(m.enorm.w if m != None else None, "enorm.weight")
    t(m.hnorm.w if m != None else None, "hnorm.weight")
    eh = n("eh_proj.weight")
    read_expr(b, m.e_proj if m != None else None, eh, lambda: src(eh).slice(1, 0, c.hidden), part = part)
    read_expr(b, m.h_proj if m != None else None, eh, lambda: src(eh).slice(1, c.hidden, c.hidden), part = part)
    if m == None:
        return
    t(m.mixer_norm.w, "input_layernorm.weight")
    t(m.mlp_norm.w, "post_attention_layernorm.weight")
    read_mla(b, r, n, m.attn, part)
    read_moe(b, r, n, m.mlp, part)
    t(m.norm.w, "shared_head.norm.weight")

def read(b, s, c, r):
    one(b, r, s.embed, "model.language_model.embed_tokens.weight")
    read_tensor(b, s.final_norm.w, "model.language_model.norm.weight")
    one(b, r, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.language_model.layers.{}.{}".format(l, leaf)
        for x, name in [
            (w.attn_mix.scale, "hc_attn_scale"),
            (w.attn_mix.base, "hc_attn_base"),
            (w.attn_mix.dynamic, "hc_attn_fn"),
            (w.mlp_mix.scale, "hc_ffn_scale"),
            (w.mlp_mix.base, "hc_ffn_base"),
            (w.mlp_mix.dynamic, "hc_ffn_fn"),
            (w.mixer_norm.w, "input_layernorm.weight"),
            (w.mlp_norm.w, "post_attention_layernorm.weight"),
        ]:
            read_tensor(b, x, n(name))
        if hasattr(w.mixer, "q_a_proj"):
            read_mla(b, r, n, w.mixer)
        else:
            read_kda(b, r, n, w.mixer, c)
        if hasattr(w.mlp, "router"):
            read_moe(b, r, n, w.mlp)
        else:
            leg(b, r, w.mlp.gate, n("mlp.gate_proj.weight"))
            leg(b, r, w.mlp.up, n("mlp.up_proj.weight"))
            one(b, r, w.mlp.down, n("mlp.down_proj.weight"))
    if hasattr(s, "tower"):
        read_tower(b, r, s.tower, c)
    if hasattr(s, "mtp"):
        read_mtp(b, r, s, c)

def released():
    """Whether the checkpoint is the release's: its projections FP8 beside
    their block factors, not mlx's codes beside `.scales`."""
    return has("model.language_model.layers.0.mlp.gate_proj.weight_scale_inv")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: released(),
            extra = lambda b, s: read(b, s, c, reader(True)),
        ),
        checkpoint(
            "mlx",
            # Its streams' mix is its own: every multimodal release under
            # `model.language_model.` holds the table.
            recognizes = lambda ckpt: has("model.language_model.layers.0.hc_attn_base") and not released(),
            extra = lambda b, s: read(b, s, c, reader(False)),
        ),
    ]
