# How a release of the Wav2Vec2 family (and WavLM) is read onto the program
# `models/wav2vec2.poem` makes: Transformers' safetensors, the model under its
# base model's name or at the root.

load("./lib/codec.star", "read_expr")

def prefix():
    """Where a checkpoint keeps the model: under its base model's name, or at
    the root."""
    if has("wav2vec2.feature_projection.projection.weight"):
        return "wav2vec2."
    if has("wavlm.feature_projection.projection.weight"):
        return "wavlm."
    return ""

def push_weight_norm(b, v, g, name, shape, want):
    """Pushes `name`, the kernel `g * v / ‖v‖` of shape `shape` [out, in,
    taps] at the encoding `want`, the norm over each tap's out x in: `v`
    over its norm, then times `g`, each tap's factor scaling its block;
    every step held in f32."""
    F32 = raw(dtype.f32)
    taps = [1, 1, shape[2]]
    f32_of = lambda n: src(n) if stored(n) == F32 else src(n).cast(F32)
    b.push(tensor(name + ".v32", f32_of(v), F32, shape = shape, internal = True))
    b.push(tensor(name + ".g32", f32_of(g), F32, shape = taps, internal = True))
    b.push(tensor(name + ".sq", out(name + ".v32").unary("square"), F32, shape = shape, internal = True))
    b.push(tensor(name + ".ss", out(name + ".sq").sum([0, 1]), F32, shape = taps, internal = True))
    b.push(tensor(name + ".rnorm", out(name + ".ss").unary("rsqrt"), F32, shape = taps, internal = True))
    b.push(tensor(name + ".unit", out(name + ".v32").scale_by(out(name + ".rnorm")), F32, shape = shape, internal = True))
    w32 = name + ".w32" if want != F32 else name
    b.push(tensor(w32, out(name + ".unit").scale_by(out(name + ".g32")), F32, shape = shape, internal = True))
    if want != F32:
        b.push(tensor(name, out(w32).cast(want), want, shape = shape, internal = True))

def read_hf(b, s, c):
    def biased(proj, stem):
        b.read(proj.w, stem + ".weight")
        b.read(proj.bias, stem + ".bias")

    def conv1d(cv, stem, with_bias):
        name = stem + ".weight"
        read_expr(b, cv.w, name, lambda: src(name).transmute(cv.w.shape, stored(name)))
        if with_bias:
            b.read(cv.bias, stem + ".bias")

    p = prefix()
    fe = s.frontend
    for i, cv in enumerate(fe.convs):
        cp = "{}feature_extractor.conv_layers.{}.".format(p, i)
        conv1d(cv, cp + "conv", c.conv_bias)
        if c.feat_norm == "layer":
            biased(fe.lns[i], cp + "layer_norm")
        elif i == 0:
            b.read(fe.gn0_w, cp + "layer_norm.weight")
            b.read(fe.gn0_b, cp + "layer_norm.bias")

    biased(fe.feat_norm, p + "feature_projection.layer_norm")
    biased(fe.feat_proj, p + "feature_projection.projection")

    # The position convolution's kernel: stored whole (`.weight`), or as the
    # release's weight norm left it, its direction `v` and magnitude `g`
    # (`weight_v`/`weight_g`, or torch's parametrization `original1`/
    # `original0`), the kernel `g * v / ‖v‖` with the norm over each tap's
    # out x in (torch's `weight_norm(dim = 2)`); while probed, each name it
    # may be read from.
    pos_stem = p + "encoder.pos_conv_embed.conv"
    pairs = [
        (pos_stem + ".weight", None),
        (pos_stem + ".weight_v", pos_stem + ".weight_g"),
        (pos_stem + ".parametrizations.weight.original1", pos_stem + ".parametrizations.weight.original0"),
    ]
    held = [pair for pair in pairs if has(pair[0])]
    pos_v, pos_g = held[0] if held else pairs[-1]
    names = [n for pair in pairs for n in pair if n != None] if not b.reads_weights else [n for n in [pos_v, pos_g] if n != None]
    pos_b = pos_stem + ".bias"
    g_ch = c.hidden // c.conv_pos_groups
    normed = pos_g != None and b.reads_weights
    if normed:
        # The kernel computed whole, then each group's rows landed as its
        # convolution's weight.
        kernel = "wav2vec2.pos_conv.kernel"
        want = encoding(fe.pos_conv.convs[0].w.dtype)
        push_weight_norm(b, pos_v, pos_g, kernel, [c.hidden, g_ch, c.conv_pos_kernel], want)
    for i, cv in enumerate(fe.pos_conv.convs):
        if normed:
            b.push(tensor(cv.w.name, out(kernel).slice(0, i * g_ch, g_ch).transmute(cv.w.shape, want), want, shape = cv.w.shape))
        else:
            read_expr(b, cv.w, names, lambda: src(pos_v).slice(0, i * g_ch, g_ch).transmute(cv.w.shape, stored(pos_v)))
        read_expr(b, cv.bias, pos_b, lambda: src(pos_b).slice(0, i * g_ch, g_ch))

    enc = s.encoder
    biased(enc.enc_norm, p + "encoder.layer_norm")
    if enc.rel_bias != None:
        b.read(enc.rel_bias, p + "encoder.layers.0.attention.rel_attn_embed.weight")
    for l, layer in enumerate(enc.layers):
        lp = "{}encoder.layers.{}.".format(p, l)
        biased(layer.ln1, lp + "layer_norm")
        biased(layer.q, lp + "attention.q_proj")
        biased(layer.k, lp + "attention.k_proj")
        biased(layer.v, lp + "attention.v_proj")
        biased(layer.out, lp + "attention.out_proj")
        biased(layer.ln2, lp + "final_layer_norm")
        biased(layer.fc1, lp + "feed_forward.intermediate_dense")
        biased(layer.fc2, lp + "feed_forward.output_dense")
    if enc.ctc_head != None:
        biased(enc.ctc_head, "lm_head")

def recognizes(c):
    """Whether the checkpoint is a release of dimensions `c`: its CTC head
    and relative bias as `c` states them."""
    p = prefix()
    has_core = has(p + "feature_projection.projection.weight") and has(p + "encoder.pos_conv_embed.conv.bias")
    has_rel = has(p + "encoder.layers.0.attention.rel_attn_embed.weight")
    return has_core and (has("lm_head.weight") == c.has_ctc_head) and (has_rel == (c.rel_buckets > 0))

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    c = m.dims
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: recognizes(c),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
