# How a release names the FastConformer pieces `models/lib/conformer.poem`
# makes (Parakeet, Nemotron ASR, Cohere Transcribe): its subsampler, its
# conformer layers (by Transformers' names or NeMo's) and their BatchNorms.

load("./codec.star", "read_expr")

# A subsampler's convolutions, by the field names `subsampler` gives them
# (`models/lib/conformer.poem`'s `CONVS`).
CONVS = ["conv0", "dw0", "pw0", "dw1", "pw1"]

def read_biased(b, proj, stem):
    b.read(proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_conv(b, cv, stem, biased = True):
    """A convolution of one spatial axis (or of none), read flat."""
    name = stem + ".weight"
    read_expr(b, cv.w, name, lambda: src(name).transmute(cv.w.shape, stored(name)))
    if biased:
        b.read(cv.bias, stem + ".bias")

def read_subsampler(b, s, stems, names = CONVS, channels_last = False):
    """The five convolutions of a `subsampler` from `stems`. A release slides
    its 3x3 kernels over frames by bands, `[out, in, kt, kf]` (MLX's
    `[out, kt, kf, in]`, `channels_last`); the grid is bands by frames, so
    each is read transposed."""
    for field, stem in zip(names, stems):
        cv = getattr(s, field)
        name = stem + ".weight"
        out, cols = cv.w.shape
        k = 1 if field in (names[2], names[4]) else 3
        ch = cols // (k * k)
        held = [out, k, k, ch] if channels_last else [out, ch, k, k]
        axes = [0, 3, 2, 1] if channels_last else [0, 1, 3, 2]
        read_expr(b, cv.w, name, lambda: src(name).permute(held, axes, stored(name)).transmute(cv.w.shape, stored(name)))
        b.read(cv.bias, stem + ".bias")

def read_pointwise(b, proj, stem, biased = False):
    """A projection stored as a 1-wide convolution."""
    name = stem + ".weight"
    w = proj.w if biased else proj
    read_expr(b, w, name, lambda: src(name).transmute(w.shape, stored(name)))
    if biased:
        b.read(proj.bias, stem + ".bias")

def read_bn_rstd(b, w, var_name):
    """A BatchNorm's reciprocal root of its running variance (eps 1e-5)."""
    if not b.reads_weights:
        b.reads_leaf(w, var_name)
        return
    held = stored(var_name)
    shape = w.shape
    ve = w.name + ".ve"
    rs = w.name + ".rs"
    b.push(tensor(ve, src(var_name).bias(1e-5), held, shape = shape, internal = True))
    b.push(tensor(rs, out(ve).unary("rsqrt"), held, shape = shape, internal = True))
    want = encoding(w.dtype)
    b.push(tensor(w.name, out(rs) if want == held else out(rs).cast(want), want, shape = shape))

def read_zero_bias(b, bias):
    """A bias the checkpoint holds none of: zeros."""
    if not b.reads_weights:
        return
    want = encoding(bias.dtype)
    b.push(tensor(bias.name, fill(0.0, bias.shape, raw(want.raw)), want, shape = bias.shape))

# How a checkpoint names a conformer layer's attention: its q, k, v and out
# projections, the projection of the relative positions and the two biases.
ATTN_HF = ["q_proj", "k_proj", "v_proj", "o_proj", "relative_k_proj", "bias_u", "bias_v"]
ATTN_NEMO = ["linear_q", "linear_k", "linear_v", "linear_out", "linear_pos", "pos_bias_u", "pos_bias_v"]

def read_conformer_layer(b, layer, p, attn, conv_norm, biased = False):
    """One conformer layer under `p(leaf)`: its attention named as `attn`
    (`ATTN_HF`, `ATTN_NEMO`) and its convolution's norm under `conv_norm`."""
    proj = (lambda w, stem: read_biased(b, w, stem)) if biased else (lambda w, stem: b.read(w, stem + ".weight"))
    read_biased(b, layer.ff1.norm, p("norm_feed_forward1"))
    proj(layer.ff1.linear1, p("feed_forward1.linear1"))
    proj(layer.ff1.linear2, p("feed_forward1.linear2"))
    read_biased(b, layer.norm_attn, p("norm_self_att"))
    for w, name in [(layer.q, attn[0]), (layer.k, attn[1]), (layer.v, attn[2]), (layer.out, attn[3])]:
        proj(w, p("self_attn." + name))
    b.read(layer.rel_k, p("self_attn." + attn[4] + ".weight"))
    b.read(layer.bias_u, p("self_attn." + attn[5]))
    b.read(layer.bias_v, p("self_attn." + attn[6]))
    read_biased(b, layer.conv.norm, p("norm_conv"))
    read_pointwise(b, layer.conv.pw1, p("conv.pointwise_conv1"), biased = biased)
    read_conv(b, layer.conv.dw, p("conv.depthwise_conv"), biased = biased)
    if hasattr(layer.conv, "bn_rstd"):
        b.read(layer.conv.bn_weight, p(conv_norm + ".weight"))
        b.read(layer.conv.bn_bias, p(conv_norm + ".bias"))
        b.read(layer.conv.bn_mean, p(conv_norm + ".running_mean"))
        read_bn_rstd(b, layer.conv.bn_rstd, p(conv_norm + ".running_var"))
    else:
        read_biased(b, layer.conv.conv_norm, p(conv_norm))
    read_pointwise(b, layer.conv.pw2, p("conv.pointwise_conv2"), biased = biased)
    read_biased(b, layer.ff2.norm, p("norm_feed_forward2"))
    proj(layer.ff2.linear1, p("feed_forward2.linear1"))
    proj(layer.ff2.linear2, p("feed_forward2.linear2"))
    read_biased(b, layer.norm_out, p("norm_out"))
