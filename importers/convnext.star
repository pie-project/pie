# How a release of the convnext family is read onto the program
# `models/convnext.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

def read_ln(b, ln, stem):
    b.read(ln.w, stem + ".weight")
    b.read(ln.bias, stem + ".bias")

def read_b(b, proj, stem):
    b.read(proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_conv(b, cv, stem):
    w = stem + ".weight"
    b.read_expr(cv.w, src(w).transmute(cv.w.shape, stored(w)))
    b.read(cv.bias, stem + ".bias")

def read_timm(b, s):
    """timm's: `stem.{0,1}`, `stages.{s}.blocks.{b}`, `head.{norm,fc}`."""
    bb = s.backbone
    read_conv(b, bb.stem_conv, "stem.0")
    read_ln(b, bb.stem_norm, "stem.1")
    for si, stage in enumerate(bb.stages):
        if stage.down_norm != None:
            read_ln(b, stage.down_norm, "stages.{}.downsample.0".format(si))
            read_conv(b, stage.down_conv, "stages.{}.downsample.1".format(si))
        for bi, blk in enumerate(stage.blocks):
            bp = "stages.{}.blocks.{}.".format(si, bi)
            read_conv(b, blk.dw, bp + "conv_dw")
            read_ln(b, blk.norm, bp + "norm")
            read_b(b, blk.pw1, bp + "mlp.fc1")
            read_b(b, blk.pw2, bp + "mlp.fc2")
            b.read(blk.gamma, bp + "gamma")
    read_ln(b, s.head.head_norm, "head.norm")
    read_b(b, s.head.classifier, "head.fc")

def read_hf(b, s, p):
    """Transformers': `embeddings`, `encoder.stages.{s}.layers.{b}`,
    `layernorm` under `p` (`convnext.` or none), `classifier`."""
    bb = s.backbone
    read_conv(b, bb.stem_conv, p + "embeddings.patch_embeddings")
    read_ln(b, bb.stem_norm, p + "embeddings.layernorm")
    for si, stage in enumerate(bb.stages):
        if stage.down_norm != None:
            read_ln(b, stage.down_norm, "{}encoder.stages.{}.downsampling_layer.0".format(p, si))
            read_conv(b, stage.down_conv, "{}encoder.stages.{}.downsampling_layer.1".format(p, si))
        for bi, blk in enumerate(stage.blocks):
            bp = "{}encoder.stages.{}.layers.{}.".format(p, si, bi)
            read_conv(b, blk.dw, bp + "dwconv")
            read_ln(b, blk.norm, bp + "layernorm")
            read_b(b, blk.pw1, bp + "pwconv1")
            read_b(b, blk.pw2, bp + "pwconv2")
            b.read(blk.gamma, bp + "layer_scale_parameter")
    read_ln(b, s.head.head_norm, p + "layernorm")
    read_b(b, s.head.classifier, "classifier")

def recognizes_timm(c):
    if not (has("stem.0.weight") and has("stages.0.blocks.0.conv_dw.weight") and has("head.fc.weight")):
        return False
    last_s2 = "stages.2.blocks.{}.conv_dw.weight".format(c.depths[2] - 1)
    next_s2 = "stages.2.blocks.{}.conv_dw.weight".format(c.depths[2])
    return has(last_s2) and not has(next_s2) and shape("stem.0.weight")[0] == c.dims[0]

def recognizes_hf(c, p):
    if not (
        has(p + "embeddings.patch_embeddings.weight")
        and has(p + "encoder.stages.0.layers.0.dwconv.weight")
        and has("classifier.weight")
    ):
        return False
    last_s2 = "{}encoder.stages.2.layers.{}.dwconv.weight".format(p, c.depths[2] - 1)
    next_s2 = "{}encoder.stages.2.layers.{}.dwconv.weight".format(p, c.depths[2])
    return (
        has(last_s2)
        and not has(next_s2)
        and shape(p + "embeddings.patch_embeddings.weight")[0] == c.dims[0]
    )

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: recognizes_timm(c),
            extra = lambda b, s: read_timm(b, s),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: recognizes_hf(c, "convnext."),
            extra = lambda b, s: read_hf(b, s, "convnext."),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: not has("convnext.embeddings.patch_embeddings.weight") and recognizes_hf(c, ""),
            extra = lambda b, s: read_hf(b, s, ""),
        ),
    ]
