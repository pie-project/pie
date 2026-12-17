# How a release of the depth_anything2 family is read onto the program
# `models/depth_anything2.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "flattened")

def read_ln(b, ln, stem):
    b.read(ln.w, stem + ".weight")
    b.read(ln.bias, stem + ".bias")

def read_b(b, proj, stem):
    b.read(proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_conv(b, cv, stem):
    w = stem + ".weight"
    b.read_expr(cv.w, src(w).transmute(cv.w.shape, stored(w)))
    if cv.bias != None:
        b.read(cv.bias, stem + ".bias")

def read_deconv(b, ct, stem, in_ch, out_ch, factor):
    w = stem + ".weight"
    b.read_expr(
        ct.proj,
        src(w).permute([in_ch, out_ch, factor, factor], [1, 2, 3, 0], stored(w)).transmute([out_ch * factor * factor, in_ch], stored(w)),
    )
    b.read(ct.bias, stem + ".bias")

def read_res_unit(b, ru, stem):
    read_conv(b, ru.conv1, stem + ".convolution1")
    read_conv(b, ru.conv2, stem + ".convolution2")

def read_hf(b, s, c):
    """Transformers' `DepthAnythingForDepthEstimation`: `backbone.`,
    `neck.reassemble_stage.`, `neck.convs.`, `neck.fusion_stage.`,
    `head.conv{1,2,3}`."""
    max_pos = 1 + c.grid_side * c.grid_side
    read_conv(b, s.stem.proj, "backbone.embeddings.patch_embeddings.projection")
    enc = s.encoder
    b.read_expr(enc.cls_token, flattened("backbone.embeddings.cls_token", [c.hidden]))
    b.read_expr(enc.pos_embed, flattened("backbone.embeddings.position_embeddings", [max_pos, c.hidden]))
    for l, w in enumerate(enc.layers):
        n = lambda leaf: "backbone.encoder.layer.{}.{}".format(l, leaf)
        read_ln(b, w.norm1, n("norm1"))
        read_b(b, w.q, n("attention.attention.query"))
        read_b(b, w.k, n("attention.attention.key"))
        read_b(b, w.v, n("attention.attention.value"))
        read_b(b, w.o, n("attention.output.dense"))
        b.read(w.ls1, n("layer_scale1.lambda1"))
        read_ln(b, w.norm2, n("norm2"))
        read_b(b, w.fc1, n("mlp.fc1"))
        read_b(b, w.fc2, n("mlp.fc2"))
        b.read(w.ls2, n("layer_scale2.lambda1"))
    read_ln(b, enc.layernorm, "backbone.layernorm")
    d = s.dpt
    nh = c.neck_hidden
    for i in range(4):
        read_conv(b, d.reassemble_proj[i], "neck.reassemble_stage.layers.{}.projection".format(i))
        read_conv(b, d.convs[i], "neck.convs.{}".format(i))
    read_deconv(b, d.resize0, "neck.reassemble_stage.layers.0.resize", nh[0], nh[0], 4)
    read_deconv(b, d.resize1, "neck.reassemble_stage.layers.1.resize", nh[1], nh[1], 2)
    read_conv(b, d.resize3, "neck.reassemble_stage.layers.3.resize")
    for i, fl in enumerate(d.fusion):
        fp = "neck.fusion_stage.layers.{}.".format(i)
        if fl.res1 != None:
            read_res_unit(b, fl.res1, fp + "residual_layer1")
        read_res_unit(b, fl.res2, fp + "residual_layer2")
        read_conv(b, fl.proj, fp + "projection")
    read_conv(b, d.head_conv1, "head.conv1")
    read_conv(b, d.head_conv2, "head.conv2")
    read_conv(b, d.head_conv3, "head.conv3")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("backbone.embeddings.patch_embeddings.projection.weight")
                and has("neck.reassemble_stage.layers.0.projection.weight")
                and has("head.conv1.weight")
            ),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
