# How a release of the dino3 family is read onto the program
# `models/dino3.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "flattened")

def read_ln(b, ln, stem):
    b.read(ln.w, stem + ".weight")
    b.read(ln.bias, stem + ".bias")

def read_b(b, proj, stem):
    b.read(proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_timm(b, s, c):
    """timm's DINOv3: `patch_embed.proj`, `cls_token`, `reg_token`,
    `blocks.{l}`, `norm`; a SwiGLU MLP as `mlp.w12`/`mlp.w3`,
    `mlp.fc1_g`/`mlp.fc1_x`/`mlp.fc2` or `mlp.fc1`/`mlp.fc2`."""
    pw = "patch_embed.proj.weight"
    b.read_expr(s.stem.proj.w, src(pw).transmute(s.stem.proj.w.shape, stored(pw)))
    b.read(s.stem.proj.bias, "patch_embed.proj.bias")
    enc = s.encoder
    b.read_expr(enc.cls_token, flattened("cls_token", [c.hidden]))
    b.read_expr(enc.reg_token, flattened("reg_token", [c.num_register_tokens, c.hidden]))
    for l, w in enumerate(enc.blocks):
        bp = "blocks.{}.".format(l)
        read_ln(b, w.norm1, bp + "norm1")
        b.read(w.qkv, bp + "attn.qkv.weight")
        read_b(b, w.proj, bp + "attn.proj")
        b.read(w.gamma_1, bp + "gamma_1")
        read_ln(b, w.norm2, bp + "norm2")
        # While probed, every spelling: the checkpoint holds one.
        probing = not b.reads_weights
        w12 = has(bp + "mlp.w12.weight")
        apart = not w12 and has(bp + "mlp.fc1_g.weight")
        if probing or w12:
            read_b(b, w.mlp.fc1, bp + "mlp.w12")
            read_b(b, w.mlp.fc2, bp + "mlp.w3")
        if probing or apart:
            # timm's own SwiGLU: the gate and the value apart.
            legs = [bp + "mlp.fc1_g", bp + "mlp.fc1_x"]
            b.read_concat(w.mlp.fc1.w, [leg + ".weight" for leg in legs])
            b.read_concat(w.mlp.fc1.bias, [leg + ".bias" for leg in legs])
            read_b(b, w.mlp.fc2, bp + "mlp.fc2")
        if probing or not (w12 or apart):
            read_b(b, w.mlp.fc1, bp + "mlp.fc1")
            read_b(b, w.mlp.fc2, bp + "mlp.fc2")
        b.read(w.gamma_2, bp + "gamma_2")
    read_ln(b, enc.norm, "norm")

def recognizes(c):
    """Whether the checkpoint holds timm's DINOv3, its MLP's kind as `c`
    states it."""
    if not (has("patch_embed.proj.weight") and has("blocks.0.gamma_1") and has("blocks.0.attn.qkv.weight") and has("reg_token")):
        return False
    swi = has("blocks.0.mlp.w12.weight") or has("blocks.0.mlp.fc1_g.weight") or (
        has("blocks.0.mlp.fc1.weight") and shape("blocks.0.mlp.fc1.weight")[0] == 2 * c.inter
    )
    return c.use_swiglu == swi

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: recognizes(c),
            extra = lambda b, s: read_timm(b, s, c),
        ),
    ]
