# How a release of the dino2 family is read onto the program
# `models/dino2.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "flattened")

def read_ln(b, ln, stem):
    b.read(ln.w, stem + ".weight")
    b.read(ln.bias, stem + ".bias")

def read_b(b, proj, stem):
    b.read(proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_hf(b, s, c, p):
    """`Dinov2Model` (`p` empty) or one under `dinov2.` (`p`)."""
    max_pos = 1 + c.grid_side * c.grid_side
    pw = p + "embeddings.patch_embeddings.projection.weight"
    b.read_expr(s.stem.proj.w, src(pw).transmute(s.stem.proj.w.shape, stored(pw)))
    b.read(s.stem.proj.bias, p + "embeddings.patch_embeddings.projection.bias")
    enc = s.encoder
    b.read_expr(enc.cls_token, flattened(p + "embeddings.cls_token", [c.hidden]))
    if enc.register_tokens != None:
        b.read_expr(
            enc.register_tokens,
            flattened(p + "embeddings.register_tokens", [c.num_register_tokens, c.hidden]),
        )
    b.read_expr(enc.pos_embed, flattened(p + "embeddings.position_embeddings", [max_pos, c.hidden]))
    for l, w in enumerate(enc.layers):
        n = lambda leaf: "{}encoder.layer.{}.{}".format(p, l, leaf)
        read_ln(b, w.norm1, n("norm1"))
        read_b(b, w.q, n("attention.attention.query"))
        read_b(b, w.k, n("attention.attention.key"))
        read_b(b, w.v, n("attention.attention.value"))
        read_b(b, w.o, n("attention.output.dense"))
        b.read(w.ls1, n("layer_scale1.lambda1"))
        read_ln(b, w.norm2, n("norm2"))
        if c.use_swiglu:
            read_b(b, w.mlp.weights_in, n("mlp.weights_in"))
            read_b(b, w.mlp.weights_out, n("mlp.weights_out"))
        else:
            read_b(b, w.mlp.fc1, n("mlp.fc1"))
            read_b(b, w.mlp.fc2, n("mlp.fc2"))
        b.read(w.ls2, n("layer_scale2.lambda1"))
    read_ln(b, enc.layernorm, p + "layernorm")

def recognizes(c, p):
    """Whether the checkpoint holds this size's encoder under `p`: its
    registers and its MLP's kind as `c` states them."""
    if not (
        has(p + "embeddings.patch_embeddings.projection.weight")
        and has(p + "encoder.layer.0.layer_scale1.lambda1")
        and has(p + "layernorm.weight")
    ):
        return False
    if (c.num_register_tokens > 0) != has(p + "embeddings.register_tokens"):
        return False
    return c.use_swiglu == has(p + "encoder.layer.0.mlp.weights_in.weight")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: recognizes(c, "dinov2."),
            extra = lambda b, s: read_hf(b, s, c, "dinov2."),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: not has("dinov2.embeddings.cls_token") and recognizes(c, ""),
            extra = lambda b, s: read_hf(b, s, c, ""),
        ),
    ]
