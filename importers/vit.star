# How a release of the vit family is read onto the program
# `models/vit.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "flattened", "read_wb")

def read_hf(b, s, c, p):
    """`ViTForImageClassification` (`p` = `vit.`) or a bare `ViTModel`
    beside its classifier (`p` empty)."""
    max_pos = 1 + c.grid_side * c.grid_side
    pw = p + "embeddings.patch_embeddings.projection.weight"
    b.read_expr(s.stem.proj.w, src(pw).transmute(s.stem.proj.w.shape, stored(pw)))
    b.read(s.stem.proj.bias, p + "embeddings.patch_embeddings.projection.bias")
    enc = s.encoder
    b.read_expr(enc.cls_token, flattened(p + "embeddings.cls_token", [c.hidden]))
    b.read_expr(enc.pos_embed, flattened(p + "embeddings.position_embeddings", [max_pos, c.hidden]))
    for l, w in enumerate(enc.layers):
        n = lambda leaf: "{}encoder.layer.{}.{}".format(p, l, leaf)
        read_wb(b, w.norm1, n("layernorm_before"))
        read_wb(b, w.q, n("attention.attention.query"))
        read_wb(b, w.k, n("attention.attention.key"))
        read_wb(b, w.v, n("attention.attention.value"))
        read_wb(b, w.o, n("attention.output.dense"))
        read_wb(b, w.norm2, n("layernorm_after"))
        read_wb(b, w.fc1, n("intermediate.dense"))
        read_wb(b, w.fc2, n("output.dense"))
    read_wb(b, enc.layernorm, p + "layernorm")
    read_wb(b, enc.classifier, "classifier")

def recognizes(p):
    return (
        has(p + "embeddings.patch_embeddings.projection.weight")
        and has(p + "encoder.layer.0.layernorm_before.weight")
        and has(p + "encoder.layer.0.intermediate.dense.weight")
        and has(p + "layernorm.weight")
        and has("classifier.weight")
    )

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: recognizes("vit."),
            extra = lambda b, s: read_hf(b, s, c, "vit."),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: not has("vit.embeddings.cls_token") and recognizes(""),
            extra = lambda b, s: read_hf(b, s, c, ""),
        ),
    ]
