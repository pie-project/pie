# How a release of the vjepa2 family is read onto the program
# `models/vjepa2.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "flattened", "read_wb")

def read_block(b, blk, stem):
    read_wb(b, blk.norm1, stem + ".norm1")
    read_wb(b, blk.q, stem + ".attention.query")
    read_wb(b, blk.k, stem + ".attention.key")
    read_wb(b, blk.v, stem + ".attention.value")
    read_wb(b, blk.proj, stem + ".attention.proj")
    read_wb(b, blk.norm2, stem + ".norm2")
    read_wb(b, blk.fc1, stem + ".mlp.fc1")
    read_wb(b, blk.fc2, stem + ".mlp.fc2")

def read_hf(b, s, c):
    """Transformers' `VJEPA2Model`: `encoder.` and `predictor.`."""
    enc = s.encoder
    pw = "encoder.embeddings.patch_embeddings.proj.weight"
    patch_w = c.in_chans * c.tubelet_size * c.patch_size * c.patch_size
    b.read_expr(
        enc.patch_embed.w,
        # Patchify lays a patch out channel-major, as the conv stores it.
        src(pw).transmute([c.hidden, patch_w], stored(pw)),
    )
    b.read(enc.patch_embed.bias, "encoder.embeddings.patch_embeddings.proj.bias")
    for l, blk in enumerate(enc.layers):
        read_block(b, blk, "encoder.layer.{}".format(l))
    read_wb(b, enc.norm, "encoder.layernorm")
    pred = s.predictor
    b.read_expr(
        pred.mask_tokens,
        flattened("predictor.embeddings.mask_tokens", [c.pred_mask_tokens, c.pred_hidden]),
    )
    read_wb(b, pred.in_proj, "predictor.embeddings.predictor_embeddings")
    for l, blk in enumerate(pred.layers):
        read_block(b, blk, "predictor.layer.{}".format(l))
    read_wb(b, pred.norm, "predictor.layernorm")
    read_wb(b, pred.out_proj, "predictor.proj")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("encoder.embeddings.patch_embeddings.proj.weight")
                and has("predictor.embeddings.mask_tokens")
            ),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
