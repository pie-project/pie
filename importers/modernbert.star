# How a release of ModernBERT is read onto the program `models/modernbert.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "read_tensor", "read_weight")

def read_hf(b, s, p):
    """A Transformers ModernBERT under the prefix `p` (`model.` for
    `ModernBertForMaskedLM`, its head beside: the part `mlm`)."""
    read_weight(b, s.tok_embed, p + "embeddings.tok_embeddings.weight")
    read_tensor(b, s.emb_norm.w, p + "embeddings.norm.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}layers.{}.{}".format(p, l, leaf)
        if w.attn_norm != None:
            read_tensor(b, w.attn_norm.w, n("attn_norm.weight"))
        read_weight(b, w.attn.wqkv, n("attn.Wqkv.weight"))
        read_weight(b, w.attn.wo, n("attn.Wo.weight"))
        read_tensor(b, w.mlp_norm.w, n("mlp_norm.weight"))
        read_weight(b, w.mlp.wi, n("mlp.Wi.weight"))
        read_weight(b, w.mlp.wo, n("mlp.Wo.weight"))
    read_tensor(b, s.final_norm.w, p + "final_norm.weight")
    h = s.head
    read_weight(b, h.dense if h != None else None, "head.dense.weight", part = "mlm")
    read_tensor(b, h.norm.w if h != None else None, "head.norm.weight", part = "mlm")
    read_tensor(b, h.decoder_bias if h != None else None, "decoder.bias", part = "mlm")

def checkpoints(b, s, m):
    """`ModernBertForMaskedLM` (`model.`, its head beside) or a bare
    `ModernBertModel`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.embeddings.tok_embeddings.weight") and has("model.layers.0.attn.Wqkv.weight"),
            extra = lambda b, s: read_hf(b, s, "model."),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("embeddings.tok_embeddings.weight") and has("layers.0.attn.Wqkv.weight"),
            extra = lambda b, s: read_hf(b, s, ""),
        ),
    ]
