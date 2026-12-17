# How a release of XLM-RoBERTa is read onto the program `models/xlm_roberta.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor", "read_weight")

def read_linear(b, w, stem, part = None):
    read_weight(b, w.w if w != None else None, stem + ".weight", part = part)
    read_tensor(b, w.bias if w != None else None, stem + ".bias", part = part)

def read_norm(b, w, stem):
    read_tensor(b, w.w, stem + ".weight")
    read_tensor(b, w.bias, stem + ".bias")

def read_hf(b, s, c, p):
    """A Transformers XLM-RoBERTa under the prefix `p` (`roberta.` for
    `XLMRobertaForSequenceClassification`, its classifier beside), and
    BGE-M3's ColBERT and sparse projections merged in beside it."""
    read_weight(b, s.word_embed, p + "embeddings.word_embeddings.weight")
    pos = p + "embeddings.position_embeddings.weight"
    read_expr(b, s.pos_embed, pos, lambda: src(pos).slice(0, c.pos_offset, c.max_pos - c.pos_offset))
    tt = p + "embeddings.token_type_embeddings.weight"

    def token_type():
        rows = src(tt) if shape(tt)[0] == 1 else src(tt).slice(0, 0, 1)
        return rows.transmute([c.hidden], stored(tt))

    read_expr(b, s.tok_type_bias, tt, token_type)
    read_norm(b, s.emb_norm, p + "embeddings.LayerNorm")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}encoder.layer.{}.{}".format(p, l, leaf)
        read_linear(b, w.attn.q, n("attention.self.query"))
        read_linear(b, w.attn.k, n("attention.self.key"))
        read_linear(b, w.attn.v, n("attention.self.value"))
        read_linear(b, w.attn.o, n("attention.output.dense"))
        read_norm(b, w.attn_norm, n("attention.output.LayerNorm"))
        read_linear(b, w.fc1, n("intermediate.dense"))
        read_linear(b, w.fc2, n("output.dense"))
        read_norm(b, w.ffn_norm, n("output.LayerNorm"))
    if s.classifier != None:
        read_linear(b, s.classifier.dense, "classifier.dense")
        read_linear(b, s.classifier.out_proj, "classifier.out_proj")
    if hasattr(s, "colbert"):
        read_linear(b, s.colbert, "colbert_linear", part = "colbert")
    if hasattr(s, "sparse"):
        read_linear(b, s.sparse, "sparse_linear", part = "sparse")

def checkpoints(b, s, m):
    """A bare `XLMRobertaModel`, or `XLMRobertaForSequenceClassification`
    under `roberta.`."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("embeddings.word_embeddings.weight") and has("encoder.layer.0.attention.self.query.weight"),
            extra = lambda b, s: read_hf(b, s, c, ""),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("roberta.embeddings.word_embeddings.weight") and has("roberta.encoder.layer.0.attention.self.query.weight"),
            extra = lambda b, s: read_hf(b, s, c, "roberta."),
        ),
    ]
