# How a release of BERT is read onto the program `models/bert.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor", "read_weight")

def read_linear(b, w, stem):
    read_weight(b, w.w, stem + ".weight")
    read_tensor(b, w.bias, stem + ".bias")

def read_norm(b, w, stem):
    read_tensor(b, w.w, stem + ".weight")
    read_tensor(b, w.bias, stem + ".bias")

def read_hf(b, s, c, p, mpnet):
    """A Transformers `BertModel` (`mpnet`: `MPNetModel`) under the prefix `p`."""
    read_weight(b, s.word_embed, p + "embeddings.word_embeddings.weight")
    pos = p + "embeddings.position_embeddings.weight"
    if c.pos_offset > 0:
        read_expr(b, s.pos_embed, pos, lambda: src(pos).slice(0, c.pos_offset, c.max_pos - c.pos_offset))
    else:
        read_tensor(b, s.pos_embed, pos)
    if s.tok_type_bias != None:
        tt = p + "embeddings.token_type_embeddings.weight"
        read_expr(b, s.tok_type_bias, tt, lambda: src(tt).slice(0, 0, 1).transmute([c.hidden], stored(tt)))
    read_norm(b, s.emb_norm, p + "embeddings.LayerNorm")
    if s.rel_bias != None:
        read_tensor(b, s.rel_bias, p + "encoder.relative_attention_bias.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}encoder.layer.{}.{}".format(p, l, leaf)
        if mpnet:
            read_linear(b, w.attn.q, n("attention.attn.q"))
            read_linear(b, w.attn.k, n("attention.attn.k"))
            read_linear(b, w.attn.v, n("attention.attn.v"))
            read_linear(b, w.attn.o, n("attention.attn.o"))
            read_norm(b, w.attn_norm, n("attention.LayerNorm"))
        else:
            read_linear(b, w.attn.q, n("attention.self.query"))
            read_linear(b, w.attn.k, n("attention.self.key"))
            read_linear(b, w.attn.v, n("attention.self.value"))
            read_linear(b, w.attn.o, n("attention.output.dense"))
            read_norm(b, w.attn_norm, n("attention.output.LayerNorm"))
        read_linear(b, w.fc1, n("intermediate.dense"))
        read_linear(b, w.fc2, n("output.dense"))
        read_norm(b, w.ffn_norm, n("output.LayerNorm"))

def checkpoints(b, s, m):
    """A Transformers BERT or MPNet checkpoint, bare or under its model's
    prefix (`bert.`, `mpnet.`): one format a spelling."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    formats = []
    for p, mpnet in [("", False), ("bert.", False), ("", True), ("mpnet.", True)]:
        first = p + ("encoder.layer.0.attention.attn.q.weight" if mpnet else "encoder.layer.0.attention.self.query.weight")
        formats.append(checkpoint(
            "hf",
            recognizes = (lambda p, first: lambda ckpt: has(p + "embeddings.word_embeddings.weight") and has(first))(p, first),
            extra = (lambda p, mpnet: lambda b, s: read_hf(b, s, c, p, mpnet))(p, mpnet),
        ))
    return formats
