# How a release of The Nomic-style embedder is read onto the program `models/nomic_embed.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor", "read_weight")

def read_linear(b, w, stem):
    read_weight(b, w.w, stem + ".weight")
    read_tensor(b, w.bias, stem + ".bias")

def read_norm(b, w, stem):
    read_tensor(b, w.w, stem + ".weight")
    read_tensor(b, w.bias, stem + ".bias")

def read_token_type(b, s, c, tt):
    """Type 0's row of `tt`, the whole of it where it holds one row (GTE's
    and Arctic Embed's releases ship `[1, hidden]`)."""

    def token_type():
        rows = src(tt) if shape(tt)[0] == 1 else src(tt).slice(0, 0, 1)
        return rows.transmute([c.hidden], stored(tt))

    read_expr(b, s.tok_type_bias, tt, token_type)

def read_nomic(b, s, c):
    """`NomicBertModel`: `emb_ln`, `encoder.layers.{l}.attn.Wqkv`, `mlp.{fc11,fc12,fc2}`."""
    read_weight(b, s.word_embed, "embeddings.word_embeddings.weight")
    read_token_type(b, s, c, "embeddings.token_type_embeddings.weight")
    read_norm(b, s.emb_norm, "emb_ln")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "encoder.layers.{}.{}".format(l, leaf)
        read_weight(b, w.attn.qkv, n("attn.Wqkv.weight"))
        read_weight(b, w.attn.o, n("attn.out_proj.weight"))
        read_norm(b, w.attn_norm, n("norm1"))
        read_weight(b, w.mlp.up, n("mlp.fc11.weight"))
        read_weight(b, w.mlp.gate, n("mlp.fc12.weight"))
        read_weight(b, w.mlp.down, n("mlp.fc2.weight"))
        read_norm(b, w.mlp_norm, n("norm2"))

def read_gte(b, s, c):
    """Alibaba's `GteModel` (`new.`): `attention.{qkv_proj,o_proj}`, `mlp.{up_gate_proj,down_proj}`."""
    read_weight(b, s.word_embed, "new.embeddings.word_embeddings.weight")
    read_token_type(b, s, c, "new.embeddings.token_type_embeddings.weight")
    read_norm(b, s.emb_norm, "new.embeddings.LayerNorm")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "new.encoder.layer.{}.{}".format(l, leaf)
        read_linear(b, w.attn.qkv, n("attention.qkv_proj"))
        read_linear(b, w.attn.o, n("attention.o_proj"))
        read_norm(b, w.attn_norm, n("attn_ln"))
        read_weight(b, w.mlp.up_gate, n("mlp.up_gate_proj.weight"))
        read_linear(b, w.mlp.down, n("mlp.down_proj"))
        read_norm(b, w.mlp_norm, n("mlp_ln"))

def read_xlm_roberta(b, s, c):
    """Arctic-Embed L v2.0's `XLMRobertaModel`."""
    read_weight(b, s.word_embed, "embeddings.word_embeddings.weight")
    pos = "embeddings.position_embeddings.weight"
    read_expr(b, s.pos_embed, pos, lambda: src(pos).slice(0, c.pos_offset, c.max_pos - c.pos_offset))
    read_token_type(b, s, c, "embeddings.token_type_embeddings.weight")
    read_norm(b, s.emb_norm, "embeddings.LayerNorm")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "encoder.layer.{}.{}".format(l, leaf)
        read_linear(b, w.attn.q, n("attention.self.query"))
        read_linear(b, w.attn.k, n("attention.self.key"))
        read_linear(b, w.attn.v, n("attention.self.value"))
        read_linear(b, w.attn.o, n("attention.output.dense"))
        read_norm(b, w.attn_norm, n("attention.output.LayerNorm"))
        read_linear(b, w.mlp.fc1, n("intermediate.dense"))
        read_linear(b, w.mlp.fc2, n("output.dense"))
        read_norm(b, w.mlp_norm, n("output.LayerNorm"))

def checkpoints(b, s, m):
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("emb_ln.weight") and has("encoder.layers.0.attn.Wqkv.weight"),
            extra = lambda b, s: read_nomic(b, s, c),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("new.embeddings.word_embeddings.weight") and has("new.encoder.layer.0.attention.qkv_proj.weight"),
            extra = lambda b, s: read_gte(b, s, c),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("embeddings.word_embeddings.weight") and has("encoder.layer.0.attention.self.query.weight"),
            extra = lambda b, s: read_xlm_roberta(b, s, c),
        ),
    ]
