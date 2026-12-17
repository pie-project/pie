# How a release of ESM-2 is read onto the program `models/esm2.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "read_tensor", "read_wb", "read_weight")

def read_hf(b, s):
    """Transformers' `EsmForMaskedLM` (`esm.`, its head `lm_head.`)."""
    read_weight(b, s.word_embed, "esm.embeddings.word_embeddings.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "esm.encoder.layer.{}.{}".format(l, leaf)
        read_wb(b, w.attn_norm, n("attention.LayerNorm"))
        read_wb(b, w.attn.q, n("attention.self.query"), quantized = "refuse")
        read_wb(b, w.attn.k, n("attention.self.key"), quantized = "refuse")
        read_wb(b, w.attn.v, n("attention.self.value"), quantized = "refuse")
        read_wb(b, w.attn.o, n("attention.output.dense"), quantized = "refuse")
        read_wb(b, w.ffn_norm, n("LayerNorm"))
        read_wb(b, w.fc1, n("intermediate.dense"), quantized = "refuse")
        read_wb(b, w.fc2, n("output.dense"), quantized = "refuse")
    read_wb(b, s.final_norm, "esm.encoder.emb_layer_norm_after")
    read_wb(b, s.lm_head.dense, "lm_head.dense", quantized = "refuse")
    read_wb(b, s.lm_head.norm, "lm_head.layer_norm")
    read_tensor(b, s.lm_head.bias, "lm_head.bias")

def checkpoints(b, s, m):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json", "vocab.txt"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("esm.embeddings.word_embeddings.weight") and
                has("esm.encoder.layer.0.attention.self.query.weight") and
                has("lm_head.dense.weight")
            ),
            extra = read_hf,
        ),
    ]
