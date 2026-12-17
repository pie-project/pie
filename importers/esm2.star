# How a release of ESM-2 is read onto the program `models/esm2.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "read_tensor", "read_weight")

def read_norm(b, ln, stem):
    read_tensor(b, ln.w, stem + ".weight")
    read_tensor(b, ln.bias, stem + ".bias")

def read_linear(b, proj, stem):
    read_weight(b, proj.w, stem + ".weight")
    read_tensor(b, proj.bias, stem + ".bias")

def read_hf(b, s):
    """Transformers' `EsmForMaskedLM` (`esm.`, its head `lm_head.`)."""
    read_weight(b, s.word_embed, "esm.embeddings.word_embeddings.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "esm.encoder.layer.{}.{}".format(l, leaf)
        read_norm(b, w.attn_norm, n("attention.LayerNorm"))
        read_linear(b, w.attn.q, n("attention.self.query"))
        read_linear(b, w.attn.k, n("attention.self.key"))
        read_linear(b, w.attn.v, n("attention.self.value"))
        read_linear(b, w.attn.o, n("attention.output.dense"))
        read_norm(b, w.ffn_norm, n("LayerNorm"))
        read_linear(b, w.fc1, n("intermediate.dense"))
        read_linear(b, w.fc2, n("output.dense"))
    read_norm(b, s.final_norm, "esm.encoder.emb_layer_norm_after")
    read_linear(b, s.lm_head.dense, "lm_head.dense")
    read_norm(b, s.lm_head.norm, "lm_head.layer_norm")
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
