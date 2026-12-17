# How a release of the GPT-NeoX / Pythia family is read onto the program
# `models/gpt_neox.poem` makes: Hugging Face safetensors, whose fused QKV is
# interleaved head by head (`[heads, 3, head_dim]`) and read apart into
# `[Q | K | V]`. Each weight is read under its canonical name, the path of
# its field in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor")

def read_hf(b, s, c):
    def read_ln(ln, stem):
        read_tensor(b, ln.w, stem + ".weight")
        read_tensor(b, ln.bias, stem + ".bias")

    def read_biased(proj, stem):
        read_tensor(b, proj.w, stem + ".weight")
        read_tensor(b, proj.bias, stem + ".bias")

    def uninterleaved(name):
        hd = c.head_dim
        return concat(0, [src(name).slice(0, (h * 3 + slot) * hd, hd) for slot in range(3) for h in range(c.heads)])

    read_tensor(b, s.embed, "gpt_neox.embed_in.weight")
    read_ln(s.final_layer_norm, "gpt_neox.final_layer_norm")
    read_tensor(b, s.head, "embed_out.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "gpt_neox.layers.{}.{}".format(l, leaf)
        read_ln(w.input_layernorm, n("input_layernorm"))
        read_ln(w.post_attention_layernorm, n("post_attention_layernorm"))
        qkv = n("attention.query_key_value")
        read_expr(b, w.attn.qkv.w, qkv + ".weight", lambda: uninterleaved(qkv + ".weight"))
        read_expr(b, w.attn.qkv.bias, qkv + ".bias", lambda: uninterleaved(qkv + ".bias"))
        read_biased(w.attn.dense, n("attention.dense"))
        read_biased(w.mlp.dense_h_to_4h, n("mlp.dense_h_to_4h"))
        read_biased(w.mlp.dense_4h_to_h, n("mlp.dense_4h_to_h"))

def checkpoints(b, s, m):
    """Hugging Face's safetensors under `gpt_neox.`, the head `embed_out`,
    onto the model `m`."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("gpt_neox.embed_in.weight") and
                has("gpt_neox.layers.0.attention.query_key_value.weight") and
                has("embed_out.weight")
            ),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
