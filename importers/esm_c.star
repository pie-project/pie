# How a release of ESM C is read onto the program `models/esm_c.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "read_tensor", "read_wb", "read_weight")

def read_esmplusplus(b, s):
    """Synthyra's `ESMplusplusForMaskedLM`."""
    read_weight(b, s.word_embed, "embed.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "transformer.blocks.{}.{}".format(l, leaf)
        read_wb(b, w.attn.norm, n("attn.layernorm_qkv.0"))
        read_weight(b, w.attn.qkv, n("attn.layernorm_qkv.1.weight"))
        read_tensor(b, w.attn.q_ln.w, n("attn.q_ln.weight"))
        read_tensor(b, w.attn.k_ln.w, n("attn.k_ln.weight"))
        read_weight(b, w.attn.o, n("attn.out_proj.weight"))
        read_wb(b, w.ffn.norm, n("ffn.0"))
        read_weight(b, w.ffn.gate_up, n("ffn.1.weight"))
        read_weight(b, w.ffn.down, n("ffn.3.weight"))
    read_tensor(b, s.final_norm.w, "transformer.norm.weight")
    read_wb(b, s.head.dense, "sequence_head.0", quantized = "refuse")
    read_wb(b, s.head.norm, "sequence_head.2")
    read_wb(b, s.head.out, "sequence_head.3", quantized = "refuse")

def checkpoints(b, s, m):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("embed.weight") and
                has("transformer.blocks.0.attn.layernorm_qkv.1.weight") and
                has("sequence_head.3.weight")
            ),
            extra = read_esmplusplus,
        ),
    ]
