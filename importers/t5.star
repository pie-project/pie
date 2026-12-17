# How a release of T5 is read onto the program `models/t5.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "read_tensor", "read_weight")

def read_hf(b, s):
    """Transformers' `T5ForConditionalGeneration` / `UMT5ForConditionalGeneration`."""
    read_weight(b, s.shared, "shared.weight")
    if s.encoder.rel_bias != None:
        read_tensor(b, s.encoder.rel_bias, "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")
    for l, w in enumerate(s.encoder.layers):
        attn = lambda leaf: "encoder.block.{}.layer.0.{}".format(l, leaf)
        ffn = lambda leaf: "encoder.block.{}.layer.1.{}".format(l, leaf)
        read_tensor(b, w.attn_norm.w, attn("layer_norm.weight"))
        read_weight(b, w.q, attn("SelfAttention.q.weight"))
        read_weight(b, w.k, attn("SelfAttention.k.weight"))
        read_weight(b, w.v, attn("SelfAttention.v.weight"))
        read_weight(b, w.o, attn("SelfAttention.o.weight"))
        if w.rel_bias != None:
            read_tensor(b, w.rel_bias, attn("SelfAttention.relative_attention_bias.weight"))
        read_tensor(b, w.ffn_norm.w, ffn("layer_norm.weight"))
        read_weight(b, w.wi_0, ffn("DenseReluDense.wi_0.weight"))
        read_weight(b, w.wi_1, ffn("DenseReluDense.wi_1.weight"))
        read_weight(b, w.wo, ffn("DenseReluDense.wo.weight"))
    read_tensor(b, s.encoder.final_norm.w, "encoder.final_layer_norm.weight")

    if s.decoder.rel_bias != None:
        read_tensor(b, s.decoder.rel_bias, "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")
    for l, w in enumerate(s.decoder.layers):
        sa = lambda leaf: "decoder.block.{}.layer.0.{}".format(l, leaf)
        ca = lambda leaf: "decoder.block.{}.layer.1.{}".format(l, leaf)
        ffn = lambda leaf: "decoder.block.{}.layer.2.{}".format(l, leaf)
        read_tensor(b, w.self_norm.w, sa("layer_norm.weight"))
        read_weight(b, w.self_q, sa("SelfAttention.q.weight"))
        read_weight(b, w.self_k, sa("SelfAttention.k.weight"))
        read_weight(b, w.self_v, sa("SelfAttention.v.weight"))
        read_weight(b, w.self_o, sa("SelfAttention.o.weight"))
        if w.rel_bias != None:
            read_tensor(b, w.rel_bias, sa("SelfAttention.relative_attention_bias.weight"))
        read_tensor(b, w.cross_norm.w, ca("layer_norm.weight"))
        read_weight(b, w.cross_q, ca("EncDecAttention.q.weight"))
        read_weight(b, w.cross_k, ca("EncDecAttention.k.weight"))
        read_weight(b, w.cross_v, ca("EncDecAttention.v.weight"))
        read_weight(b, w.cross_o, ca("EncDecAttention.o.weight"))
        read_tensor(b, w.ffn_norm.w, ffn("layer_norm.weight"))
        read_weight(b, w.wi_0, ffn("DenseReluDense.wi_0.weight"))
        read_weight(b, w.wi_1, ffn("DenseReluDense.wi_1.weight"))
        read_weight(b, w.wo, ffn("DenseReluDense.wo.weight"))
    read_tensor(b, s.decoder.final_norm.w, "decoder.final_layer_norm.weight")
    # An untied release ships its head; a tied one reads the shared table.
    # While probed, both: the checkpoint holds one.
    probing = not b.reads_weights
    if probing or has("lm_head.weight"):
        read_weight(b, s.decoder.lm_head, "lm_head.weight")
    if probing or not has("lm_head.weight"):
        read_weight(b, s.decoder.lm_head, "shared.weight")

def checkpoints(b, s, m):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("shared.weight") and
                has("encoder.block.0.layer.0.SelfAttention.q.weight") and
                has("decoder.block.0.layer.1.EncDecAttention.q.weight") and
                # Chronos is a T5 over patches.
                not has("input_patch_embedding.hidden_layer.weight")
            ),
            extra = read_hf,
        ),
    ]
