# How a release of Chronos-Bolt is read onto the program
# `models/chronos.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

def read_b(b, proj, stem):
    b.read(proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_res_b(b, blk, stem):
    read_b(b, blk.hidden_layer, stem + ".hidden_layer")
    read_b(b, blk.output_layer, stem + ".output_layer")
    read_b(b, blk.residual_layer, stem + ".residual_layer")

def read_hf(b, s):
    """Amazon's `ChronosBoltModelForForecasting`: `shared`,
    `input_patch_embedding`, `encoder.block.{l}`, `decoder.block.{l}`,
    `output_patch_embedding`."""
    b.read(s.shared, "shared.weight")
    read_res_b(b, s.encoder.input_patch, "input_patch_embedding")
    b.read(s.encoder.rel_bias, "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")
    for l, w in enumerate(s.encoder.layers):
        p = lambda leaf: "encoder.block.{}.{}".format(l, leaf)
        b.read(w.attn_norm.w, p("layer.0.layer_norm.weight"))
        b.read(w.q, p("layer.0.SelfAttention.q.weight"))
        b.read(w.k, p("layer.0.SelfAttention.k.weight"))
        b.read(w.v, p("layer.0.SelfAttention.v.weight"))
        b.read(w.o, p("layer.0.SelfAttention.o.weight"))
        b.read(w.ffn_norm.w, p("layer.1.layer_norm.weight"))
        b.read(w.wi, p("layer.1.DenseReluDense.wi.weight"))
        b.read(w.wo, p("layer.1.DenseReluDense.wo.weight"))
    b.read(s.encoder.final_norm.w, "encoder.final_layer_norm.weight")
    b.read(s.decoder.rel_bias, "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")
    for l, w in enumerate(s.decoder.layers):
        p = lambda leaf: "decoder.block.{}.{}".format(l, leaf)
        b.read(w.self_norm.w, p("layer.0.layer_norm.weight"))
        b.read(w.self_q, p("layer.0.SelfAttention.q.weight"))
        b.read(w.self_k, p("layer.0.SelfAttention.k.weight"))
        b.read(w.self_v, p("layer.0.SelfAttention.v.weight"))
        b.read(w.self_o, p("layer.0.SelfAttention.o.weight"))
        b.read(w.cross_norm.w, p("layer.1.layer_norm.weight"))
        b.read(w.cross_q, p("layer.1.EncDecAttention.q.weight"))
        b.read(w.cross_k, p("layer.1.EncDecAttention.k.weight"))
        b.read(w.cross_v, p("layer.1.EncDecAttention.v.weight"))
        b.read(w.cross_o, p("layer.1.EncDecAttention.o.weight"))
        b.read(w.ffn_norm.w, p("layer.2.layer_norm.weight"))
        b.read(w.wi, p("layer.2.DenseReluDense.wi.weight"))
        b.read(w.wo, p("layer.2.DenseReluDense.wo.weight"))
    b.read(s.decoder.final_norm.w, "decoder.final_layer_norm.weight")
    read_res_b(b, s.decoder.output_patch, "output_patch_embedding")

def checkpoints(b, s, m):
    """Amazon's `ChronosBoltModelForForecasting` checkpoint."""
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("input_patch_embedding.hidden_layer.weight")
                and has("output_patch_embedding.output_layer.weight")
                and has("encoder.block.0.layer.0.SelfAttention.q.weight")
                and has("decoder.block.0.layer.1.EncDecAttention.q.weight")
            ),
            extra = read_hf,
        ),
    ]

