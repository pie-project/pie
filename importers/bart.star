# How a release of BART is read onto the program `models/bart.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "read_tensor", "read_wb", "read_weight")

def read_hf(b, s, p):
    """Transformers' `BartModel` (bare) or `BartForConditionalGeneration`
    (`model.`)."""
    read_weight(b, s.shared, p + "shared.weight")
    read_tensor(b, s.encoder.pos_embed, p + "encoder.embed_positions.weight")
    read_wb(b, s.encoder.emb_norm, p + "encoder.layernorm_embedding")
    for l, layer in enumerate(s.encoder.layers):
        ep = lambda leaf: "{}encoder.layers.{}.{}".format(p, l, leaf)
        read_wb(b, layer.q, ep("self_attn.q_proj"), quantized = "refuse")
        read_wb(b, layer.k, ep("self_attn.k_proj"), quantized = "refuse")
        read_wb(b, layer.v, ep("self_attn.v_proj"), quantized = "refuse")
        read_wb(b, layer.o, ep("self_attn.out_proj"), quantized = "refuse")
        read_wb(b, layer.self_attn_ln, ep("self_attn_layer_norm"))
        read_wb(b, layer.fc1, ep("fc1"), quantized = "refuse")
        read_wb(b, layer.fc2, ep("fc2"), quantized = "refuse")
        read_wb(b, layer.final_ln, ep("final_layer_norm"))

    read_tensor(b, s.decoder.pos_embed, p + "decoder.embed_positions.weight")
    read_wb(b, s.decoder.emb_norm, p + "decoder.layernorm_embedding")
    for l, layer in enumerate(s.decoder.layers):
        dp = lambda leaf: "{}decoder.layers.{}.{}".format(p, l, leaf)
        read_wb(b, layer.self_q, dp("self_attn.q_proj"), quantized = "refuse")
        read_wb(b, layer.self_k, dp("self_attn.k_proj"), quantized = "refuse")
        read_wb(b, layer.self_v, dp("self_attn.v_proj"), quantized = "refuse")
        read_wb(b, layer.self_o, dp("self_attn.out_proj"), quantized = "refuse")
        read_wb(b, layer.self_attn_ln, dp("self_attn_layer_norm"))
        read_wb(b, layer.cross_q, dp("encoder_attn.q_proj"), quantized = "refuse")
        read_wb(b, layer.cross_k, dp("encoder_attn.k_proj"), quantized = "refuse")
        read_wb(b, layer.cross_v, dp("encoder_attn.v_proj"), quantized = "refuse")
        read_wb(b, layer.cross_o, dp("encoder_attn.out_proj"), quantized = "refuse")
        read_wb(b, layer.cross_attn_ln, dp("encoder_attn_layer_norm"))
        read_wb(b, layer.fc1, dp("fc1"), quantized = "refuse")
        read_wb(b, layer.fc2, dp("fc2"), quantized = "refuse")
        read_wb(b, layer.final_ln, dp("final_layer_norm"))

def recognizes(p):
    return lambda ckpt: (
        has(p + "shared.weight") and
        has(p + "encoder.embed_positions.weight") and
        has(p + "encoder.layernorm_embedding.weight") and
        has(p + "decoder.layers.0.encoder_attn.q_proj.weight")
    )

def checkpoints(b, s, m):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint("hf", recognizes = recognizes(""), extra = lambda b, s: read_hf(b, s, "")),
        checkpoint("hf", recognizes = recognizes("model."), extra = lambda b, s: read_hf(b, s, "model.")),
    ]
