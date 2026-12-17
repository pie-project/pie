# How a release of the Whisper family is read onto the program
# `models/whisper.poem` makes: Transformers' safetensors.

load("./lib/codec.star", "read_expr", "read_wb")

def read_hf(b, s):
    """Transformers' `WhisperForConditionalGeneration`: `model.encoder.`,
    `model.decoder.`, its head tied to the decoder's token table."""
    def conv1d(cv, stem):
        name = stem + ".weight"
        read_expr(b, cv.w, name, lambda: src(name).transmute(cv.w.shape, stored(name)))
        b.read(cv.bias, stem + ".bias")

    conv1d(s.conv.conv1, "model.encoder.conv1")
    conv1d(s.conv.conv2, "model.encoder.conv2")
    b.read(s.encoder.pos_embed, "model.encoder.embed_positions.weight")
    for l, layer in enumerate(s.encoder.layers):
        p = lambda leaf: "model.encoder.layers.{}.{}".format(l, leaf)
        read_wb(b, layer.ln1, p("self_attn_layer_norm"))
        read_wb(b, layer.q, p("self_attn.q_proj"))
        b.read(layer.k, p("self_attn.k_proj.weight"))
        read_wb(b, layer.v, p("self_attn.v_proj"))
        read_wb(b, layer.out, p("self_attn.out_proj"))
        read_wb(b, layer.ln2, p("final_layer_norm"))
        read_wb(b, layer.fc1, p("fc1"))
        read_wb(b, layer.fc2, p("fc2"))
    read_wb(b, s.encoder.final_norm, "model.encoder.layer_norm")

    b.read(s.decoder.tok_embed, "model.decoder.embed_tokens.weight")
    b.read(s.decoder.pos_embed, "model.decoder.embed_positions.weight")
    for l, layer in enumerate(s.decoder.layers):
        p = lambda leaf: "model.decoder.layers.{}.{}".format(l, leaf)
        read_wb(b, layer.ln1, p("self_attn_layer_norm"))
        read_wb(b, layer.self_q, p("self_attn.q_proj"))
        b.read(layer.self_k, p("self_attn.k_proj.weight"))
        read_wb(b, layer.self_v, p("self_attn.v_proj"))
        read_wb(b, layer.self_o, p("self_attn.out_proj"))
        read_wb(b, layer.ln2, p("encoder_attn_layer_norm"))
        read_wb(b, layer.cross_q, p("encoder_attn.q_proj"))
        b.read(layer.cross_k, p("encoder_attn.k_proj.weight"))
        read_wb(b, layer.cross_v, p("encoder_attn.v_proj"))
        read_wb(b, layer.cross_o, p("encoder_attn.out_proj"))
        read_wb(b, layer.ln3, p("final_layer_norm"))
        read_wb(b, layer.fc1, p("fc1"))
        read_wb(b, layer.fc2, p("fc2"))
    read_wb(b, s.decoder.final_norm, "model.decoder.layer_norm")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.encoder.conv1.weight") and has("model.decoder.embed_positions.weight"),
            extra = read_hf,
        ),
    ]
