# How a release of the Moonshine family is read onto the program
# `models/moonshine.poem` makes: Transformers' safetensors.

load("./lib/codec.star", "read_expr")

def read_hf(b, s):
    """Transformers' `MoonshineForConditionalGeneration`."""
    def biased(proj, stem):
        b.read(proj.w, stem + ".weight")
        b.read(proj.bias, stem + ".bias")

    def conv1d(cv, stem, biased = True):
        name = stem + ".weight"
        read_expr(b, cv.w, name, lambda: src(name).transmute(cv.w.shape, stored(name)))
        if biased:
            b.read(cv.bias, stem + ".bias")

    conv1d(s.conv.conv1, "model.encoder.conv1", biased = False)
    b.read(s.conv.gn_w, "model.encoder.groupnorm.weight")
    b.read(s.conv.gn_b, "model.encoder.groupnorm.bias")
    conv1d(s.conv.conv2, "model.encoder.conv2")
    conv1d(s.conv.conv3, "model.encoder.conv3")

    for l, layer in enumerate(s.encoder.layers):
        p = lambda leaf: "model.encoder.layers.{}.{}".format(l, leaf)
        b.read(layer.ln1.w, p("input_layernorm.weight"))
        b.read(layer.q, p("self_attn.q_proj.weight"))
        b.read(layer.k, p("self_attn.k_proj.weight"))
        b.read(layer.v, p("self_attn.v_proj.weight"))
        b.read(layer.out, p("self_attn.o_proj.weight"))
        b.read(layer.ln2.w, p("post_attention_layernorm.weight"))
        biased(layer.fc1, p("mlp.fc1"))
        biased(layer.fc2, p("mlp.fc2"))
    b.read(s.encoder.final_norm.w, "model.encoder.layer_norm.weight")

    b.read(s.decoder.tok_embed, "model.decoder.embed_tokens.weight")
    for l, layer in enumerate(s.decoder.layers):
        p = lambda leaf: "model.decoder.layers.{}.{}".format(l, leaf)
        b.read(layer.ln1.w, p("input_layernorm.weight"))
        b.read(layer.self_q, p("self_attn.q_proj.weight"))
        b.read(layer.self_k, p("self_attn.k_proj.weight"))
        b.read(layer.self_v, p("self_attn.v_proj.weight"))
        b.read(layer.self_o, p("self_attn.o_proj.weight"))
        b.read(layer.ln2.w, p("post_attention_layernorm.weight"))
        b.read(layer.cross_q, p("encoder_attn.q_proj.weight"))
        b.read(layer.cross_k, p("encoder_attn.k_proj.weight"))
        b.read(layer.cross_v, p("encoder_attn.v_proj.weight"))
        b.read(layer.cross_o, p("encoder_attn.o_proj.weight"))
        b.read(layer.ln3.w, p("final_layernorm.weight"))
        biased(layer.fc1, p("mlp.fc1"))
        biased(layer.fc2, p("mlp.fc2"))
    b.read(s.decoder.final_norm.w, "model.decoder.norm.weight")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.encoder.groupnorm.weight") and has("model.encoder.conv3.weight") and has("model.decoder.norm.weight"),
            extra = read_hf,
        ),
    ]
