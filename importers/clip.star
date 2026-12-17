# How a release of CLIP is read onto the program `models/clip.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

def read_ln(b, ln, stem):
    b.read(ln.w, stem + ".weight")
    b.read(ln.bias, stem + ".bias")

def read_b(b, proj, stem):
    b.read(proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_encoder_layers(b, layers, prefix):
    for l, w in enumerate(layers):
        bp = "{}.encoder.layers.{}.".format(prefix, l)
        read_ln(b, w.ln1, bp + "layer_norm1")
        read_b(b, w.q, bp + "self_attn.q_proj")
        read_b(b, w.k, bp + "self_attn.k_proj")
        read_b(b, w.v, bp + "self_attn.v_proj")
        read_b(b, w.o, bp + "self_attn.out_proj")
        read_ln(b, w.ln2, bp + "layer_norm2")
        read_b(b, w.fc1, bp + "mlp.fc1")
        read_b(b, w.fc2, bp + "mlp.fc2")

def read_hf(b, s):
    """Transformers' `CLIPModel`: `text_model.`, `text_projection`,
    `vision_model.` (its first norm `pre_layrnorm`, or `pre_layernorm`),
    `visual_projection`."""
    t = s.text
    b.read(t.tok_embed, "text_model.embeddings.token_embedding.weight")
    b.read(t.pos_embed, "text_model.embeddings.position_embedding.weight")
    read_encoder_layers(b, t.layers, "text_model")
    read_ln(b, t.final_ln, "text_model.final_layer_norm")
    b.read(t.text_proj, "text_projection.weight")
    pw = "vision_model.embeddings.patch_embedding.weight"
    b.read_expr(s.vision_stem.proj.w, src(pw).transmute(s.vision_stem.proj.w.shape, stored(pw)))
    v = s.vision
    b.read(v.class_embed, "vision_model.embeddings.class_embedding")
    b.read(v.pos_embed, "vision_model.embeddings.position_embedding.weight")
    # While probed, both: the checkpoint holds one.
    probing = not b.reads_weights
    misspelled = has("vision_model.pre_layrnorm.weight")
    if probing or misspelled:
        read_ln(b, v.pre_ln, "vision_model.pre_layrnorm")
    if probing or not misspelled:
        read_ln(b, v.pre_ln, "vision_model.pre_layernorm")
    read_encoder_layers(b, v.layers, "vision_model")
    read_ln(b, v.post_ln, "vision_model.post_layernorm")
    b.read(v.visual_proj, "visual_projection.weight")

def checkpoints(b, s, m):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("vision_model.embeddings.class_embedding")
                and has("visual_projection.weight")
                and has("text_projection.weight")
            ),
            extra = read_hf,
        ),
    ]
