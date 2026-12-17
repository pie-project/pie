# How a release of SigLIP or SigLIP 2 is read onto the program
# `models/siglip2.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "flattened")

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

def read_hf(b, s, c):
    """Transformers' `SiglipModel`: `text_model.` (its `head`) and
    `vision_model.` (its pooling `head`, q, k and v one `in_proj`)."""
    t = s.text
    b.read(t.tok_embed, "text_model.embeddings.token_embedding.weight")
    b.read(t.pos_embed, "text_model.embeddings.position_embedding.weight")
    read_encoder_layers(b, t.layers, "text_model")
    read_ln(b, t.final_ln, "text_model.final_layer_norm")
    read_b(b, t.head, "text_model.head")
    v = s.vision
    b.read_expr(v.patch_embed.w, flattened("vision_model.embeddings.patch_embedding.weight", v.patch_embed.w.shape))
    b.read(v.patch_embed.bias, "vision_model.embeddings.patch_embedding.bias")
    b.read(v.pos_embed, "vision_model.embeddings.position_embedding.weight")
    read_encoder_layers(b, v.layers, "vision_model")
    read_ln(b, v.post_ln, "vision_model.post_layernorm")
    h = v.head
    b.read_expr(h.probe, flattened("vision_model.head.probe", [c.v_hidden]))
    in_w = "vision_model.head.attention.in_proj_weight"
    in_b = "vision_model.head.attention.in_proj_bias"
    d = c.v_hidden
    b.read_expr(h.q.w, src(in_w).slice(0, 0, d))
    b.read_expr(h.q.bias, src(in_b).slice(0, 0, d))
    b.read_expr(h.k.w, src(in_w).slice(0, d, d))
    b.read_expr(h.k.bias, src(in_b).slice(0, d, d))
    b.read_expr(h.v.w, src(in_w).slice(0, 2 * d, d))
    b.read_expr(h.v.bias, src(in_b).slice(0, 2 * d, d))
    read_b(b, h.o, "vision_model.head.attention.out_proj")
    read_ln(b, h.ln, "vision_model.head.layernorm")
    read_b(b, h.fc1, "vision_model.head.mlp.fc1")
    read_b(b, h.fc2, "vision_model.head.mlp.fc2")

def checkpoints(b, s, m):
    """Transformers' `SiglipModel` checkpoint, read onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("vision_model.head.probe")
                and has("vision_model.embeddings.patch_embedding.weight")
                and has("text_model.head.weight")
            ),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
