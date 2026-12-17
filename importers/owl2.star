# How a release of OWLv2 is read onto the program `models/owl2.poem`
# makes: each weight under its canonical name, the path of its field in
# the model's state.

load("./lib/codec.star", "flattened", "read_expr", "read_wb", "read_weight")

# How an OWLv2 checkpoint is laid out: Transformers'
# `Owlv2ForObjectDetection`.

def read_enc_layer(b, blk, stem):
    read_wb(b, blk.norm1, stem + ".layer_norm1", quantized = "refuse")
    read_wb(b, blk.q, stem + ".self_attn.q_proj", quantized = "refuse")
    read_wb(b, blk.k, stem + ".self_attn.k_proj", quantized = "refuse")
    read_wb(b, blk.v, stem + ".self_attn.v_proj", quantized = "refuse")
    read_wb(b, blk.out, stem + ".self_attn.out_proj", quantized = "refuse")
    read_wb(b, blk.norm2, stem + ".layer_norm2", quantized = "refuse")
    read_wb(b, blk.fc1, stem + ".mlp.fc1", quantized = "refuse")
    read_wb(b, blk.fc2, stem + ".mlp.fc2", quantized = "refuse")

def read_hf(b, s, c):
    t = s.text
    read_weight(b, t.tok_embed, "owlv2.text_model.embeddings.token_embedding.weight")
    read_weight(b, t.pos_embed, "owlv2.text_model.embeddings.position_embedding.weight")
    for l, blk in enumerate(t.layers):
        read_enc_layer(b, blk, "owlv2.text_model.encoder.layers.{}".format(l))
    read_wb(b, t.final_ln, "owlv2.text_model.final_layer_norm", quantized = "refuse")
    read_weight(b, t.text_proj, "owlv2.text_projection.weight")
    read_expr(b, t.logit_scale, "owlv2.logit_scale", lambda: flattened("owlv2.logit_scale", [1]))

    v = s.vision
    # `patchify` lays a patch's columns channel-major, as the conv's
    # `[out, c, p, p]` weight is stored: read flattened as it is.
    pw = "owlv2.vision_model.embeddings.patch_embedding.weight"
    read_expr(b, v.patch_embed, pw, lambda: flattened(pw, v.patch_embed.shape))
    read_weight(b, v.class_embed, "owlv2.vision_model.embeddings.class_embedding")
    pos_w = "owlv2.vision_model.embeddings.position_embedding.weight"
    n_patches = c.grid_side * c.grid_side
    read_expr(b, v.cls_pos_embed, pos_w, lambda: src(pos_w).slice(0, 0, 1).transmute([c.v_hidden], stored(pos_w)))
    read_expr(b, v.pos_embed, pos_w, lambda: src(pos_w).slice(0, 1, n_patches))
    read_wb(b, v.pre_ln, "owlv2.vision_model.pre_layernorm", quantized = "refuse")
    for l, blk in enumerate(v.layers):
        read_enc_layer(b, blk, "owlv2.vision_model.encoder.layers.{}".format(l))
    read_wb(b, v.post_ln, "owlv2.vision_model.post_layernorm", quantized = "refuse")
    read_weight(b, v.visual_proj, "owlv2.visual_projection.weight")

    read_wb(b, v.det_ln, "layer_norm", quantized = "refuse")
    read_wb(b, v.class_dense, "class_head.dense0", quantized = "refuse")
    read_wb(b, v.class_scale, "class_head.logit_scale", quantized = "refuse")
    read_wb(b, v.class_shift, "class_head.logit_shift", quantized = "refuse")
    read_wb(b, v.box_dense0, "box_head.dense0", quantized = "refuse")
    read_wb(b, v.box_dense1, "box_head.dense1", quantized = "refuse")
    read_wb(b, v.box_dense2, "box_head.dense2", quantized = "refuse")
    read_wb(b, v.obj_dense0, "objectness_head.dense0", quantized = "refuse")
    read_wb(b, v.obj_dense1, "objectness_head.dense1", quantized = "refuse")
    read_wb(b, v.obj_dense2, "objectness_head.dense2", quantized = "refuse")

def checkpoints(b, s, m):
    c = m.dims
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json", "vocab.json+merges.txt"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("owlv2.vision_model.embeddings.patch_embedding.weight") and has("objectness_head.dense2.weight"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
