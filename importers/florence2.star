# How a release of Florence-2 is read onto the program `models/florence2.poem`
# makes: Microsoft's safetensors, the DaViT tower, its projection and the
# BART encoder-decoder. Each weight is read under its canonical name, the path
# of its field in the model's state.

load("./lib/codec.star", "flattened", "read_expr", "read_tensor", "read_weight")

def pick(m, f):
    return getattr(m, f) if m != None else None

def read_tower(b, t, c):
    """The tower `t` (None where the part is cut): the DaViT stages under
    `vision_tower.`, its position tables and projection beside."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    weight = lambda w, name: read_weight(b, w, name, part = "vision")

    def ln(m, stem):
        tensor(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def biased(m, stem):
        weight(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def subblock(sb, stem, attn_name):
        ln(sb.attn_norm, stem + "." + attn_name + ".norm")
        biased(sb.qkv, stem + "." + attn_name + ".fn.qkv")
        biased(sb.proj, stem + "." + attn_name + ".fn.proj")
        ln(sb.ffn_norm, stem + ".ffn.norm")
        biased(sb.fc1, stem + ".ffn.fn.net.fc1")
        biased(sb.fc2, stem + ".ffn.fn.net.fc2")

    for si, stage in enumerate(t.stages if t != None else [None for _ in c.vision.dims]):
        ln(pick(stage, "norm"), "vision_tower.convs.{}.norm".format(si))
        wkey = "vision_tower.convs.{}.proj.weight".format(si)
        pw = pick(pick(stage, "proj"), "w")
        if si == 0:
            read_expr(b, pw, wkey, lambda: flattened(wkey, pw.shape), part = "vision")
        else:
            read_expr(b, pw, wkey, lambda: src(wkey).slice(2, 1, 1).slice(3, 1, 1).transmute(pw.shape, stored(wkey)), part = "vision")
        tensor(pick(pick(stage, "proj"), "bias"), "vision_tower.convs.{}.proj.bias".format(si))
        for bi, blk in enumerate(stage.blocks if stage != None else []):
            bn = "vision_tower.blocks.{}.{}".format(si, bi)
            subblock(blk.spatial, bn + ".spatial_block", "window_attn")
            subblock(blk.channel, bn + ".channel_block", "channel_attn")
    columns = ["image_pos_embed.column_embeddings.weight", "image_pos_embed.row_embeddings.weight"]
    pos = pick(t, "pos_embed")
    read_weight(b, pos, columns, part = "vision")
    proj = pick(t, "image_proj")
    last_dim = c.vision.dims[-1]
    read_expr(b, proj, "image_projection", lambda: src("image_projection").permute([last_dim, c.d_model], [1, 0], stored("image_projection")), part = "vision")
    ln(pick(t, "image_proj_norm"), "image_proj_norm")

def read_hf(b, s, c):
    def ln(m, stem):
        b.read(m.w, stem + ".weight")
        b.read(m.bias, stem + ".bias")

    def biased(m, stem):
        read_weight(b, m.w, stem + ".weight")
        b.read(m.bias, stem + ".bias")

    lm = "language_model.model."
    read_weight(b, s.shared, lm + "shared.weight")
    b.read_expr(s.encoder.pos_embed, src(lm + "encoder.embed_positions.weight").slice(0, 2, c.max_pos))
    ln(s.encoder.emb_norm, lm + "encoder.layernorm_embedding")
    for l, layer in enumerate(s.encoder.layers):
        p = lambda leaf: lm + "encoder.layers.{}.{}".format(l, leaf)
        biased(layer.q, p("self_attn.q_proj"))
        biased(layer.k, p("self_attn.k_proj"))
        biased(layer.v, p("self_attn.v_proj"))
        biased(layer.o, p("self_attn.out_proj"))
        ln(layer.self_attn_ln, p("self_attn_layer_norm"))
        biased(layer.fc1, p("fc1"))
        biased(layer.fc2, p("fc2"))
        ln(layer.final_ln, p("final_layer_norm"))
    b.read_expr(s.decoder.pos_embed, src(lm + "decoder.embed_positions.weight").slice(0, 2, c.max_pos))
    ln(s.decoder.emb_norm, lm + "decoder.layernorm_embedding")
    for l, layer in enumerate(s.decoder.layers):
        p = lambda leaf: lm + "decoder.layers.{}.{}".format(l, leaf)
        biased(layer.self_q, p("self_attn.q_proj"))
        biased(layer.self_k, p("self_attn.k_proj"))
        biased(layer.self_v, p("self_attn.v_proj"))
        biased(layer.self_o, p("self_attn.out_proj"))
        ln(layer.self_attn_ln, p("self_attn_layer_norm"))
        biased(layer.cross_q, p("encoder_attn.q_proj"))
        biased(layer.cross_k, p("encoder_attn.k_proj"))
        biased(layer.cross_v, p("encoder_attn.v_proj"))
        biased(layer.cross_o, p("encoder_attn.out_proj"))
        ln(layer.cross_attn_ln, p("encoder_attn_layer_norm"))
        biased(layer.fc1, p("fc1"))
        biased(layer.fc2, p("fc2"))
        ln(layer.final_ln, p("final_layer_norm"))
    bias = "language_model.final_logits_bias"
    read_expr(b, s.decoder.final_logits_bias, bias, lambda: flattened(bias, [c.vocab]))
    read_tower(b, s.tower, c)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("language_model.model.shared.weight"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
