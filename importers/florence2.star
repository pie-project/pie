# How a release of Florence-2 is read onto the program `models/florence2.poem`
# makes: Microsoft's safetensors, the DaViT tower, its projection and the
# BART encoder-decoder. Each weight is read under its canonical name, the path
# of its field in the model's state.

load("./lib/codec.star", "flattened", "read_expr", "read_tensor", "read_weight")

def pick(m, f):
    """`m`'s field `f` (its item, `f` an index), None where `m` is."""
    if m == None:
        return None
    return m[f] if type(f) == "int" else getattr(m, f)

def stage_sides(side):
    """The side of each DaViT stage's plane of a `side x side` still: a
    stride of 4, then three of 2 (`models/florence2.poem`'s `STEMS`)."""
    out = []
    for stride in [4, 2, 2, 2]:
        side = side // stride
        out.append(side)
    return out

def read_tower(b, t, c):
    """The tower `t` (None where the part is cut): the DaViT stages under
    `vision_tower.`, its position and time tables and its projection
    beside."""
    v = c.vision
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    weight = lambda w, name: read_weight(b, w, name, part = "vision")

    def ln(m, stem):
        tensor(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def biased(m, stem):
        weight(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def convolution(m, stem):
        w, key = pick(m, "w"), stem + ".weight"
        read_expr(b, w, key, lambda: flattened(key, w.shape), part = "vision")
        tensor(pick(m, "bias"), stem + ".bias")

    for i in range(len(v.dims)):
        stage = pick(pick(t, "stages"), i) if t != None else None
        convolution(pick(stage, "proj"), "vision_tower.convs.{}.proj".format(i))
        ln(pick(stage, "norm"), "vision_tower.convs.{}.norm".format(i))
        for j in range(2 * v.depths[i]):
            block = stage.blocks[j] if stage != None else None
            kind, attn = [("spatial_block", "window_attn"), ("channel_block", "channel_attn")][j % 2]
            at = "vision_tower.blocks.{}.{}.{}.".format(i, j // 2, kind)
            attention = pick(block, "attn")
            convolution(pick(pick(block, "conv1"), "dw"), at + "conv1.fn.dw")
            ln(pick(attention, "norm"), at + attn + ".norm")
            biased(pick(attention, "qkv"), at + attn + ".fn.qkv")
            biased(pick(attention, "proj"), at + attn + ".fn.proj")
            convolution(pick(pick(block, "conv2"), "dw"), at + "conv2.fn.dw")
            ln(pick(block, "ffn_norm"), at + "ffn.norm")
            biased(pick(block, "fc1"), at + "ffn.fn.net.fc1")
            biased(pick(block, "fc2"), at + "ffn.fn.net.fc2")

    side, last = stage_sides(v.image_size)[-1], v.dims[-1]
    half = last // 2
    columns, rows = ["image_pos_embed.{}_embeddings.weight".format(n) for n in ["column", "row"]]

    def placed():
        """[last, side, side] flat: a cell's column's embedding, then its
        row's (the release concatenates them channel-wise)."""
        # [half, side]: each channel along the axis
        along = lambda name: src(name).slice(0, 0, side).permute([side, half], [1, 0], stored(name))
        # the columns' repeated down the plane, the rows' across it
        across = concat(1, [along(columns).transmute([half, 1, side], stored(columns))] * side)
        down = concat(2, [along(rows).transmute([half, side, 1], stored(rows))] * side)
        return concat(0, [across, down]).transmute([1, last * side * side], stored(columns))

    read_expr(b, pick(t, "pos_embed"), [columns, rows], placed, part = "vision")
    times = "visual_temporal_embed.pos_idx_to_embed"
    read_expr(b, pick(t, "time_embed"), times, lambda: src(times).slice(0, 0, 1).transmute([last], stored(times)), part = "vision")
    proj = "image_projection"
    read_expr(b, pick(t, "image_proj"), proj, lambda: src(proj).permute(shape(proj), [1, 0], stored(proj)), part = "vision")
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
