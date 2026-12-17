# How a release of Kyutai's Mimi codec is read onto the program
# `models/mimi.poem` makes: Transformers' `MimiModel` safetensors. Each weight
# is read under its canonical name, the path of its field in the model's
# state.

load("./lib/codec.star", "read_expr")

def as_plane(name, shape):
    return src(name).transmute(shape, stored(name))

def read_conv(b, cv, stem, biased = True):
    name = stem + ".weight"
    read_expr(b, cv.w, name, lambda: as_plane(name, cv.w.shape))
    if biased:
        b.read(cv.bias, stem + ".bias")

def read_ln(b, ln, stem):
    b.read(ln.w, stem + ".weight")
    b.read(ln.bias, stem + ".bias")

def read_tf(b, tf, pfx):
    for l, layer in enumerate(tf.layers):
        lp = "{}layers.{}.".format(pfx, l)
        read_ln(b, layer.attn_norm, lp + "input_layernorm")
        b.read(layer.q, lp + "self_attn.q_proj.weight")
        b.read(layer.k, lp + "self_attn.k_proj.weight")
        b.read(layer.v, lp + "self_attn.v_proj.weight")
        b.read(layer.o, lp + "self_attn.o_proj.weight")
        b.read(layer.attn_scale, lp + "self_attn_layer_scale.scale")
        read_ln(b, layer.mlp_norm, lp + "post_attention_layernorm")
        b.read(layer.fc1, lp + "mlp.fc1.weight")
        b.read(layer.fc2, lp + "mlp.fc2.weight")
        b.read(layer.mlp_scale, lp + "mlp_layer_scale.scale")

def read_codebooks(b, codes, books, c):
    """Each codebook its `embed_sum` over its `cluster_usage`, stacked."""
    # Derived from running statistics (kept f32 by the release), the table
    # is no weight stored at a dtype: it holds its group's precision, as the
    # older package held it at its deployment's, so the survey of stored
    # dtypes does not note it.
    if not b.reads_weights:
        return
    parts = []
    for k, stem in enumerate(books):
        usage = stem + ".cluster_usage"
        inv_name = "mimi.usage.{}".format(k)
        code_name = "mimi.codes.{}".format(k)
        b.push(tensor(inv_name, src(usage).transmute([c.codebook_size, 1], stored(usage)).unary("recip"), stored(usage), shape = [c.codebook_size, 1], internal = True))
        b.push(tensor(code_name, src(stem + ".embed_sum").scale_by(out(inv_name)), stored(usage), shape = [c.codebook_size, c.codebook_dim], internal = True))
        parts.append(out(code_name))
    want = encoding(codes.dtype)
    books_at = stored(books[0] + ".cluster_usage")
    joined = concat(0, parts)
    b.push(tensor(codes.name, joined if books_at == want else joined.cast(want), want, shape = codes.shape))

def read_hf(b, s, c):
    """Transformers' `MimiModel`."""
    enc_ratios = list(reversed(c.ratios))
    read_conv(b, s.encoder.first, "encoder.layers.0.conv")
    for i in range(len(enc_ratios)):
        rb = 3 * i + 1
        read_conv(b, s.encoder.blocks[i].conv1, "encoder.layers.{}.block.1.conv".format(rb))
        read_conv(b, s.encoder.blocks[i].conv2, "encoder.layers.{}.block.3.conv".format(rb))
        read_conv(b, s.encoder.downs[i], "encoder.layers.{}.conv".format(3 * i + 3))
    read_conv(b, s.encoder.last, "encoder.layers.{}.conv".format(3 * len(enc_ratios) + 2))

    read_tf(b, s.enc_tf, "encoder_transformer.")
    read_conv(b, s.downsample.conv, "downsample.conv", biased = False)

    q = s.quantizer
    sem = "quantizer.semantic_residual_vector_quantizer."
    ac = "quantizer.acoustic_residual_vector_quantizer."
    read_expr(b, q.sem_in, sem + "input_proj.weight", lambda: as_plane(sem + "input_proj.weight", [c.codebook_dim, c.hidden]))
    read_expr(b, q.ac_in, ac + "input_proj.weight", lambda: as_plane(ac + "input_proj.weight", [c.codebook_dim, c.hidden]))
    read_expr(
        b,
        q.out_proj,
        [sem + "output_proj.weight", ac + "output_proj.weight"],
        lambda: concat(0, [
            as_plane(sem + "output_proj.weight", [c.hidden, c.codebook_dim]),
            as_plane(ac + "output_proj.weight", [c.hidden, c.codebook_dim]),
        ]),
    )
    books = [sem + "layers.{}.codebook".format(k) for k in range(c.semantic_books)]
    books += [ac + "layers.{}.codebook".format(k) for k in range(c.acoustic_books)]
    read_codebooks(b, q.codes, books, c)

    up_w = "upsample.conv.weight"
    r = c.down_stride
    # [hidden, 1, 2*r] -> [r, hidden, 2] per-phase causal depthwise taps.
    for p_idx, phase_cv in enumerate(s.upsample.phases):
        read_expr(
            b,
            phase_cv.w,
            up_w,
            lambda: src(up_w).permute([c.hidden, 2, r], [2, 0, 1], stored(up_w), flip = [2]).slice(0, p_idx, 1).transmute([c.hidden, 2], stored(up_w)),
        )

    read_tf(b, s.dec_tf, "decoder_transformer.")

    read_conv(b, s.decoder.first, "decoder.layers.0.conv")
    ch = c.num_filters
    for _ in c.ratios:
        ch = 2 * ch
    for i, ratio in enumerate(c.ratios):
        c_out = ch // 2
        up_stem = "decoder.layers.{}.conv".format(3 * i + 2)
        up_name = up_stem + ".weight"
        read_expr(
            b,
            s.decoder.ups[i].w,
            up_name,
            lambda: src(up_name).permute([ch, c_out, 2, ratio], [1, 3, 0, 2], stored(up_name), flip = [3]).transmute([c_out * ratio, 2 * ch], stored(up_name)),
        )
        read_expr(b, s.decoder.ups[i].bias, up_stem + ".bias", lambda: src(up_stem + ".bias").gather(0, [o // ratio for o in range(ratio * c_out)]))
        rb = 3 * i + 3
        read_conv(b, s.decoder.blocks[i].conv1, "decoder.layers.{}.block.1.conv".format(rb))
        read_conv(b, s.decoder.blocks[i].conv2, "decoder.layers.{}.block.3.conv".format(rb))
        ch = c_out
    read_conv(b, s.decoder.last, "decoder.layers.{}.conv".format(3 * len(c.ratios) + 2))

def checkpoints(b, s, m):
    """The formats a release of Mimi is read in, onto the model `m` (`m.dims`
    its dimensions)."""
    c = m.dims
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("encoder_transformer.layers.0.self_attn.q_proj.weight") and has("quantizer.semantic_residual_vector_quantizer.output_proj.weight") and has("upsample.conv.weight"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
