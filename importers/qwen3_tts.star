# How a release of the Qwen3-TTS family is read onto the program
# `models/qwen3_tts.poem` makes: Transformers' safetensors of the talker and
# code predictor, beside the speech tokenizer's codec (`decoder.`).

load("./lib/codec.star", "at_path", "read_expr", "read_tensor", "read_weight")

def cast_to(expr, held, want):
    """`expr`, held as `held`, read as `want`: cast only where they differ (a
    cast to the encoding it is held in plans as no load)."""
    return expr if held == want else expr.cast(want)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["vocab.json+merges.txt"])
    dec = "decoder."

    # A dense Qwen3 stack's layers and final norm, under its prefix.
    stack_rows = [
        ("norm.weight", "norm.w"),
        ("layers.{l}.input_layernorm.weight", "layers.{l}.attn_norm.w"),
        ("layers.{l}.self_attn.q_proj.weight", "layers.{l}.q"),
        ("layers.{l}.self_attn.k_proj.weight", "layers.{l}.k"),
        ("layers.{l}.self_attn.v_proj.weight", "layers.{l}.v"),
        ("layers.{l}.self_attn.o_proj.weight", "layers.{l}.o"),
        ("layers.{l}.self_attn.q_norm.weight", "layers.{l}.q_norm.w"),
        ("layers.{l}.self_attn.k_norm.weight", "layers.{l}.k_norm.w"),
        ("layers.{l}.post_attention_layernorm.weight", "layers.{l}.mlp_norm.w"),
        ("layers.{l}.mlp.gate_proj.weight", "layers.{l}.mlp.gate"),
        ("layers.{l}.mlp.up_proj.weight", "layers.{l}.mlp.up"),
        ("layers.{l}.mlp.down_proj.weight", "layers.{l}.mlp.down"),
    ]

    # The codec's prenet transformer, but for the two projections its layer
    # scales fold into.
    prenet_rows = [
        ("input_proj.weight", "input.w"),
        ("input_proj.bias", "input.bias"),
        ("norm.weight", "norm.w"),
        ("output_proj.weight", "output.w"),
        ("output_proj.bias", "output.bias"),
        ("layers.{l}.input_layernorm.weight", "layers.{l}.attn_norm.w"),
        ("layers.{l}.self_attn.q_proj.weight", "layers.{l}.q"),
        ("layers.{l}.self_attn.k_proj.weight", "layers.{l}.k"),
        ("layers.{l}.self_attn.v_proj.weight", "layers.{l}.v"),
        ("layers.{l}.post_attention_layernorm.weight", "layers.{l}.mlp_norm.w"),
        ("layers.{l}.mlp.gate_proj.weight", "layers.{l}.mlp.gate"),
        ("layers.{l}.mlp.up_proj.weight", "layers.{l}.mlp.up"),
    ]

    def under(prefix, rows):
        out = []
        for names, path in rows:
            names = [prefix + n for n in names] if type(names) == "list" else prefix + names
            out.append((names, path))
        return out

    def read_rows(reads, m, rows):
        """The layout `m` read by `rows`, each `(name, path)`: `{l}` in a
        row runs over `m.layers`."""
        for name, path in rows:
            for l in (range(len(m.layers)) if "{l}" in path else [None]):
                read_weight(reads, at_path(m, path.format(l = l)), name.format(l = l))

    def as_plane(name, shape):
        return src(name).transmute(shape, stored(name))

    def read_linear(reads, w, stem):
        read_tensor(reads, w.w, stem + ".weight")
        read_tensor(reads, w.bias, stem + ".bias")

    def read_causal_conv(reads, conv_mod, stem, shape):
        read_expr(reads, conv_mod.w, stem + ".weight", lambda: as_plane(stem + ".weight", shape))
        read_tensor(reads, conv_mod.bias, stem + ".bias")

    def read_snake(reads, sn, stem):
        read_tensor(reads, sn.alpha, stem + ".alpha")
        read_tensor(reads, sn.beta, stem + ".beta")

    def scaled(reads, w, name, by):
        """`w` the checkpoint tensor `name` times the declared factor `by`."""
        if not reads.reads_weights:
            reads.reads_leaf(w, name)
            return
        reads.push(tensor(w.name + ".scaled", src(name).scale_by(by), stored(name), shape = w.shape, internal = True))
        want = encoding(w.dtype)
        reads.push(tensor(w.name, cast_to(out(w.name + ".scaled"), stored(name), want), want, shape = w.shape))

    def negated(reads, w, name):
        """`w` the checkpoint tensor `name` negated."""
        if not reads.reads_weights:
            reads.reads_leaf(w, name)
            return
        reads.push(tensor(w.name + ".negated", src(name).scale(-1.0), stored(name), shape = w.shape, internal = True))
        want = encoding(w.dtype)
        reads.push(tensor(w.name, cast_to(out(w.name + ".negated"), stored(name), want), want, shape = w.shape))

    def factor(reads, name, shape):
        """The checkpoint tensor `name` read as `shape`, declared to scale by."""
        if not reads.reads_weights:
            return None
        reads.push(tensor(name + ".factor", as_plane(name, shape), stored(name), shape = shape, internal = True))
        return out(name + ".factor")

    def read_codec(reads, codec_mod):
        """The speech tokenizer's decoder (`decoder.` in its own safetensors)."""
        q = codec_mod.quantizer
        p = codec_mod.prenet
        d = codec_mod.decoder

        books = [dec + "quantizer.rvq_first.vq.layers.0._codebook"]
        books += [dec + "quantizer.rvq_rest.vq.layers.{}._codebook".format(k) for k in range(c.pred_books)]
        parts = []
        if not reads.reads_weights:
            reads.reads_leaf(q.codes, [stem + leg for stem in books for leg in [".cluster_usage", ".embedding_sum"]])
            books = []
        for k, stem in enumerate(books):
            # A book's codes are its embedding sums over its usage counts.
            usage = stem + ".cluster_usage"
            reads.push(tensor("codec.usage.{}".format(k), src(usage).transmute([c.codec_book, 1], stored(usage)).unary("rsqrt"), stored(usage), shape = [c.codec_book, 1], internal = True))
            inv = out("codec.usage.{}".format(k))
            name = "codec.codes.{}".format(k)
            reads.push(tensor(name + ".half", src(stem + ".embedding_sum").scale_by(inv), stored(usage), shape = [c.codec_book, c.codec_dim], internal = True))
            reads.push(tensor(name, out(name + ".half").scale_by(inv), stored(usage), shape = [c.codec_book, c.codec_dim], internal = True))
            parts.append(out(name))
        if parts:
            want = encoding(q.codes.dtype)
            reads.push(tensor(q.codes.name, cast_to(concat(0, parts), stored(books[0] + ".cluster_usage"), want), want, shape = q.codes.shape))
        first = dec + "quantizer.rvq_first.output_proj.weight"
        rest = dec + "quantizer.rvq_rest.output_proj.weight"
        read_expr(reads, q.project, [first, rest], lambda: concat(0, [as_plane(first, [c.codec_latent, c.codec_dim]), as_plane(rest, [c.codec_latent, c.codec_dim])]))

        pre = dec + "pre_conv.conv.weight"
        read_expr(reads, p.pre.w, pre, lambda: src(pre).permute([c.codec_pre, c.codec_latent, 3], [0, 2, 1], stored(pre)).transmute([c.codec_pre, 3 * c.codec_latent], stored(pre)))
        read_tensor(reads, p.pre.bias, dec + "pre_conv.conv.bias")
        t = dec + "pre_transformer."
        read_rows(reads, p, under(t, prenet_rows))
        for l, w in enumerate(p.layers):
            n = lambda s: "{}layers.{}.{}".format(t, l, s)
            # Each layer scale folds into the projection it scales.
            scale = n("self_attn_layer_scale.scale")
            scaled(reads, w.o, n("self_attn.o_proj.weight"), factor(reads, scale, [c.codec_hidden, 1]))
            scale = n("mlp_layer_scale.scale")
            scaled(reads, w.mlp.down, n("mlp.down_proj.weight"), factor(reads, scale, [c.codec_hidden, 1]))

        for i, u in enumerate(d.upsamplers):
            r = c.codec_up[i]
            n = lambda s: "{}upsample.{}.{}".format(dec, i, s)
            w = n("0.conv.weight")
            read_expr(reads, u.w.w, w, lambda: src(w).permute([c.codec_pre, c.codec_pre, r], [1, 2, 0], stored(w)).transmute([r * c.codec_pre, c.codec_pre], stored(w)))
            read_expr(reads, u.w.bias, n("0.conv.bias"), lambda: src(n("0.conv.bias")).gather(0, [o // r for o in range(r * c.codec_pre)]))
            read_expr(reads, u.dw.w, n("1.dwconv.conv.weight"), lambda: as_plane(n("1.dwconv.conv.weight"), [c.codec_pre, 7]))
            read_tensor(reads, u.dw.bias, n("1.dwconv.conv.bias"))
            read_tensor(reads, u.norm.w, n("1.norm.weight"))
            read_tensor(reads, u.norm.bias, n("1.norm.bias"))
            read_tensor(reads, u.fc1.w, n("1.pwconv1.weight"))
            read_tensor(reads, u.fc1.bias, n("1.pwconv1.bias"))
            read_tensor(reads, u.fc2, n("1.pwconv2.weight"))
            negated(reads, u.fc2_bias, n("1.pwconv2.bias"))
            read_tensor(reads, u.gamma, n("1.gamma"))

        read_causal_conv(reads, d.first, dec + "decoder.0.conv", [c.codec_width, c.codec_pre * 7])
        c_in = c.codec_width
        for i, b in enumerate(d.blocks):
            r = c.codec_rates[i]
            n = lambda s: "{}decoder.{}.block.{}".format(dec, i + 1, s)
            c_out = c_in // 2
            read_snake(reads, b.snake, n("0"))
            up = n("1.conv.weight")
            # The transposed conv as a causal conv of two taps (the frame before,
            # then the frame) into `r` phases a channel.
            read_expr(reads, b.up.w, up, lambda: src(up).permute([c_in, c_out, 2, r], [1, 3, 0, 2], stored(up), flip = [3]).transmute([c_out * r, 2 * c_in], stored(up)))
            read_expr(reads, b.up.bias, n("1.conv.bias"), lambda: src(n("1.conv.bias")).gather(0, [o // r for o in range(r * c_out)]))
            for j, unit in enumerate(b.units):
                at = lambda s: n("{}.{}".format(2 + j, s))
                read_snake(reads, unit.snake1, at("act1"))
                read_causal_conv(reads, unit.conv1, at("conv1.conv"), [c_out, c_out * 7])
                read_snake(reads, unit.snake2, at("act2"))
                read_expr(reads, unit.conv2.w, at("conv2.conv.weight"), lambda: as_plane(at("conv2.conv.weight"), [c_out, c_out]))
                read_tensor(reads, unit.conv2.bias, at("conv2.conv.bias"))
            c_in = c_out
        read_snake(reads, d.snake, dec + "decoder.5")
        last = dec + "decoder.6.conv"
        read_expr(reads, d.last.w, last + ".weight", lambda: concat(0, [as_plane(last + ".weight", [1, c_in * 7]), fill(0.0, [1, c_in * 7], stored(last + ".weight"))]))
        read_expr(reads, d.last.bias, last + ".bias", lambda: concat(0, [src(last + ".bias"), fill(0.0, [1], stored(last + ".bias"))]))

    def read(reads, m):
        read_tensor(reads, m.text_embed, "talker.model.text_embedding.weight")
        read_linear(reads, m.text_fc1, "talker.text_projection.linear_fc1")
        read_linear(reads, m.text_fc2, "talker.text_projection.linear_fc2")
        table = ["talker.model.codec_embedding.weight"]
        table += ["talker.code_predictor.model.codec_embedding.{}.weight".format(j) for j in range(c.pred_books)]
        read_expr(reads, m.codec_embed, table, lambda: concat(0, [src(name) for name in table] + [fill(0.0, [1, c.hidden], stored(table[0]))]))
        read_tensor(reads, m.talker_head, "talker.codec_head.weight")
        heads = ["talker.code_predictor.lm_head.{}.weight".format(j) for j in range(c.pred_books)]
        read_expr(reads, m.books_head, heads, lambda: concat(0, [as_plane(name, [1, c.book_size, c.pred_hidden]) for name in heads] + [fill(0.0, [1, c.book_size, c.pred_hidden], stored(heads[0]))]))
        if m.pred_proj != None:
            read_linear(reads, m.pred_proj, "talker.code_predictor.small_to_mtp_projection")
        read_rows(reads, m.talker, under("talker.model.", stack_rows))
        read_rows(reads, m.predictor, under("talker.code_predictor.model.", stack_rows))
        read_codec(reads, m.codec)

    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("talker.code_predictor.lm_head.0.weight") and has("talker.code_predictor.small_to_mtp_projection.weight") == (s.pred_proj != None),
            extra = lambda b, s: read(b, s),
        ),
    ]
