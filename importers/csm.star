# How a release of Sesame's CSM is read onto the program `models/csm.poem`
# makes: Hugging Face's safetensors, the backbone, the depth decoder and the
# Mimi codec in one release. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor")

def cast_to(expr, held, want):
    """`expr`, held as `held`, read as `want`: cast only where they differ (a
    cast to the encoding it is held in plans as no load)."""
    return expr if held == want else expr.cast(want)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])

    def as_plane(name, shape):
        return src(name).transmute(shape, stored(name))

    def read_ln(reads, ln, stem):
        read_tensor(reads, ln.w, stem + ".weight")
        read_tensor(reads, ln.bias, stem + ".bias")

    def read_conv(reads, cv, stem, biased = True):
        name = stem + ".weight"
        read_expr(reads, cv.w, name, lambda: as_plane(name, cv.w.shape))
        if biased:
            read_tensor(reads, cv.bias, stem + ".bias")

    def read_llama(reads, stack, pfx):
        for l, layer in enumerate(stack.layers):
            lp = "{}layers.{}.".format(pfx, l)
            read_tensor(reads, layer.attn_norm.w, lp + "input_layernorm.weight")
            read_tensor(reads, layer.attn.q, lp + "self_attn.q_proj.weight")
            read_tensor(reads, layer.attn.k, lp + "self_attn.k_proj.weight")
            read_tensor(reads, layer.attn.v, lp + "self_attn.v_proj.weight")
            read_tensor(reads, layer.attn.o, lp + "self_attn.o_proj.weight")
            read_tensor(reads, layer.mlp_norm.w, lp + "post_attention_layernorm.weight")
            read_tensor(reads, layer.mlp.gate, lp + "mlp.gate_proj.weight")
            read_tensor(reads, layer.mlp.up, lp + "mlp.up_proj.weight")
            read_tensor(reads, layer.mlp.down, lp + "mlp.down_proj.weight")
        read_tensor(reads, stack.norm.w, pfx + "norm.weight")

    def read_mimi_tf(reads, tf, pfx):
        for l, layer in enumerate(tf.layers):
            lp = "{}layers.{}.".format(pfx, l)
            read_ln(reads, layer.attn_norm, lp + "input_layernorm")
            read_tensor(reads, layer.q, lp + "self_attn.q_proj.weight")
            read_tensor(reads, layer.k, lp + "self_attn.k_proj.weight")
            read_tensor(reads, layer.v, lp + "self_attn.v_proj.weight")
            read_tensor(reads, layer.o, lp + "self_attn.o_proj.weight")
            read_tensor(reads, layer.attn_scale, lp + "self_attn_layer_scale.scale")
            read_ln(reads, layer.mlp_norm, lp + "post_attention_layernorm")
            read_tensor(reads, layer.fc1, lp + "mlp.fc1.weight")
            read_tensor(reads, layer.fc2, lp + "mlp.fc2.weight")
            read_tensor(reads, layer.mlp_scale, lp + "mlp_layer_scale.scale")

    def read_codec(reads, cm):
        cp = "codec_model."
        enc_ratios = list(reversed(c.codec_ratios))
        read_conv(reads, cm.encoder.first, cp + "encoder.layers.0.conv")
        for i in range(len(enc_ratios)):
            rb = 3 * i + 1
            read_conv(reads, cm.encoder.blocks[i].conv1, "{}encoder.layers.{}.block.1.conv".format(cp, rb))
            read_conv(reads, cm.encoder.blocks[i].conv2, "{}encoder.layers.{}.block.3.conv".format(cp, rb))
            read_conv(reads, cm.encoder.downs[i], "{}encoder.layers.{}.conv".format(cp, 3 * i + 3))
        read_conv(reads, cm.encoder.last, "{}encoder.layers.{}.conv".format(cp, 3 * len(enc_ratios) + 2))

        read_mimi_tf(reads, cm.enc_tf, cp + "encoder_transformer.")
        read_conv(reads, cm.downsample.conv, cp + "downsample.conv", biased = False)

        sem = cp + "quantizer.semantic_residual_vector_quantizer."
        ac = cp + "quantizer.acoustic_residual_vector_quantizer."
        read_expr(reads, cm.quantizer.sem_in, sem + "input_proj.weight", lambda: as_plane(sem + "input_proj.weight", [c.codec_codebook_dim, c.codec_hidden]))
        read_expr(reads, cm.quantizer.ac_in, ac + "input_proj.weight", lambda: as_plane(ac + "input_proj.weight", [c.codec_codebook_dim, c.codec_hidden]))
        read_expr(reads, cm.quantizer.out_proj, [sem + "output_proj.weight", ac + "output_proj.weight"], lambda: concat(0, [
                as_plane(sem + "output_proj.weight", [c.codec_hidden, c.codec_codebook_dim]),
                as_plane(ac + "output_proj.weight", [c.codec_hidden, c.codec_codebook_dim]),
            ]))
        books = [sem + "layers.{}.codebook".format(k) for k in range(c.codec_semantic_books)]
        books += [ac + "layers.{}.codebook".format(k) for k in range(c.codec_acoustic_books)]
        parts = []
        if not reads.reads_weights:
            reads.reads_leaf(cm.quantizer.codes, [stem + leg for stem in books for leg in [".cluster_usage", ".embed_sum"]])
            books = []
        for k, stem in enumerate(books):
            usage = stem + ".cluster_usage"
            inv_name = "csm.mimi.usage.{}".format(k)
            code_name = "csm.mimi.codes.{}".format(k)
            reads.push(tensor(inv_name, src(usage).transmute([c.codec_codebook_size, 1], stored(usage)).unary("recip"), stored(usage), shape = [c.codec_codebook_size, 1], internal = True))
            reads.push(tensor(code_name, src(stem + ".embed_sum").scale_by(out(inv_name)), stored(usage), shape = [c.codec_codebook_size, c.codec_codebook_dim], internal = True))
            parts.append(out(code_name))
        if parts:
            want = encoding(cm.quantizer.codes.dtype)
            reads.push(tensor(cm.quantizer.codes.name, cast_to(concat(0, parts), stored(books[0] + ".cluster_usage"), want), want, shape = cm.quantizer.codes.shape))

        up_w = cp + "upsample.conv.weight"
        r = c.codec_down_stride
        for p_idx, phase_cv in enumerate(cm.upsample.phases):
            read_expr(reads, phase_cv.w, up_w, lambda: src(up_w).permute([c.codec_hidden, 2, r], [2, 0, 1], stored(up_w), flip = [2]).slice(0, p_idx, 1).transmute([c.codec_hidden, 2], stored(up_w)))

        read_mimi_tf(reads, cm.dec_tf, cp + "decoder_transformer.")

        read_conv(reads, cm.decoder.first, cp + "decoder.layers.0.conv")
        ch = c.codec_filters
        for _ in c.codec_ratios:
            ch = 2 * ch
        for i, ratio in enumerate(c.codec_ratios):
            c_out = ch // 2
            up_stem = "{}decoder.layers.{}.conv".format(cp, 3 * i + 2)
            up_name = up_stem + ".weight"
            read_expr(reads, cm.decoder.ups[i].w, up_name, lambda: src(up_name).permute([ch, c_out, 2, ratio], [1, 3, 0, 2], stored(up_name), flip = [3]).transmute([c_out * ratio, 2 * ch], stored(up_name)))
            read_expr(reads, cm.decoder.ups[i].bias, up_stem + ".bias", lambda: src(up_stem + ".bias").gather(0, [o // ratio for o in range(ratio * c_out)]))
            rb = 3 * i + 3
            read_conv(reads, cm.decoder.blocks[i].conv1, "{}decoder.layers.{}.block.1.conv".format(cp, rb))
            read_conv(reads, cm.decoder.blocks[i].conv2, "{}decoder.layers.{}.block.3.conv".format(cp, rb))
            ch = c_out
        read_conv(reads, cm.decoder.last, "{}decoder.layers.{}.conv".format(cp, 3 * len(c.codec_ratios) + 2))

    def read(reads, m):
        # The text's rows, then the zero row a frame's row names.
        te = "embed_text_tokens.weight"
        read_expr(reads, m.text_embed, te, lambda: concat(0, [src(te), fill(0.0, [1, c.hidden], stored(te))]))
        ae = "depth_decoder.model.embed_tokens.weight"
        read_expr(reads, m.audio_embed, ae, lambda: concat(0, [src(ae), fill(0.0, [1, c.hidden], stored(ae))]))
        read_llama(reads, m.backbone, "backbone_model.")
        read_tensor(reads, m.lm_head, "lm_head.weight")
        read_tensor(reads, m.depth_proj, "depth_decoder.model.inputs_embeds_projector.weight")
        read_llama(reads, m.depth, "depth_decoder.model.")
        # HF stores codebooks_head as [31, depth_hidden, vocab]; transpose to
        # [31, vocab, depth_hidden] and pad 1 zero head for even Vulkan routing.
        cb = "depth_decoder.codebooks_head.weight"
        read_expr(reads, m.books_head, cb, lambda: concat(0, [
                src(cb).slice(0, b, 1).permute([1, c.depth_hidden, c.vocab], [0, 2, 1], stored(cb))
                for b in range(c.depth_books)
            ] + [fill(0.0, [1, c.vocab, c.depth_hidden], stored(cb))]))
        read_codec(reads, m.codec)

    return [
        checkpoint(
            "hf",
            recognizes = lambda chk: has("backbone_model.layers.0.self_attn.q_proj.weight") and has("depth_decoder.codebooks_head.weight") and has("codec_model.upsample.conv.weight"),
            extra = lambda b, s: read(b, s),
        ),
    ]
