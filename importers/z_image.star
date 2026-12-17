# How a release of Z-Image is read onto the program `models/z_image.poem`
# makes: a diffusers pipeline (`dit.`, `te.`, `vae.`), or, for a model of the
# transformer alone, a bare transformer. Each weight is read under its
# canonical name, the path of its field in the model's state.

load("./lib/staged.star", "via")

def checkpoints_of(c):
    # The checkpoint orders patch features `(ph, pw, c)`; `conv.patchify` packs `(c, ph, pw)`.
    patch_order = [
        (ph * c.patch + pw) * c.channels + ch
        for ch in range(c.channels)
        for ph in range(c.patch)
        for pw in range(c.patch)
    ]

    def read_biased(reads, proj, stem):
        reads.read(proj.w, stem + ".weight")
        reads.read(proj.bias, stem + ".bias")

    def read_conv(reads, conv_mod, stem):
        name = stem + ".weight"
        reads.read_expr(conv_mod.w, src(name).transmute(conv_mod.w.shape, stored(name)), names = name)
        reads.read(conv_mod.bias, stem + ".bias")

    def conv_head(reads, conv_mod, stem, rows_stored):
        kernel = stem + ".weight"
        natural = list(conv_mod.w.shape)
        natural[0] = rows_stored
        rows = conv_mod.w.shape[0]
        reads.read_expr(conv_mod.w, src(kernel).transmute(natural, stored(kernel)).slice(0, 0, rows), names = kernel)
        bias = stem + ".bias"
        held = stored(bias)
        want = encoding(conv_mod.bias.dtype)
        head = conv_mod.bias.name + ".head"
        reads.push(tensor(head, src(bias).slice(0, 0, rows), held, shape = conv_mod.bias.shape, internal = True))
        reads.push(tensor(conv_mod.bias.name, out(head) if want == held else out(head).cast(want), want, shape = conv_mod.bias.shape))

    def read_group_norm(reads, n, stem):
        reads.read(n.w, stem + ".weight")
        reads.read(n.bias, stem + ".bias")

    def read_resnet(reads, r, stem):
        read_group_norm(reads, r.norm1, stem + ".norm1")
        read_conv(reads, r.conv1, stem + ".conv1")
        read_group_norm(reads, r.norm2, stem + ".norm2")
        read_conv(reads, r.conv2, stem + ".conv2")
        if r.shortcut != None:
            read_conv(reads, r.shortcut, stem + ".conv_shortcut")

    def read_mid(reads, mid, stem):
        read_resnet(reads, mid.res0, stem + ".resnets.0")
        a = mid.attn
        n = lambda s: stem + ".attentions.0." + s
        read_group_norm(reads, a.norm, n("group_norm"))
        read_biased(reads, a.q, n("to_q"))
        read_biased(reads, a.k, n("to_k"))
        read_biased(reads, a.v, n("to_v"))
        read_biased(reads, a.out, n("to_out.0"))
        read_resnet(reads, mid.res1, stem + ".resnets.1")

    def read_vae(reads, v, encoder_out_stored):
        at = lambda tail: "vae." + tail
        d = v.decoder
        read_conv(reads, d.conv_in, at("decoder.conv_in"))
        read_mid(reads, d.mid, at("decoder.mid_block"))
        for i, up in enumerate(d.up):
            for r, block in enumerate(up.resnets):
                read_resnet(reads, block, at("decoder.up_blocks.{}.resnets.{}".format(i, r)))
            if up.upsample != None:
                read_conv(reads, up.upsample, at("decoder.up_blocks.{}.upsamplers.0.conv".format(i)))
        read_group_norm(reads, d.norm_out, at("decoder.conv_norm_out"))
        read_conv(reads, d.conv_out, at("decoder.conv_out"))

        e = v.encoder
        read_conv(reads, e.conv_in, at("encoder.conv_in"))
        for i, down in enumerate(e.down):
            for r, block in enumerate(down.resnets):
                read_resnet(reads, block, at("encoder.down_blocks.{}.resnets.{}".format(i, r)))
            if down.downsample != None:
                read_conv(reads, down.downsample, at("encoder.down_blocks.{}.downsamplers.0.conv".format(i)))
        read_mid(reads, e.mid, at("encoder.mid_block"))
        read_group_norm(reads, e.norm_out, at("encoder.conv_norm_out"))
        conv_head(reads, e.conv_out, at("encoder.conv_out"), encoder_out_stored)

    def read_te(reads, te, prefix):
        reads.read(te.embed, prefix + "embed_tokens.weight")
        for l, w in enumerate(te.layers):
            n = lambda s: "{}layers.{}.{}".format(prefix, l, s)
            reads.read(w.attn_norm.w, n("input_layernorm.weight"))
            reads.read(w.q, n("self_attn.q_proj.weight"))
            reads.read(w.k, n("self_attn.k_proj.weight"))
            reads.read(w.v, n("self_attn.v_proj.weight"))
            reads.read(w.o, n("self_attn.o_proj.weight"))
            reads.read(w.q_norm.w, n("self_attn.q_norm.weight"))
            reads.read(w.k_norm.w, n("self_attn.k_norm.weight"))
            reads.read(w.mlp_norm.w, n("post_attention_layernorm.weight"))
            reads.read(w.mlp.gate, n("mlp.gate_proj.weight"))
            reads.read(w.mlp.up, n("mlp.up_proj.weight"))
            reads.read(w.mlp.down, n("mlp.down_proj.weight"))

    def raw_of(w, name, what):
        held = stored(name)
        if held.raw == None:
            fail("`{}`: `{}` is stored {}; {}".format(w.name, name, held, what))
        return held.raw

    def pad_table(reads, w, token):
        """`w`'s scale half -1 and its shift half the learned `token`: a pad
        row's flag 1 modulates the row into the token."""
        if reads.note(w, token):
            return
        dt = raw_of(w, token, "a pad token is a raw float row")
        dim = w.shape[0] // 2
        reads.read_expr(w, concat(0, [
            constant(w.name, [-1.0] * dim, [dim, 1], dt),
            src(token).transmute([dim, 1], raw(dt)),
        ]))

    def read_block(reads, b, stem):
        n = lambda s: stem + "." + s
        if b.ada != None:
            read_biased(reads, b.ada, n("adaLN_modulation.0"))
        reads.read(b.attn_norm1.w, n("attention_norm1.weight"))
        reads.read(b.attn_norm2.w, n("attention_norm2.weight"))
        reads.read(b.ffn_norm1.w, n("ffn_norm1.weight"))
        reads.read(b.ffn_norm2.w, n("ffn_norm2.weight"))
        reads.read(b.attn.q, n("attention.to_q.weight"))
        reads.read(b.attn.k, n("attention.to_k.weight"))
        reads.read(b.attn.v, n("attention.to_v.weight"))
        reads.read(b.attn.q_norm.w, n("attention.norm_q.weight"))
        reads.read(b.attn.k_norm.w, n("attention.norm_k.weight"))
        reads.read(b.attn.out, n("attention.to_out.0.weight"))
        reads.read(b.mlp.gate, n("feed_forward.w1.weight"))
        reads.read(b.mlp.up, n("feed_forward.w3.weight"))
        reads.read(b.mlp.down, n("feed_forward.w2.weight"))

    def read_dit(reads, d, prefix):
        at = lambda tail: prefix + tail
        x_embed = at("all_x_embedder.2-1")
        reads.read_expr(d.x_embed.w, src(x_embed + ".weight").gather(1, patch_order), names = x_embed + ".weight")
        reads.read(d.x_embed.bias, x_embed + ".bias")
        reads.read(d.cap_norm.w, at("cap_embedder.0.weight"))
        read_biased(reads, d.cap_embed, at("cap_embedder.1"))
        pad_table(reads, d.cap_pad_mod, at("cap_pad_token"))
        pad_table(reads, d.x_pad_mod, at("x_pad_token"))
        read_biased(reads, d.t_mlp0, at("t_embedder.mlp.0"))
        read_biased(reads, d.t_mlp1, at("t_embedder.mlp.2"))
        for stem, blocks in [
            ("noise_refiner", d.noise_refiner),
            ("context_refiner", d.context_refiner),
            ("layers", d.layers),
        ]:
            for i, b in enumerate(blocks):
                read_block(reads, b, at("{}.{}".format(stem, i)))
        read_biased(reads, d.final_ada, at("all_final_layer.2-1.adaLN_modulation.1"))
        final = at("all_final_layer.2-1.linear")
        reads.read_expr(d.final_linear.w, src(final + ".weight").gather(0, patch_order), names = final + ".weight")
        reads.read_expr(d.final_linear.bias, src(final + ".bias").gather(0, patch_order), names = final + ".bias")

    def read(reads, m, prefix):
        read_dit(reads, m.dit, prefix)
        if m.te != None:
            read_te(reads, m.te, "te.model.")
        if m.vae != None:
            read_vae(reads, m.vae, 2 * c.channels)

    # Its patch embedder: any pipeline holds tensors under `dit.`.
    image = lambda prefix: has(prefix + "all_x_embedder.2-1.weight")
    entries = [checkpoint(
        "hf",
        recognizes = lambda checkpoint: image("dit."),
        extra = via(lambda reads, m: read(reads, m, "dit.")),
    )]
    if not c.has_te:
        entries.append(checkpoint(
            "hf",
            recognizes = lambda checkpoint: image(""),
            extra = via(lambda reads, m: read(reads, m, "")),
        ))
    return entries

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer/tokenizer.json"])
    return checkpoints_of(m.dims)
