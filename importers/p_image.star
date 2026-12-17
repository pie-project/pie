# How a release is read onto the program `models/p_image.poem` makes. Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/staged.star", "via")

def checkpoints_of(c):

    def read_b(reads, proj, stem):
        reads.read(proj.w, stem + ".weight")
        reads.read(proj.bias, stem + ".bias")

    def read_gn(reads, n, stem):
        reads.read(n.w, stem + ".weight")
        reads.read(n.bias, stem + ".bias")

    def reordered(e, order, width, axis = 0):
        return concat(axis, [e.slice(axis, i * width, width) for i in order])

    def read_mod(reads, proj, stem, order, width):
        rows = lambda e: reordered(e, order, width)
        reads.read_over(proj.w, stem + ".weight", rows)
        reads.read_over(proj.bias, stem + ".bias", rows)

    def slice_row_biased(reads, proj, stem, start, length):
        reads.read_over(proj.w, stem + ".weight", lambda e: e.slice(0, start, length))
        reads.read_over(proj.bias, stem + ".bias", lambda e: e.slice(0, start, length))

    def read_conv(reads, cv, stem):
        name = stem + ".weight"
        reads.read_expr(cv.w, src(name).transmute(cv.w.shape, stored(name)), names = name)
        reads.read(cv.bias, stem + ".bias")

    def conv_head(reads, cv, stem, rows_stored):
        kernel = stem + ".weight"
        natural = list(cv.w.shape)
        natural[0] = rows_stored
        rows = cv.w.shape[0]
        reads.read_expr(cv.w, src(kernel).transmute(natural, stored(kernel)).slice(0, 0, rows), names = kernel)
        bias = stem + ".bias"
        held = stored(bias)
        want = encoding(cv.bias.dtype)
        head = cv.bias.name + ".head"
        reads.push(tensor(head, src(bias).slice(0, 0, rows), held, shape = cv.bias.shape, internal = True))
        reads.push(tensor(cv.bias.name, out(head) if want == held else out(head).cast(want), want, shape = cv.bias.shape))

    def read_dit_block_common(reads, b, stem):
        reads.read(b.norm1.w, stem + ".norm1.weight")
        reads.read(b.norm2.w, stem + ".norm2.weight")
        reads.read(b.attn.q, stem + ".attn.to_q.weight")
        reads.read(b.attn.k, stem + ".attn.to_k.weight")
        reads.read(b.attn.v, stem + ".attn.to_v.weight")
        reads.read(b.attn.q_norm.w, stem + ".attn.norm_q.weight")
        reads.read(b.attn.k_norm.w, stem + ".attn.norm_k.weight")
        reads.read(b.attn.out, stem + ".attn.to_out.0.weight")
        reads.read_over(b.mlp.fc1, stem + ".ff.net.0.proj.weight", lambda e: reordered(e, [1, 0], c.inter))
        reads.read(b.mlp.fc2, stem + ".ff.net.2.weight")

    def read_dit(reads, d, p):
        h_dim = c.hidden
        order6 = [1, 0, 2, 4, 3, 5]
        read_b(reads, d.proj_in, p + "proj_in")
        read_b(reads, d.condition, p + "context_embedder")
        read_b(reads, d.t_in, p + "time_embedder.linear_1")
        read_b(reads, d.t_out, p + "time_embedder.linear_2")

        for i, b in enumerate(d.refine):
            read_dit_block_common(reads, b, p + "token_refiner.refiner_blocks.{}".format(i))
        reads.read(d.refine_norm.w, p + "token_refiner.final_norm.weight")

        for i, b in enumerate(d.blocks):
            stem = p + "transformer_blocks.{}".format(i)
            read_dit_block_common(reads, b, stem)
            read_mod(reads, b.adaln_img, stem + ".adaln_proj.linear", order6, h_dim)
            read_mod(reads, b.adaln_txt, stem + ".adaln_proj.linear", [6 + k for k in order6], h_dim)

        reads.read(d.final_norm.w, p + "norm_out.norm.weight")
        read_mod(reads, d.final_adaln, p + "norm_out.linear", [1, 0], h_dim)
        read_b(reads, d.proj_out, p + "proj_out")

    def read_te(reads, te):
        prefix = "te.model.language_model." if has("te.model.language_model.embed_tokens.weight") else "te.model."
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
        reads.read(te.norm.w, prefix + "norm.weight")

        tcp = "text_connector." if has("text_connector.proj.weight") else "tc."
        reads.read(te.tc_in_mean, tcp + "input_mean")
        std_name = tcp + "input_std"
        if not reads.note(te.tc_in_rstd, std_name):
            held = stored(std_name)
            want = encoding(te.tc_in_rstd.dtype)
            inv = te.tc_in_rstd.name + ".inv"
            reads.push(tensor(inv, src(std_name).unary("recip"), held, shape = te.tc_in_rstd.shape, internal = True))
            reads.push(tensor(te.tc_in_rstd.name, out(inv) if want == held else out(inv).cast(want), want, shape = te.tc_in_rstd.shape))
        reads.read(te.tc_proj, tcp + "proj.weight")
        reads.read(te.tc_out_std, tcp + "output_std")
        reads.read(te.tc_out_mean, tcp + "output_mean")
        reads.read(te.tc_sink, tcp + "sink_embedding")

    def read_vae_resnet(reads, r, stem):
        read_gn(reads, r.norm1, stem + ".norm1")
        read_conv(reads, r.conv1, stem + ".conv1")
        read_gn(reads, r.norm2, stem + ".norm2")
        read_conv(reads, r.conv2, stem + ".conv2")
        if r.shortcut != None:
            read_conv(reads, r.shortcut, stem + ".conv_shortcut")

    def read_vae(reads, v):
        at = lambda tail: "vae." + tail
        dim = c.vae_dec_dim
        read_conv(reads, v.post_quant_conv, at("post_quant_conv"))
        read_b(reads, v.dec_proj_in, at("decoder.proj_in"))
        comfy_dec = has(at("decoder.transformer_blocks.0.attn.to_qkv.weight"))
        for i, b in enumerate(v.dec_blocks):
            bp = at("decoder.transformer_blocks.{}.".format(i))
            reads.read(b.norm1.w, bp + "norm1.weight")
            reads.read(b.norm2.w, bp + "norm2.weight")
            reads.read(b.scale1, bp + "scale1")
            reads.read(b.scale2, bp + "scale2")
            if comfy_dec:
                slice_row_biased(reads, b.q, bp + "attn.to_qkv", 0, dim)
                slice_row_biased(reads, b.k, bp + "attn.to_qkv", dim, dim)
                slice_row_biased(reads, b.v, bp + "attn.to_qkv", 2 * dim, dim)
                read_b(reads, b.out, bp + "attn.to_out")
                read_b(reads, b.ff_in, bp + "ff.w1")
                read_b(reads, b.ff_out, bp + "ff.w2")
            else:
                read_b(reads, b.q, bp + "attn.to_q")
                read_b(reads, b.k, bp + "attn.to_k")
                read_b(reads, b.v, bp + "attn.to_v")
                read_b(reads, b.out, bp + "attn.to_out.0")
                read_mod(reads, b.ff_in, bp + "ff.net.0.proj", [1, 0], c.vae_dec_inter)
                read_b(reads, b.ff_out, bp + "ff.net.2")
        read_gn(reads, v.dec_norm_out, at("decoder.norm_out"))
        read_b(reads, v.dec_proj_out, at("decoder.proj_out"))

        read_conv(reads, v.enc_in, at("encoder.conv_in"))
        for i, (stage, dnc) in enumerate(zip(v.enc_dn_res, v.enc_dn_conv)):
            for r, block in enumerate(stage):
                read_vae_resnet(reads, block, at("encoder.down_blocks.{}.resnets.{}".format(i, r)))
            if dnc != None:
                read_conv(reads, dnc, at("encoder.down_blocks.{}.downsamplers.0.conv".format(i)))
        read_gn(reads, v.enc_norm, at("encoder.norm_out"))
        read_conv(reads, v.enc_out, at("encoder.conv_out"))
        conv_head(reads, v.quant_conv, at("quant_conv"), 2 * c.latent_ch)

    def read(reads, m, p):
        read_dit(reads, m.dit, p)
        if has_prefix("te."):
            read_te(reads, m.te)
        if has_prefix("vae."):
            read_vae(reads, m.vae)

    return [
        checkpoint(
            "hf",
            # Its blocks' shared modulation: FLUX.1 and SD3.5 hold the same
            # attention names.
            recognizes = lambda chk: (
                has("dit.transformer_blocks.0.adaln_proj.linear.weight")
                or has("transformer_blocks.0.adaln_proj.linear.weight")
            ),
            extra = via(lambda reads, m: read(
                reads,
                m,
                "dit." if has("dit.transformer_blocks.0.attn.to_q.weight") else "",
            )),
        ),
    ]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer/tokenizer.json"])
    return checkpoints_of(c)
