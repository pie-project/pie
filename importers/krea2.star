# How a release is read onto the program `models/krea2.poem` makes. Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/staged.star", "via")

def checkpoints_of(c):

    def read_b(reads, proj, stem):
        reads.read(proj.w, stem + ".weight")
        reads.read(proj.bias, stem + ".bias")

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

    def read_gamma(reads, w, name):
        reads.read_expr(w, src(name).transmute(w.shape, stored(name)), names = name)

    def read_resnet(reads, r, stem):
        read_gamma(reads, r.norm1.w, stem + ".residual.0.gamma")
        read_conv(reads, r.conv1, stem + ".residual.2")
        read_gamma(reads, r.norm2.w, stem + ".residual.3.gamma")
        read_conv(reads, r.conv2, stem + ".residual.6")
        if r.shortcut != None:
            read_conv(reads, r.shortcut, stem + ".shortcut")

    def read_mid(reads, mid, stem):
        read_resnet(reads, mid.res0, stem + ".0")
        n = lambda s: stem + ".1." + s
        read_gamma(reads, mid.norm.w, n("norm.gamma"))
        for leg, nm in [(mid.to_qkv, "to_qkv"), (mid.proj, "proj")]:
            wname = n(nm) + ".weight"
            reads.read_expr(leg.w, src(wname).transmute(leg.w.shape, stored(wname)), names = wname)
            reads.read(leg.bias, n(nm) + ".bias")
        read_resnet(reads, mid.res1, stem + ".2")

    def read_vae(reads, v):
        at = lambda tail: "vae." + tail
        read_conv(reads, v.post_quant_conv, at("conv2"))
        conv_head(reads, v.quant_conv, at("conv1"), 2 * c.latent_ch)

        read_conv(reads, v.dec_in, at("decoder.conv1"))
        read_mid(reads, v.dec_mid, at("decoder.middle"))
        idx = 0
        for stage, upc in zip(v.dec_up_res, v.dec_up_conv):
            for block in stage:
                read_resnet(reads, block, at("decoder.upsamples.{}".format(idx)))
                idx += 1
            if upc != None:
                read_conv(reads, upc, at("decoder.upsamples.{}.resample.1".format(idx)))
                idx += 1
        read_gamma(reads, v.dec_norm.w, at("decoder.head.0.gamma"))
        read_conv(reads, v.dec_out, at("decoder.head.2"))

        read_conv(reads, v.enc_in, at("encoder.conv1"))
        idx = 0
        for stage, dnc in zip(v.enc_dn_res, v.enc_dn_conv):
            for block in stage:
                read_resnet(reads, block, at("encoder.downsamples.{}".format(idx)))
                idx += 1
            if dnc != None:
                read_conv(reads, dnc, at("encoder.downsamples.{}.resample.1".format(idx)))
                idx += 1
        read_mid(reads, v.enc_mid, at("encoder.middle"))
        read_gamma(reads, v.enc_norm.w, at("encoder.head.0.gamma"))
        read_conv(reads, v.enc_out, at("encoder.head.2"))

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

    def read_fusion_block(reads, b, bp):
        reads.read(b.prenorm.w, bp + "prenorm.scale")
        reads.read(b.wq, bp + "attn.wq.weight")
        reads.read(b.wk, bp + "attn.wk.weight")
        reads.read(b.wv, bp + "attn.wv.weight")
        reads.read(b.q_norm.w, bp + "attn.qknorm.qnorm.scale")
        reads.read(b.k_norm.w, bp + "attn.qknorm.knorm.scale")
        reads.read(b.gate, bp + "attn.gate.weight")
        reads.read(b.wo, bp + "attn.wo.weight")
        reads.read(b.postnorm.w, bp + "postnorm.scale")
        reads.read(b.mlp.gate, bp + "mlp.gate.weight")
        reads.read(b.mlp.up, bp + "mlp.up.weight")
        reads.read(b.mlp.down, bp + "mlp.down.weight")

    def read_dit(reads, d, p):
        dim = c.dim
        read_b(reads, d.first, p + "first")
        read_b(reads, d.tmlp_0, p + "tmlp.0")
        read_b(reads, d.tmlp_2, p + "tmlp.2")
        read_b(reads, d.tproj, p + "tproj.1")

        n_taps = len(c.te_taps)
        proj_name = p + "txtfusion.projector.weight"
        for i, pw in enumerate(d.txtfusion.proj_w):
            reads.read_expr(pw, src(proj_name).transmute([n_taps], stored(proj_name)).slice(0, i, 1), names = proj_name)
        for i, b in enumerate(d.txtfusion.layerwise):
            read_fusion_block(reads, b, p + "txtfusion.layerwise_blocks.{}.".format(i))
        for i, b in enumerate(d.txtfusion.refiners):
            read_fusion_block(reads, b, p + "txtfusion.refiner_blocks.{}.".format(i))
        reads.read(d.txtfusion.txt_norm.w, p + "txtmlp.0.scale")
        read_b(reads, d.txtfusion.txt_fc1, p + "txtmlp.1")
        read_b(reads, d.txtfusion.txt_fc2, p + "txtmlp.3")

        for i, b in enumerate(d.blocks):
            bp = p + "blocks.{}.".format(i)
            reads.read(b.mod_lin, bp + "mod.lin")
            read_fusion_block(reads, b, bp)

        reads.read(d.last_norm.w, p + "last.norm.scale")
        lmod_name = p + "last.modulation.lin"
        reads.read_expr(d.last_mod, src(lmod_name).transmute([2 * dim], stored(lmod_name)), names = lmod_name)
        read_b(reads, d.last_linear, p + "last.linear")

    def read(reads, m, p):
        read_dit(reads, m.dit, p)
        if has_prefix("te."):
            read_te(reads, m.te)
        if has_prefix("vae."):
            read_vae(reads, m.vae)

    return [
        checkpoint(
            "hf",
            recognizes = lambda chk: has("dit.txtfusion.projector.weight") or has("txtfusion.projector.weight"),
            extra = via(lambda reads, m: read(reads, m, "dit." if has("dit.txtfusion.projector.weight") else "")),
        ),
    ]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer/tokenizer.json"])
    return checkpoints_of(c)
