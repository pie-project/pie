# How a release is read onto the program `models/flux3.poem` makes. Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/staged.star", "via")

def checkpoints_of(c):
    def read_biased(reads, proj, stem):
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

    def read_group_norm(reads, n, stem):
        reads.read(n.w, stem + ".weight")
        reads.read(n.bias, stem + ".bias")

    def read_resnet(reads, r, stem):
        read_group_norm(reads, r.norm1, stem + ".norm1")
        read_conv(reads, r.conv1, stem + ".conv1")
        read_group_norm(reads, r.norm2, stem + ".norm2")
        read_conv(reads, r.conv2, stem + ".conv2")
        if r.shortcut != None:
            sc = stem + (".conv_shortcut" if has(stem + ".conv_shortcut.weight") else ".nin_shortcut")
            read_conv(reads, r.shortcut, sc)

    def read_mid(reads, mid, stem):
        if has(stem + ".resnets.0.conv1.weight"):
            read_resnet(reads, mid.res0, stem + ".resnets.0")
            a = mid.attn
            n = lambda s: stem + ".attentions.0." + s
            read_group_norm(reads, a.norm, n("group_norm"))
            read_biased(reads, a.q, n("to_q"))
            read_biased(reads, a.k, n("to_k"))
            read_biased(reads, a.v, n("to_v"))
            read_biased(reads, a.out, n("to_out.0"))
            read_resnet(reads, mid.res1, stem + ".resnets.1")
        else:
            read_resnet(reads, mid.res0, stem + ".block_1")
            a = mid.attn
            n = lambda s: stem + ".attn_1." + s
            read_group_norm(reads, a.norm, n("norm"))
            for leg, nm in [(a.q, "q"), (a.k, "k"), (a.v, "v"), (a.out, "proj_out")]:
                wname = n(nm) + ".weight"
                reads.read_expr(leg.w, src(wname).transmute(leg.w.shape, stored(wname)), names = wname)
                reads.read(leg.bias, n(nm) + ".bias")
            read_resnet(reads, mid.res1, stem + ".block_2")

    def batch_norm(reads, v, mean, var):
        if reads.probing:
            reads.note(v.bn_scale, var)
            reads.note(v.bn_rscale, var)
            reads.note(v.bn_mean, mean)
            return
        bn_eps = 1e-4
        held = stored(var)
        shape = v.bn_scale.shape
        var_eps = v.bn_scale.name + ".var_eps"
        reads.push(tensor(var_eps, src(var).bias(bn_eps), held, shape = shape, internal = True))
        for plane, op in [(v.bn_scale, "sqrt"), (v.bn_rscale, "rsqrt")]:
            root = plane.name + ".of_var"
            reads.push(tensor(root, out(var_eps).unary(op), held, shape = shape, internal = True))
            want = encoding(plane.dtype)
            reads.push(tensor(plane.name, out(root) if want == held else out(root).cast(want), want, shape = shape))
        reads.read(v.bn_mean, mean)
        want = encoding(v.bn_zero.dtype)
        shape = v.bn_zero.shape
        reads.push(tensor(v.bn_zero.name, fill(0.0, shape, raw(want.raw)), want, shape = shape))

    def read_vae(reads, v):
        at = lambda tail: "vae." + tail
        batch_norm(reads, v, at("bn.running_mean"), at("bn.running_var"))
        if has(at("post_quant_conv.weight")):
            read_conv(reads, v.post_quant_conv, at("post_quant_conv"))
            conv_head(reads, v.quant_conv, at("quant_conv"), 64)
        else:
            read_conv(reads, v.post_quant_conv, at("decoder.post_quant_conv"))
            conv_head(reads, v.quant_conv, at("encoder.quant_conv"), 64)
        diffusers = has(at("decoder.mid_block.resnets.0.conv1.weight"))
        read_conv(reads, v.dec_in, at("decoder.conv_in"))
        read_mid(reads, v.dec_mid, at("decoder.mid_block" if diffusers else "decoder.mid"))
        n_up = len(v.dec_up)
        for i, up in enumerate(v.dec_up):
            for r, block in enumerate(up.resnets):
                stem = at("decoder.up_blocks.{}.resnets.{}".format(i, r)) if diffusers else at("decoder.up.{}.block.{}".format(n_up - 1 - i, r))
                read_resnet(reads, block, stem)
            if up.upsample != None:
                stem = at("decoder.up_blocks.{}.upsamplers.0.conv".format(i)) if diffusers else at("decoder.up.{}.upsample.conv".format(n_up - 1 - i))
                read_conv(reads, up.upsample, stem)
        read_group_norm(reads, v.dec_norm, at("decoder.conv_norm_out" if diffusers else "decoder.norm_out"))
        read_conv(reads, v.dec_out, at("decoder.conv_out"))

        read_conv(reads, v.enc_in, at("encoder.conv_in"))
        for i, down in enumerate(v.enc_down):
            for r, block in enumerate(down.resnets):
                stem = at("encoder.down_blocks.{}.resnets.{}".format(i, r)) if diffusers else at("encoder.down.{}.block.{}".format(i, r))
                read_resnet(reads, block, stem)
            if down.downsample != None:
                stem = at("encoder.down_blocks.{}.downsamplers.0.conv".format(i)) if diffusers else at("encoder.down.{}.downsample.conv".format(i))
                read_conv(reads, down.downsample, stem)
        read_mid(reads, v.enc_mid, at("encoder.mid_block" if diffusers else "encoder.mid"))
        read_group_norm(reads, v.enc_norm, at("encoder.conv_norm_out" if diffusers else "encoder.norm_out"))
        read_conv(reads, v.enc_out, at("encoder.conv_out"))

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

    def read_stream(reads, blk, stem):
        reads.read(blk.q, stem + ".attn.to_q.weight")
        reads.read(blk.k, stem + ".attn.to_k.weight")
        reads.read(blk.v, stem + ".attn.to_v.weight")
        reads.read(blk.q_norm.w, stem + ".attn.norm_q.weight")
        reads.read(blk.k_norm.w, stem + ".attn.norm_k.weight")
        reads.read(blk.out, stem + ".attn.to_out.0.weight")
        reads.read(blk.ff_in, stem + ".ff.linear_in.weight")
        reads.read(blk.ff_out, stem + ".ff.linear_out.weight")

    def read_dit(reads, d, p):
        dim = c.dim
        mod3 = lambda w, name: reads.read_expr(w, concat(0, [src(name).slice(0, i * dim, dim) for i in [1, 0, 2]]), names = name)
        reads.read(d.x_embed_img, p + "x_embedders.image.weight")
        reads.read(d.x_embed_cond, p + "x_embedders.image_cond.weight")
        reads.read(d.context_embed, p + "context_embedder.weight")
        reads.read(d.t_embed.linear_1, p + "timestep_embedder.linear_1.weight")
        reads.read(d.t_embed.linear_2, p + "timestep_embedder.linear_2.weight")
        if d.t_target_embed != None:
            reads.read(d.t_target_embed.linear_1, p + "target_timestep_embedder.linear_1.weight")
            reads.read(d.t_target_embed.linear_2, p + "target_timestep_embedder.linear_2.weight")
        mod3(d.early_mod_img, p + "early_stream_modulations.image.linear.weight")
        mod3(d.early_mod_cond, p + "early_stream_modulations.image_cond.linear.weight")
        mod3(d.early_mod_txt, p + "early_stream_modulations.txt.linear.weight")
        mod3(d.single_mod_img, p + "single_stream_modulations.image.linear.weight")
        mod3(d.single_mod_cond, p + "single_stream_modulations.image_cond.linear.weight")
        mod3(d.single_mod_txt, p + "single_stream_modulations.txt.linear.weight")
        for i, b in enumerate(d.early):
            read_stream(reads, b.img, p + "mode_blocks.image.{}".format(i))
            read_stream(reads, b.cond, p + "mode_blocks.image_cond.{}".format(i))
            read_stream(reads, b.txt, p + "txt_mode_blocks.{}".format(i))
        for i, b in enumerate(d.single):
            read_stream(reads, b, p + "single_transformer_blocks.{}".format(i))
        reads.read(d.norm_out, p + "norm_out.linear.weight")
        reads.read(d.proj_out, p + "proj_out.weight")

    def read(reads, m, p):
        read_dit(reads, m.dit, p)
        if has_prefix("te."):
            read_te(reads, m.te)
        if has_prefix("vae."):
            read_vae(reads, m.vae)

    return [
        checkpoint(
            "hf",
            recognizes = lambda chk: has("dit.early_stream_modulations.image.linear.weight") or has("early_stream_modulations.image.linear.weight"),
            extra = via(lambda reads, m: read(reads, m, "dit." if has("dit.early_stream_modulations.image.linear.weight") else "")),
        ),
    ]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["text_encoder/tokenizer.json"])
    return checkpoints_of(c)
