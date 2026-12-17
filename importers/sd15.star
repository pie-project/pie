# How a release is read onto the program `models/sd15.poem` makes. Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/staged.star", "via")

def checkpoints_of(c):

    def read_b(reads, proj, stem):
        reads.read(proj.w, stem + ".weight")
        reads.read(proj.bias, stem + ".bias")

    def read_proj1x1(reads, proj, stem):
        wname = stem + ".weight"
        reads.read_expr(proj.w, src(wname).transmute(proj.w.shape, stored(wname)), names = wname)
        reads.read(proj.bias, stem + ".bias")

    def read_gn(reads, n, stem):
        reads.read(n.w, stem + ".weight")
        reads.read(n.bias, stem + ".bias")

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

    def read_unet_resnet(reads, r, stem):
        read_gn(reads, r.norm1, stem + ".norm1")
        read_conv(reads, r.conv1, stem + ".conv1")
        read_b(reads, r.time_proj, stem + ".time_emb_proj")
        read_gn(reads, r.norm2, stem + ".norm2")
        read_conv(reads, r.conv2, stem + ".conv2")
        if r.shortcut != None:
            read_conv(reads, r.shortcut, stem + ".conv_shortcut")

    def read_spatial_transformer(reads, st, stem):
        read_gn(reads, st.norm, stem + ".norm")
        read_proj1x1(reads, st.proj_in, stem + ".proj_in")
        for i, b in enumerate(st.blocks):
            bp = "{}.transformer_blocks.{}.".format(stem, i)
            read_gn(reads, b.norm1, bp + "norm1")
            reads.read(b.attn1_q, bp + "attn1.to_q.weight")
            reads.read(b.attn1_k, bp + "attn1.to_k.weight")
            reads.read(b.attn1_v, bp + "attn1.to_v.weight")
            read_b(reads, b.attn1_out, bp + "attn1.to_out.0")
            read_gn(reads, b.norm2, bp + "norm2")
            reads.read(b.attn2_q, bp + "attn2.to_q.weight")
            reads.read(b.attn2_k, bp + "attn2.to_k.weight")
            reads.read(b.attn2_v, bp + "attn2.to_v.weight")
            read_b(reads, b.attn2_out, bp + "attn2.to_out.0")
            read_gn(reads, b.norm3, bp + "norm3")
            read_b(reads, b.ff_in, bp + "ff.net.0.proj")
            read_b(reads, b.ff_out, bp + "ff.net.2")
        read_proj1x1(reads, st.proj_out, stem + ".proj_out")

    def read_unet(reads, u, p):
        read_b(reads, u.time_embed.linear_1, p + "time_embedding.linear_1")
        read_b(reads, u.time_embed.linear_2, p + "time_embedding.linear_2")
        read_conv(reads, u.conv_in, p + "conv_in")

        for i, (stage_r, stage_a, dnc) in enumerate(zip(u.down_res, u.down_attn, u.down_conv)):
            for r, (res, attn) in enumerate(zip(stage_r, stage_a)):
                read_unet_resnet(reads, res, "{}down_blocks.{}.resnets.{}".format(p, i, r))
                if attn != None:
                    read_spatial_transformer(reads, attn, "{}down_blocks.{}.attentions.{}".format(p, i, r))
            if dnc != None:
                read_conv(reads, dnc, "{}down_blocks.{}.downsamplers.0.conv".format(p, i))

        read_unet_resnet(reads, u.mid_res0, p + "mid_block.resnets.0")
        read_spatial_transformer(reads, u.mid_attn, p + "mid_block.attentions.0")
        read_unet_resnet(reads, u.mid_res1, p + "mid_block.resnets.1")

        for i, (stage_r, stage_a, upc) in enumerate(zip(u.up_res, u.up_attn, u.up_conv)):
            for r, (res, attn) in enumerate(zip(stage_r, stage_a)):
                read_unet_resnet(reads, res, "{}up_blocks.{}.resnets.{}".format(p, i, r))
                if attn != None:
                    read_spatial_transformer(reads, attn, "{}up_blocks.{}.attentions.{}".format(p, i, r))
            if upc != None:
                read_conv(reads, upc, "{}up_blocks.{}.upsamplers.0.conv".format(p, i))

        read_gn(reads, u.conv_norm_out, p + "conv_norm_out")
        read_conv(reads, u.conv_out, p + "conv_out")

    def read_clip(reads, te, p):
        reads.read(te.embed, p + "text_model.embeddings.token_embedding.weight")
        reads.read(te.pos_embed, p + "text_model.embeddings.position_embedding.weight")
        for l, w in enumerate(te.layers):
            bp = "{}text_model.encoder.layers.{}.".format(p, l)
            read_gn(reads, w.norm1, bp + "layer_norm1")
            read_b(reads, w.q, bp + "self_attn.q_proj")
            read_b(reads, w.k, bp + "self_attn.k_proj")
            read_b(reads, w.v, bp + "self_attn.v_proj")
            read_b(reads, w.o, bp + "self_attn.out_proj")
            read_gn(reads, w.norm2, bp + "layer_norm2")
            read_b(reads, w.fc1, bp + "mlp.fc1")
            read_b(reads, w.fc2, bp + "mlp.fc2")
        read_gn(reads, te.final_norm, p + "text_model.final_layer_norm")

    def read_vae_resnet(reads, r, stem):
        read_gn(reads, r.norm1, stem + ".norm1")
        read_conv(reads, r.conv1, stem + ".conv1")
        read_gn(reads, r.norm2, stem + ".norm2")
        read_conv(reads, r.conv2, stem + ".conv2")
        if r.shortcut != None:
            sc = stem + (".conv_shortcut" if has(stem + ".conv_shortcut.weight") else ".nin_shortcut")
            read_conv(reads, r.shortcut, sc)

    def read_vae_mid(reads, mid, stem):
        if has(stem + ".resnets.0.conv1.weight"):
            read_vae_resnet(reads, mid.res0, stem + ".resnets.0")
            n = lambda s: stem + ".attentions.0." + s
            read_gn(reads, mid.norm, n("group_norm"))
            if has(n("to_q.weight")):
                read_b(reads, mid.q, n("to_q"))
                read_b(reads, mid.k, n("to_k"))
                read_b(reads, mid.v, n("to_v"))
                read_b(reads, mid.out, n("to_out.0"))
            else:
                read_b(reads, mid.q, n("query"))
                read_b(reads, mid.k, n("key"))
                read_b(reads, mid.v, n("value"))
                read_b(reads, mid.out, n("proj_attn"))
            read_vae_resnet(reads, mid.res1, stem + ".resnets.1")
        else:
            read_vae_resnet(reads, mid.res0, stem + ".block_1")
            n = lambda s: stem + ".attn_1." + s
            read_gn(reads, mid.norm, n("norm"))
            for leg, nm in [(mid.q, "q"), (mid.k, "k"), (mid.v, "v"), (mid.out, "proj_out")]:
                wname = n(nm) + ".weight"
                reads.read_expr(leg.w, src(wname).transmute(leg.w.shape, stored(wname)), names = wname)
                reads.read(leg.bias, n(nm) + ".bias")
            read_vae_resnet(reads, mid.res1, stem + ".block_2")

    def read_vae(reads, v):
        at = lambda tail: "vae." + tail
        read_conv(reads, v.post_quant_conv, at("post_quant_conv"))
        conv_head(reads, v.quant_conv, at("quant_conv"), 2 * c.latent_ch)
        diffusers = has(at("decoder.mid_block.resnets.0.conv1.weight"))
        read_conv(reads, v.dec_in, at("decoder.conv_in"))
        read_vae_mid(reads, v.dec_mid, at("decoder.mid_block" if diffusers else "decoder.mid"))
        n_up = len(v.dec_up_res)
        for i, (stage, upc) in enumerate(zip(v.dec_up_res, v.dec_up_conv)):
            for r, block in enumerate(stage):
                stem = at("decoder.up_blocks.{}.resnets.{}".format(i, r)) if diffusers else at("decoder.up.{}.block.{}".format(n_up - 1 - i, r))
                read_vae_resnet(reads, block, stem)
            if upc != None:
                stem = at("decoder.up_blocks.{}.upsamplers.0.conv".format(i)) if diffusers else at("decoder.up.{}.upsample.conv".format(n_up - 1 - i))
                read_conv(reads, upc, stem)
        read_gn(reads, v.dec_norm, at("decoder.conv_norm_out" if diffusers else "decoder.norm_out"))
        read_conv(reads, v.dec_out, at("decoder.conv_out"))

        read_conv(reads, v.enc_in, at("encoder.conv_in"))
        for i, (stage, dnc) in enumerate(zip(v.enc_dn_res, v.enc_dn_conv)):
            for r, block in enumerate(stage):
                stem = at("encoder.down_blocks.{}.resnets.{}".format(i, r)) if diffusers else at("encoder.down.{}.block.{}".format(i, r))
                read_vae_resnet(reads, block, stem)
            if dnc != None:
                stem = at("encoder.down_blocks.{}.downsamplers.0.conv".format(i)) if diffusers else at("encoder.down.{}.downsample.conv".format(i))
                read_conv(reads, dnc, stem)
        read_vae_mid(reads, v.enc_mid, at("encoder.mid_block" if diffusers else "encoder.mid"))
        read_gn(reads, v.enc_norm, at("encoder.conv_norm_out" if diffusers else "encoder.norm_out"))
        read_conv(reads, v.enc_out, at("encoder.conv_out"))

    def unet_prefix():
        if has("unet.down_blocks.3.resnets.0.conv1.weight"):
            return "unet."
        if has("dit.down_blocks.3.resnets.0.conv1.weight"):
            return "dit."
        return ""

    def read(reads, m):
        read_unet(reads, m.unet, unet_prefix())
        if has("te.text_model.embeddings.token_embedding.weight"):
            read_clip(reads, m.te, "te.")
        elif has("text_encoder.text_model.embeddings.token_embedding.weight"):
            read_clip(reads, m.te, "text_encoder.")
        if has_prefix("vae."):
            read_vae(reads, m.vae)

    return [
        checkpoint(
            "hf",
            recognizes = lambda chk: (
                (
                    has("unet.down_blocks.3.resnets.0.conv1.weight")
                    and not has("unet.add_embedding.linear_1.weight")
                )
                or (
                    has("dit.down_blocks.3.resnets.0.conv1.weight")
                    and not has("dit.add_embedding.linear_1.weight")
                )
                or (
                    has("down_blocks.3.resnets.0.conv1.weight")
                    and not has("add_embedding.linear_1.weight")
                )
            ),
            extra = via(read),
        ),
    ]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer/vocab.json+tokenizer/merges.txt"])
    return checkpoints_of(c)
