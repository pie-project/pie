# How a release is read onto the program `models/sd35.poem` makes. Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/staged.star", "via")

def checkpoints_of(c):

    def read_b(reads, proj, stem):
        reads.read(proj.w, stem + ".weight")
        reads.read(proj.bias, stem + ".bias")

    def reordered(e, order, width, axis = 0):
        return concat(axis, [e.slice(axis, i * width, width) for i in order])

    def read_mod(reads, proj, stem, order, width):
        rows = lambda e: reordered(e, order, width)
        reads.read_over(proj.w, stem + ".weight", rows)
        reads.read_over(proj.bias, stem + ".bias", rows)

    def slice_row_biased(reads, proj, stem, start, length):
        reads.read_over(proj.w, stem + ".weight", lambda e: e.slice(0, start, length))
        reads.read_over(proj.bias, stem + ".bias", lambda e: e.slice(0, start, length))

    def read_flat(reads, w, name):
        reads.read_expr(w, src(name).transmute(w.shape, stored(name)), names = name)

    def read_conv(reads, cv, stem):
        name = stem + ".weight"
        reads.read_expr(cv.w, src(name).transmute(cv.w.shape, stored(name)), names = name)
        reads.read(cv.bias, stem + ".bias")

    def read_gn(reads, n, stem):
        reads.read(n.w, stem + ".weight")
        reads.read(n.bias, stem + ".bias")

    def read_resnet(reads, r, stem):
        read_gn(reads, r.norm1, stem + ".norm1")
        read_conv(reads, r.conv1, stem + ".conv1")
        read_gn(reads, r.norm2, stem + ".norm2")
        read_conv(reads, r.conv2, stem + ".conv2")
        if r.shortcut != None:
            sc = stem + (".conv_shortcut" if has(stem + ".conv_shortcut.weight") else ".nin_shortcut")
            read_conv(reads, r.shortcut, sc)

    def read_mid(reads, mid, stem):
        if has(stem + ".resnets.0.conv1.weight"):
            read_resnet(reads, mid.res0, stem + ".resnets.0")
            n = lambda s: stem + ".attentions.0." + s
            read_gn(reads, mid.norm, n("group_norm"))
            read_b(reads, mid.q, n("to_q"))
            read_b(reads, mid.k, n("to_k"))
            read_b(reads, mid.v, n("to_v"))
            read_b(reads, mid.out, n("to_out.0"))
            read_resnet(reads, mid.res1, stem + ".resnets.1")
        else:
            read_resnet(reads, mid.res0, stem + ".block_1")
            n = lambda s: stem + ".attn_1." + s
            read_gn(reads, mid.norm, n("norm"))
            for leg, nm in [(mid.q, "q"), (mid.k, "k"), (mid.v, "v"), (mid.out, "proj_out")]:
                wname = n(nm) + ".weight"
                reads.read_expr(leg.w, src(wname).transmute(leg.w.shape, stored(wname)), names = wname)
                reads.read(leg.bias, n(nm) + ".bias")
            read_resnet(reads, mid.res1, stem + ".block_2")

    def read_vae(reads, v, p):
        at = lambda tail: p + tail
        diffusers = has(at("decoder.mid_block.resnets.0.conv1.weight"))
        read_conv(reads, v.dec_in, at("decoder.conv_in"))
        read_mid(reads, v.dec_mid, at("decoder.mid_block" if diffusers else "decoder.mid"))
        n_up = len(v.dec_up_res)
        for i, (stage, upc) in enumerate(zip(v.dec_up_res, v.dec_up_conv)):
            for r, block in enumerate(stage):
                stem = at("decoder.up_blocks.{}.resnets.{}".format(i, r)) if diffusers else at("decoder.up.{}.block.{}".format(n_up - 1 - i, r))
                read_resnet(reads, block, stem)
            if upc != None:
                stem = at("decoder.up_blocks.{}.upsamplers.0.conv".format(i)) if diffusers else at("decoder.up.{}.upsample.conv".format(n_up - 1 - i))
                read_conv(reads, upc, stem)
        read_gn(reads, v.dec_norm, at("decoder.conv_norm_out" if diffusers else "decoder.norm_out"))
        read_conv(reads, v.dec_out, at("decoder.conv_out"))

        read_conv(reads, v.enc_in, at("encoder.conv_in"))
        for i, (stage, dnc) in enumerate(zip(v.enc_dn_res, v.enc_dn_conv)):
            for r, block in enumerate(stage):
                stem = at("encoder.down_blocks.{}.resnets.{}".format(i, r)) if diffusers else at("encoder.down.{}.block.{}".format(i, r))
                read_resnet(reads, block, stem)
            if dnc != None:
                stem = at("encoder.down_blocks.{}.downsamplers.0.conv".format(i)) if diffusers else at("encoder.down.{}.downsample.conv".format(i))
                read_conv(reads, dnc, stem)
        read_mid(reads, v.enc_mid, at("encoder.mid_block" if diffusers else "encoder.mid"))
        read_gn(reads, v.enc_norm, at("encoder.conv_norm_out" if diffusers else "encoder.norm_out"))
        read_conv(reads, v.enc_out, at("encoder.conv_out"))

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
        if te.text_proj != None:
            reads.read(te.text_proj, p + "text_projection.weight")

    def read_t5(reads, te, p):
        emb = p + ("shared.weight" if has(p + "shared.weight") else "encoder.embed_tokens.weight")
        reads.read(te.embed, emb)
        reads.read(te.rel_bias, p + "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")
        for l, w in enumerate(te.layers):
            attn = lambda s: "{}encoder.block.{}.layer.0.{}".format(p, l, s)
            ffn = lambda s: "{}encoder.block.{}.layer.1.{}".format(p, l, s)
            reads.read(w.attn_norm.w, attn("layer_norm.weight"))
            reads.read(w.q, attn("SelfAttention.q.weight"))
            reads.read(w.k, attn("SelfAttention.k.weight"))
            reads.read(w.v, attn("SelfAttention.v.weight"))
            reads.read(w.o, attn("SelfAttention.o.weight"))
            reads.read(w.ffn_norm.w, ffn("layer_norm.weight"))
            reads.read(w.wi_0, ffn("DenseReluDense.wi_0.weight"))
            reads.read(w.wi_1, ffn("DenseReluDense.wi_1.weight"))
            reads.read(w.wo, ffn("DenseReluDense.wo.weight"))
        reads.read(te.final_norm.w, p + "encoder.final_layer_norm.weight")

    def read_extras(reads, m):
        for p in ["te1.", "te.", "text_encoder.", "clip_l."]:
            if has(p + "text_model.embeddings.token_embedding.weight"):
                read_clip(reads, m.te1, p)
                break
        for p in ["te2.", "text_encoder_2.", "clip_g."]:
            if has(p + "text_model.embeddings.token_embedding.weight"):
                read_clip(reads, m.te2, p)
                break
        for p in ["te3.", "text_encoder_3.", "t5.", "t5xxl."]:
            if has(p + "encoder.block.0.layer.0.SelfAttention.q.weight"):
                read_t5(reads, m.te3, p)
                break
        if has_prefix("first_stage_model."):
            read_vae(reads, m.vae, "first_stage_model.")
        elif has_prefix("dit.first_stage_model."):
            read_vae(reads, m.vae, "dit.first_stage_model.")
        elif has_prefix("vae."):
            read_vae(reads, m.vae, "vae.")

    def read_dit_comfy(reads, d, p):
        dim = c.dim
        read_flat(reads, d.x_embed.w, p + "x_embedder.proj.weight")
        reads.read(d.x_embed.bias, p + "x_embedder.proj.bias")
        read_flat(reads, d.pos_embed, p + "pos_embed")
        read_b(reads, d.context_embed, p + "context_embedder")
        read_b(reads, d.t_embed.linear_1, p + "t_embedder.mlp.0")
        read_b(reads, d.t_embed.linear_2, p + "t_embedder.mlp.2")
        read_b(reads, d.y_embed.linear_1, p + "y_embedder.mlp.0")
        read_b(reads, d.y_embed.linear_2, p + "y_embedder.mlp.2")

        for i, b in enumerate(d.blocks):
            bp = "{}joint_blocks.{}.".format(p, i)
            xb = bp + "x_block."
            img_order = [1, 0, 2, 4, 3, 5, 7, 6, 8] if b.dual != None else [1, 0, 2, 4, 3, 5]
            read_mod(reads, b.img_mod, xb + "adaLN_modulation.1", img_order, dim)
            slice_row_biased(reads, b.img_q, xb + "attn.qkv", 0, dim)
            slice_row_biased(reads, b.img_k, xb + "attn.qkv", dim, dim)
            slice_row_biased(reads, b.img_v, xb + "attn.qkv", 2 * dim, dim)
            reads.read(b.img_q_norm.w, xb + "attn.ln_q.weight")
            reads.read(b.img_k_norm.w, xb + "attn.ln_k.weight")
            read_b(reads, b.img_out, xb + "attn.proj")
            if b.dual != None:
                slice_row_biased(reads, b.dual.q, xb + "attn2.qkv", 0, dim)
                slice_row_biased(reads, b.dual.k, xb + "attn2.qkv", dim, dim)
                slice_row_biased(reads, b.dual.v, xb + "attn2.qkv", 2 * dim, dim)
                reads.read(b.dual.q_norm.w, xb + "attn2.ln_q.weight")
                reads.read(b.dual.k_norm.w, xb + "attn2.ln_k.weight")
                read_b(reads, b.dual.out, xb + "attn2.proj")
            read_b(reads, b.img_ff_in, xb + "mlp.fc1")
            read_b(reads, b.img_ff_out, xb + "mlp.fc2")

            cb = bp + "context_block."
            txt_order = [1, 0] if b.txt_out == None else [1, 0, 2, 4, 3, 5]
            read_mod(reads, b.txt_mod, cb + "adaLN_modulation.1", txt_order, dim)
            slice_row_biased(reads, b.txt_q, cb + "attn.qkv", 0, dim)
            slice_row_biased(reads, b.txt_k, cb + "attn.qkv", dim, dim)
            slice_row_biased(reads, b.txt_v, cb + "attn.qkv", 2 * dim, dim)
            reads.read(b.txt_q_norm.w, cb + "attn.ln_q.weight")
            reads.read(b.txt_k_norm.w, cb + "attn.ln_k.weight")
            if b.txt_out != None:
                read_b(reads, b.txt_out, cb + "attn.proj")
                read_b(reads, b.txt_ff_in, cb + "mlp.fc1")
                read_b(reads, b.txt_ff_out, cb + "mlp.fc2")

        read_mod(reads, d.norm_out, p + "final_layer.adaLN_modulation.1", [1, 0], dim)
        read_patch_out(reads, d.proj_out, p + "final_layer.linear", c.latent_ch, c.patch)

    def read_dit_diffusers(reads, d, p):
        dim = c.dim
        read_flat(reads, d.x_embed.w, p + "pos_embed.proj.weight")
        reads.read(d.x_embed.bias, p + "pos_embed.proj.bias")
        read_flat(reads, d.pos_embed, p + "pos_embed.pos_embed")
        read_b(reads, d.context_embed, p + "context_embedder")
        read_b(reads, d.t_embed.linear_1, p + "time_text_embed.timestep_embedder.linear_1")
        read_b(reads, d.t_embed.linear_2, p + "time_text_embed.timestep_embedder.linear_2")
        read_b(reads, d.y_embed.linear_1, p + "time_text_embed.text_embedder.linear_1")
        read_b(reads, d.y_embed.linear_2, p + "time_text_embed.text_embedder.linear_2")

        for i, b in enumerate(d.blocks):
            bp = "{}transformer_blocks.{}.".format(p, i)
            img_order = [1, 0, 2, 4, 3, 5, 7, 6, 8] if b.dual != None else [1, 0, 2, 4, 3, 5]
            read_mod(reads, b.img_mod, bp + "norm1.linear", img_order, dim)
            read_b(reads, b.img_q, bp + "attn.to_q")
            read_b(reads, b.img_k, bp + "attn.to_k")
            read_b(reads, b.img_v, bp + "attn.to_v")
            reads.read(b.img_q_norm.w, bp + "attn.norm_q.weight")
            reads.read(b.img_k_norm.w, bp + "attn.norm_k.weight")
            read_b(reads, b.img_out, bp + "attn.to_out.0")
            if b.dual != None:
                read_b(reads, b.dual.q, bp + "attn2.to_q")
                read_b(reads, b.dual.k, bp + "attn2.to_k")
                read_b(reads, b.dual.v, bp + "attn2.to_v")
                reads.read(b.dual.q_norm.w, bp + "attn2.norm_q.weight")
                reads.read(b.dual.k_norm.w, bp + "attn2.norm_k.weight")
                read_b(reads, b.dual.out, bp + "attn2.to_out.0")
            read_b(reads, b.img_ff_in, bp + "ff.net.0.proj")
            read_b(reads, b.img_ff_out, bp + "ff.net.2")

            if b.txt_out == None:
                read_b(reads, b.txt_mod, bp + "norm1_context.linear")
            else:
                read_mod(reads, b.txt_mod, bp + "norm1_context.linear", [1, 0, 2, 4, 3, 5], dim)
            read_b(reads, b.txt_q, bp + "attn.add_q_proj")
            read_b(reads, b.txt_k, bp + "attn.add_k_proj")
            read_b(reads, b.txt_v, bp + "attn.add_v_proj")
            reads.read(b.txt_q_norm.w, bp + "attn.norm_added_q.weight")
            reads.read(b.txt_k_norm.w, bp + "attn.norm_added_k.weight")
            if b.txt_out != None:
                read_b(reads, b.txt_out, bp + "attn.to_add_out")
                read_b(reads, b.txt_ff_in, bp + "ff_context.net.0.proj")
                read_b(reads, b.txt_ff_out, bp + "ff_context.net.2")

        read_b(reads, d.norm_out, p + "norm_out.linear")
        read_patch_out(reads, d.proj_out, p + "proj_out", c.latent_ch, c.patch)

    def read_comfy(reads, m):
        if has("model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight"):
            p = "model.diffusion_model."
        elif has("dit.model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight"):
            p = "dit.model.diffusion_model."
        elif has("dit.joint_blocks.0.x_block.attn.qkv.weight"):
            p = "dit."
        else:
            p = ""
        read_dit_comfy(reads, m.dit, p)
        read_extras(reads, m)

    def read_diffusers(reads, m):
        if has("dit.transformer_blocks.0.attn.to_q.weight"):
            p = "dit."
        elif has("transformer.transformer_blocks.0.attn.to_q.weight"):
            p = "transformer."
        else:
            p = ""
        read_dit_diffusers(reads, m.dit, p)
        read_extras(reads, m)

    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight")
                or has("dit.model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight")
                or has("dit.joint_blocks.0.x_block.attn.qkv.weight")
                or has("joint_blocks.0.x_block.attn.qkv.weight")
            ),
            extra = via(read_comfy),
        ),
        checkpoint(
            "hf",
            # Its table of positions: FLUX.1 and P-Image hold the same
            # block names.
            recognizes = lambda ckpt: any([has(p + "pos_embed.pos_embed") for p in ["dit.", "transformer.", ""]]),
            extra = via(read_diffusers),
        ),
    ]

def read_patch_out(reads, proj, stem, channels, patch):
    """The release's final projection, its rows a patch's channels last
    (its unpatchify is `nhwpqc -> nchpwq`), read in the order unpatchify
    takes them: channels first."""
    cells = patch * patch
    rows = [q * channels + k for k in range(channels) for q in range(cells)]
    reads.read_expr(proj.w, src(stem + ".weight").gather(0, rows), names = stem + ".weight")
    reads.read_expr(proj.bias, src(stem + ".bias").gather(0, rows), names = stem + ".bias")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    # The two CLIPs', then T5's: the `text`, `text_2` and `text_3` readings'.
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer/vocab.json+tokenizer/merges.txt"])
    if s.tokenizer_2 != None:
        b.read_tokenizer(s.tokenizer_2, ["tokenizer_2/vocab.json+tokenizer_2/merges.txt"])
    if s.tokenizer_3 != None:
        b.read_tokenizer(s.tokenizer_3, ["tokenizer_3/tokenizer.json"])
    return checkpoints_of(c)
