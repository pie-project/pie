# How a release is read onto the program `models/flux.poem` makes. Each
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

    def slice_col(reads, w, name, start, length):
        reads.read_over(w, name, lambda e: e.slice(1, start, length))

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

    def read_vae(reads, v):
        at = lambda tail: "vae." + tail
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

    def read_t5(reads, te, p):
        reads.read(te.embed, p + "shared.weight")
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

    def read_clip(reads, clip, p):
        reads.read(clip.embed, p + "text_model.embeddings.token_embedding.weight")
        reads.read(clip.pos_embed, p + "text_model.embeddings.position_embedding.weight")
        for l, w in enumerate(clip.layers):
            bp = "{}text_model.encoder.layers.{}.".format(p, l)
            read_gn(reads, w.norm1, bp + "layer_norm1")
            read_b(reads, w.q, bp + "self_attn.q_proj")
            read_b(reads, w.k, bp + "self_attn.k_proj")
            read_b(reads, w.v, bp + "self_attn.v_proj")
            read_b(reads, w.o, bp + "self_attn.out_proj")
            read_gn(reads, w.norm2, bp + "layer_norm2")
            read_b(reads, w.fc1, bp + "mlp.fc1")
            read_b(reads, w.fc2, bp + "mlp.fc2")
        read_gn(reads, clip.final_norm, p + "text_model.final_layer_norm")

    def read_dit_diffusers(reads, d, p):
        dim = c.dim
        read_b(reads, d.x_embed, p + "x_embedder")
        read_b(reads, d.context_embed, p + "context_embedder")
        read_b(reads, d.t_embed.linear_1, p + "time_text_embed.timestep_embedder.linear_1")
        read_b(reads, d.t_embed.linear_2, p + "time_text_embed.timestep_embedder.linear_2")
        read_b(reads, d.vec_embed.linear_1, p + "time_text_embed.text_embedder.linear_1")
        read_b(reads, d.vec_embed.linear_2, p + "time_text_embed.text_embedder.linear_2")
        if d.g_embed != None:
            read_b(reads, d.g_embed.linear_1, p + "time_text_embed.guidance_embedder.linear_1")
            read_b(reads, d.g_embed.linear_2, p + "time_text_embed.guidance_embedder.linear_2")

        for i, b in enumerate(d.double):
            bp = p + "transformer_blocks.{}.".format(i)
            read_mod(reads, b.img.mod, bp + "norm1.linear", [1, 0, 2, 4, 3, 5], dim)
            read_b(reads, b.img.q, bp + "attn.to_q")
            read_b(reads, b.img.k, bp + "attn.to_k")
            read_b(reads, b.img.v, bp + "attn.to_v")
            reads.read(b.img.q_norm.w, bp + "attn.norm_q.weight")
            reads.read(b.img.k_norm.w, bp + "attn.norm_k.weight")
            read_b(reads, b.img.out, bp + "attn.to_out.0")
            read_b(reads, b.img.ff_in, bp + "ff.net.0.proj")
            read_b(reads, b.img.ff_out, bp + "ff.net.2")

            read_mod(reads, b.txt.mod, bp + "norm1_context.linear", [1, 0, 2, 4, 3, 5], dim)
            read_b(reads, b.txt.q, bp + "attn.add_q_proj")
            read_b(reads, b.txt.k, bp + "attn.add_k_proj")
            read_b(reads, b.txt.v, bp + "attn.add_v_proj")
            reads.read(b.txt.q_norm.w, bp + "attn.norm_added_q.weight")
            reads.read(b.txt.k_norm.w, bp + "attn.norm_added_k.weight")
            read_b(reads, b.txt.out, bp + "attn.to_add_out")
            read_b(reads, b.txt.ff_in, bp + "ff_context.net.0.proj")
            read_b(reads, b.txt.ff_out, bp + "ff_context.net.2")

        for i, b in enumerate(d.single):
            bp = p + "single_transformer_blocks.{}.".format(i)
            read_mod(reads, b.mod, bp + "norm.linear", [1, 0, 2], dim)
            read_b(reads, b.q, bp + "attn.to_q")
            read_b(reads, b.k, bp + "attn.to_k")
            read_b(reads, b.v, bp + "attn.to_v")
            reads.read(b.q_norm.w, bp + "attn.norm_q.weight")
            reads.read(b.k_norm.w, bp + "attn.norm_k.weight")
            read_b(reads, b.mlp_in, bp + "proj_mlp")
            slice_col(reads, b.out_attn.w, bp + "proj_out.weight", 0, dim)
            reads.read(b.out_attn.bias, bp + "proj_out.bias")
            slice_col(reads, b.out_mlp, bp + "proj_out.weight", dim, c.inter)

        read_b(reads, d.norm_out, p + "norm_out.linear")
        read_b(reads, d.proj_out, p + "proj_out")

    def read_dit_bfl(reads, d, p):
        dim = c.dim
        read_b(reads, d.x_embed, p + "img_in")
        read_b(reads, d.context_embed, p + "txt_in")
        read_b(reads, d.t_embed.linear_1, p + "time_in.in_layer")
        read_b(reads, d.t_embed.linear_2, p + "time_in.out_layer")
        read_b(reads, d.vec_embed.linear_1, p + "vector_in.in_layer")
        read_b(reads, d.vec_embed.linear_2, p + "vector_in.out_layer")
        if d.g_embed != None:
            read_b(reads, d.g_embed.linear_1, p + "guidance_in.in_layer")
            read_b(reads, d.g_embed.linear_2, p + "guidance_in.out_layer")

        for i, b in enumerate(d.double):
            bp = p + "double_blocks.{}.".format(i)
            for side, tag in [(b.img, "img"), (b.txt, "txt")]:
                read_mod(reads, side.mod, bp + tag + "_mod.lin", [1, 0, 2, 4, 3, 5], dim)
                slice_row_biased(reads, side.q, bp + tag + "_attn.qkv", 0, dim)
                slice_row_biased(reads, side.k, bp + tag + "_attn.qkv", dim, dim)
                slice_row_biased(reads, side.v, bp + tag + "_attn.qkv", 2 * dim, dim)
                reads.read(side.q_norm.w, bp + tag + "_attn.norm.query_norm.scale")
                reads.read(side.k_norm.w, bp + tag + "_attn.norm.key_norm.scale")
                read_b(reads, side.out, bp + tag + "_attn.proj")
                read_b(reads, side.ff_in, bp + tag + "_mlp.0")
                read_b(reads, side.ff_out, bp + tag + "_mlp.2")

        for i, b in enumerate(d.single):
            bp = p + "single_blocks.{}.".format(i)
            read_mod(reads, b.mod, bp + "modulation.lin", [1, 0, 2], dim)
            slice_row_biased(reads, b.q, bp + "linear1", 0, dim)
            slice_row_biased(reads, b.k, bp + "linear1", dim, dim)
            slice_row_biased(reads, b.v, bp + "linear1", 2 * dim, dim)
            slice_row_biased(reads, b.mlp_in, bp + "linear1", 3 * dim, c.inter)
            reads.read(b.q_norm.w, bp + "norm.query_norm.scale")
            reads.read(b.k_norm.w, bp + "norm.key_norm.scale")
            slice_col(reads, b.out_attn.w, bp + "linear2.weight", 0, dim)
            reads.read(b.out_attn.bias, bp + "linear2.bias")
            slice_col(reads, b.out_mlp, bp + "linear2.weight", dim, c.inter)

        read_mod(reads, d.norm_out, p + "final_layer.adaLN_modulation.1", [1, 0], dim)
        read_b(reads, d.proj_out, p + "final_layer.linear")

    def read_extras(reads, m):
        if has("te2.shared.weight"):
            read_t5(reads, m.te, "te2.")
        elif has("te.shared.weight"):
            read_t5(reads, m.te, "te.")
        if has("te.text_model.embeddings.token_embedding.weight"):
            read_clip(reads, m.clip, "te.")
        elif has("clip.text_model.embeddings.token_embedding.weight"):
            read_clip(reads, m.clip, "clip.")
        if has_prefix("vae."):
            read_vae(reads, m.vae)

    def read_diffusers(reads, m):
        p = "dit." if has("dit.transformer_blocks.0.attn.to_q.weight") else ""
        read_dit_diffusers(reads, m.dit, p)
        read_extras(reads, m)

    def read_bfl(reads, m):
        p = "dit." if has("dit.double_blocks.0.img_attn.qkv.weight") else ""
        read_dit_bfl(reads, m.dit, p)
        read_extras(reads, m)

    # Its single-stream blocks beside a linear context embedder: SD3.5 and
    # P-Image hold the same double-stream names, HunyuanVideo both streams'.
    diffusers = lambda p: has(p + "single_transformer_blocks.0.attn.to_q.weight") and has(p + "context_embedder.weight")
    return [
        checkpoint(
            "hf",
            recognizes = lambda chk: diffusers("dit.") or diffusers(""),
            extra = via(read_diffusers),
        ),
        checkpoint(
            "hf",
            recognizes = lambda chk: has("dit.double_blocks.0.img_attn.qkv.weight") or has("double_blocks.0.img_attn.qkv.weight"),
            extra = via(read_bfl),
        ),
    ]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    # CLIP's, the `clip` reading's, then T5's, the `text` reading's.
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer/vocab.json+tokenizer/merges.txt"])
    if s.tokenizer_2 != None:
        b.read_tokenizer(s.tokenizer_2, ["tokenizer_2/tokenizer.json"])
    return checkpoints_of(c)
