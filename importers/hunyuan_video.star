# How a release is read onto the program `models/hunyuan_video.poem` makes. Each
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

    def slice_col(reads, w, name, start, length):
        reads.read_over(w, name, lambda e: e.slice(1, start, length))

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

    def read_gn(reads, n, stem):
        reads.read(n.w, stem + ".weight")
        reads.read(n.bias, stem + ".bias")

    def read_vae_resnet(reads, r, stem):
        read_gn(reads, r.norm1, stem + ".norm1")
        read_conv(reads, r.conv1, stem + ".conv1.conv")
        read_gn(reads, r.norm2, stem + ".norm2")
        read_conv(reads, r.conv2, stem + ".conv2.conv")
        if r.shortcut != None:
            read_conv(reads, r.shortcut, stem + ".conv_shortcut.conv")

    def read_vae_mid(reads, mid, stem):
        read_vae_resnet(reads, mid.res0, stem + ".resnets.0")
        n = lambda s: stem + ".attentions.0." + s
        read_gn(reads, mid.norm, n("group_norm"))
        read_b(reads, mid.q, n("to_q"))
        read_b(reads, mid.k, n("to_k"))
        read_b(reads, mid.v, n("to_v"))
        read_b(reads, mid.out, n("to_out.0"))
        read_vae_resnet(reads, mid.res1, stem + ".resnets.1")

    def read_vae(reads, v):
        at = lambda tail: "vae." + tail
        read_conv(reads, v.post_quant_conv, at("post_quant_conv"))
        conv_head(reads, v.quant_conv, at("quant_conv"), 2 * c.latent_ch)

        read_conv(reads, v.dec_in, at("decoder.conv_in.conv"))
        read_vae_mid(reads, v.dec_mid, at("decoder.mid_block"))
        for i, (stage, upc) in enumerate(zip(v.dec_up_res, v.dec_up_conv)):
            for r, block in enumerate(stage):
                read_vae_resnet(reads, block, at("decoder.up_blocks.{}.resnets.{}".format(i, r)))
            if upc != None:
                read_conv(reads, upc, at("decoder.up_blocks.{}.upsamplers.0.conv.conv".format(i)))
        read_gn(reads, v.dec_norm, at("decoder.conv_norm_out"))
        read_conv(reads, v.dec_out, at("decoder.conv_out.conv"))

        read_conv(reads, v.enc_in, at("encoder.conv_in.conv"))
        for i, (stage, dnc) in enumerate(zip(v.enc_dn_res, v.enc_dn_conv)):
            for r, block in enumerate(stage):
                read_vae_resnet(reads, block, at("encoder.down_blocks.{}.resnets.{}".format(i, r)))
            if dnc != None:
                read_conv(reads, dnc, at("encoder.down_blocks.{}.downsamplers.0.conv.conv".format(i)))
        read_vae_mid(reads, v.enc_mid, at("encoder.mid_block"))
        read_gn(reads, v.enc_norm, at("encoder.conv_norm_out"))
        read_conv(reads, v.enc_out, at("encoder.conv_out.conv"))

    def read_llama(reads, te, p):
        mp = p + ("model." if has(p + "model.embed_tokens.weight") else "")
        reads.read(te.embed, mp + "embed_tokens.weight")
        for l, w in enumerate(te.layers):
            lp = "{}layers.{}.".format(mp, l)
            reads.read(w.attn_norm.w, lp + "input_layernorm.weight")
            reads.read(w.attn.q, lp + "self_attn.q_proj.weight")
            reads.read(w.attn.k, lp + "self_attn.k_proj.weight")
            reads.read(w.attn.v, lp + "self_attn.v_proj.weight")
            reads.read(w.attn.o, lp + "self_attn.o_proj.weight")
            reads.read(w.mlp_norm.w, lp + "post_attention_layernorm.weight")
            reads.read(w.mlp.gate, lp + "mlp.gate_proj.weight")
            reads.read(w.mlp.up, lp + "mlp.up_proj.weight")
            reads.read(w.mlp.down, lp + "mlp.down_proj.weight")
        reads.read(te.final_norm.w, mp + "norm.weight")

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

    def read_dit(reads, d, p):
        dim = c.dim
        x_w = p + "x_embedder.proj.weight"
        reads.read_expr(d.x_embed.w, src(x_w).transmute(d.x_embed.w.shape, stored(x_w)), names = x_w)
        reads.read(d.x_embed.bias, p + "x_embedder.proj.bias")

        ce = p + "context_embedder."
        read_b(reads, d.context_proj, ce + "proj_in")
        read_b(reads, d.ref_t_embed.linear_1, ce + "time_text_embed.timestep_embedder.linear_1")
        read_b(reads, d.ref_t_embed.linear_2, ce + "time_text_embed.timestep_embedder.linear_2")
        read_b(reads, d.ref_vec_embed.linear_1, ce + "time_text_embed.text_embedder.linear_1")
        read_b(reads, d.ref_vec_embed.linear_2, ce + "time_text_embed.text_embedder.linear_2")
        for i, rb in enumerate(d.refiner):
            rp = "{}token_refiner.refiner_blocks.{}.".format(ce, i)
            read_gn(reads, rb.norm1, rp + "norm1")
            read_b(reads, rb.q, rp + "attn.to_q")
            read_b(reads, rb.k, rp + "attn.to_k")
            read_b(reads, rb.v, rp + "attn.to_v")
            read_b(reads, rb.out, rp + "attn.to_out.0")
            read_gn(reads, rb.norm2, rp + "norm2")
            read_b(reads, rb.ff_in, rp + "ff.net.0.proj")
            read_b(reads, rb.ff_out, rp + "ff.net.2")
            read_b(reads, rb.norm_out, rp + "norm_out.linear")

        read_b(reads, d.t_embed.linear_1, p + "time_text_embed.timestep_embedder.linear_1")
        read_b(reads, d.t_embed.linear_2, p + "time_text_embed.timestep_embedder.linear_2")
        read_b(reads, d.vec_embed.linear_1, p + "time_text_embed.text_embedder.linear_1")
        read_b(reads, d.vec_embed.linear_2, p + "time_text_embed.text_embedder.linear_2")
        if d.g_embed != None:
            read_b(reads, d.g_embed.linear_1, p + "time_text_embed.guidance_embedder.linear_1")
            read_b(reads, d.g_embed.linear_2, p + "time_text_embed.guidance_embedder.linear_2")

        for i, b in enumerate(d.double):
            bp = "{}transformer_blocks.{}.".format(p, i)
            read_mod(reads, b.vid.mod, bp + "norm1.linear", [1, 0, 2, 4, 3, 5], dim)
            read_b(reads, b.vid.q, bp + "attn.to_q")
            read_b(reads, b.vid.k, bp + "attn.to_k")
            read_b(reads, b.vid.v, bp + "attn.to_v")
            reads.read(b.vid.q_norm.w, bp + "attn.norm_q.weight")
            reads.read(b.vid.k_norm.w, bp + "attn.norm_k.weight")
            read_b(reads, b.vid.out, bp + "attn.to_out.0")
            read_b(reads, b.vid.ff_in, bp + "ff.net.0.proj")
            read_b(reads, b.vid.ff_out, bp + "ff.net.2")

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
            bp = "{}single_transformer_blocks.{}.".format(p, i)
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

    def read(reads, m):
        if has("dit.context_embedder.proj_in.weight"):
            p = "dit."
        elif has("transformer.context_embedder.proj_in.weight"):
            p = "transformer."
        else:
            p = ""
        read_dit(reads, m.dit, p)
        for tp in ["te.", "text_encoder."]:
            if has(tp + "embed_tokens.weight") or has(tp + "model.embed_tokens.weight"):
                read_llama(reads, m.te, tp)
                break
        for cp in ["te2.", "text_encoder_2.", "clip."]:
            if has(cp + "text_model.embeddings.token_embedding.weight"):
                read_clip(reads, m.clip, cp)
                break
        if has_prefix("vae."):
            read_vae(reads, m.vae)

    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("dit.context_embedder.proj_in.weight")
                or has("transformer.context_embedder.proj_in.weight")
                or has("context_embedder.proj_in.weight")
            ),
            extra = via(read),
        ),
    ]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer/tokenizer.json"])
    if s.tokenizer_2 != None:
        b.read_tokenizer(s.tokenizer_2, ["tokenizer_2/vocab.json+tokenizer_2/merges.txt"])
    return checkpoints_of(c)
