# How a release of FLUX.2 is read onto the program `models/flux2.poem` makes:
# a diffusers pipeline under `dit.`, `te.` and `vae.`, recognized by the
# modulation its double-stream blocks share. Each weight is read under its
# canonical name, the path of its field in the model's state.

load("./lib/staged.star", "via")

def checkpoints_of(c):
    def read_biased(reads, proj, stem):
        reads.read(proj.w, stem + ".weight")
        reads.read(proj.bias, stem + ".bias")

    def adaln_order(slices):
        return {
            3: [1, 0, 2],
            6: [1, 0, 2, 4, 3, 5],
        }[slices]

    def reordered(e, order, width, axis = 0):
        return concat(axis, [e.slice(axis, i * width, width) for i in order])

    def modulation(reads, w, name, slices, dim):
        reads.read_expr(w, reordered(src(name), adaln_order(slices), dim), names = name)

    def column_block(reads, w, name, start, length):
        reads.read_over(w, name, lambda e: e.slice(1, start, length))

    def read_attn(reads, a, stem, qkv, norms, out_name):
        n = lambda s: "{}.attn.{}.weight".format(stem, s)
        for leg, s in zip([a.q, a.k, a.v], qkv):
            reads.read(leg, n(s))
        reads.read(a.q_norm.w, n(norms[0]))
        reads.read(a.k_norm.w, n(norms[1]))
        reads.read(a.out, n(out_name))

    def read_swiglu(reads, ff, stem):
        reads.read(ff.linear_in, stem + ".linear_in.weight")
        reads.read(ff.linear_out, stem + ".linear_out.weight")

    def read_dit(reads, dit, prefix):
        dim = c.dim
        w = lambda tail: prefix + tail + ".weight"
        reads.read(dit.x_embed, w("x_embedder"))
        if dit.context_embed != None:
            reads.read(dit.context_embed, w("context_embedder"))
        reads.read(dit.t_embed.linear_1, w("time_guidance_embed.timestep_embedder.linear_1"))
        reads.read(dit.t_embed.linear_2, w("time_guidance_embed.timestep_embedder.linear_2"))
        if dit.g_embed != None:
            reads.read(dit.g_embed.linear_1, w("time_guidance_embed.guidance_embedder.linear_1"))
            reads.read(dit.g_embed.linear_2, w("time_guidance_embed.guidance_embedder.linear_2"))

        modulation(reads, dit.mod_img, w("double_stream_modulation_img.linear"), 6, dim)
        modulation(reads, dit.mod_txt, w("double_stream_modulation_txt.linear"), 6, dim)
        modulation(reads, dit.mod_single, w("single_stream_modulation.linear"), 3, dim)

        for i, block in enumerate(dit.double):
            stem = prefix + "transformer_blocks.{}".format(i)
            read_attn(reads, block.img.attn, stem, ["to_q", "to_k", "to_v"], ["norm_q", "norm_k"], "to_out.0")
            read_swiglu(reads, block.img.ff, stem + ".ff")
            read_attn(
                reads,
                block.txt.attn,
                stem,
                ["add_q_proj", "add_k_proj", "add_v_proj"],
                ["norm_added_q", "norm_added_k"],
                "to_add_out",
            )
            read_swiglu(reads, block.txt.ff, stem + ".ff_context")

        for i, block in enumerate(dit.single):
            stem = prefix + "single_transformer_blocks.{}.attn".format(i)
            reads.read(block.in_proj, stem + ".to_qkv_mlp_proj.weight")
            reads.read(block.q_norm.w, stem + ".norm_q.weight")
            reads.read(block.k_norm.w, stem + ".norm_k.weight")
            out_w = stem + ".to_out.weight"
            column_block(reads, block.out_attn, out_w, 0, dim)
            column_block(reads, block.out_mlp, out_w, dim, c.inter)

        reads.read(dit.norm_out, w("norm_out.linear"))
        reads.read(dit.proj_out, w("proj_out"))

    def read_te(reads, te):
        prefix = "te.language_model.model." if has("te.language_model.model.embed_tokens.weight") else "te.model."
        reads.read(te.embed, prefix + "embed_tokens.weight")
        for l, w in enumerate(te.layers):
            n = lambda s: "{}layers.{}.{}".format(prefix, l, s)
            reads.read(w.attn_norm.w, n("input_layernorm.weight"))
            reads.read(w.q, n("self_attn.q_proj.weight"))
            reads.read(w.k, n("self_attn.k_proj.weight"))
            reads.read(w.v, n("self_attn.v_proj.weight"))
            reads.read(w.o, n("self_attn.o_proj.weight"))
            if w.q_norm != None:
                reads.read(w.q_norm.w, n("self_attn.q_norm.weight"))
                reads.read(w.k_norm.w, n("self_attn.k_norm.weight"))
            reads.read(w.mlp_norm.w, n("post_attention_layernorm.weight"))
            reads.read(w.mlp.gate, n("mlp.gate_proj.weight"))
            reads.read(w.mlp.up, n("mlp.up_proj.weight"))
            reads.read(w.mlp.down, n("mlp.down_proj.weight"))
        for i, w in enumerate(te.proj or []):
            column_block(reads, w, "dit.context_embedder.weight", c.te_hidden * i, c.te_hidden)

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
        batch_norm(reads, v, "vae.bn.running_mean", "vae.bn.running_var")
        read_conv(reads, v.post_quant_conv, "vae.post_quant_conv")
        conv_head(reads, v.quant_conv, "vae.quant_conv", 64)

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
        read_conv(reads, e.conv_out, at("encoder.conv_out"))

    def read(reads, m):
        read_dit(reads, m.dit, "dit.")
        read_te(reads, m.te)
        read_vae(reads, m.vae)

    return [
        checkpoint(
            "hf",
            # The modulation its double-stream blocks share: any pipeline
            # holds tensors under `dit.`.
            recognizes = lambda checkpoint: has("dit.double_stream_modulation_img.linear.weight"),
            extra = via(read),
        ),
    ]

def checkpoints(b, s, m):
    """The formats a release is read in, onto the model `m` (`m.dims` its
    dimensions)."""
    b.read_tokenizer(s.tokenizer, ["tokenizer/tokenizer.json"])
    return checkpoints_of(m.dims)
