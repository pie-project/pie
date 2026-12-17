# How a release is read onto the program `models/wan2.poem` makes. Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/staged.star", "via")

def checkpoints_of(c):

    def read_biased(reads, proj, stem):
        reads.read(proj.w, stem + ".weight")
        reads.read(proj.bias, stem + ".bias")

    def adaln_order(slices):
        return {
            2: [1, 0],
            6: [1, 0, 2, 4, 3, 5],
        }[slices]

    def reordered(e, order, width, axis = 0):
        return concat(axis, [e.slice(axis, i * width, width) for i in order])

    def transmuted(reads, w, name):
        held = stored(name)
        reads.read_over(w, name, lambda e: e.transmute(w.shape, held))

    def table(reads, w, name, slices):
        held = stored(name)
        reads.read_over(w, name, lambda e: reordered(e, adaln_order(slices), 1, 1).transmute(w.shape, held))

    def head_rows(c_out):
        rows = []
        for ch in range(c_out):
            for ph in range(2):
                for pw in range(2):
                    rows.append((ph * 2 + pw) * c_out + ch)
        return rows

    def time_conv_rows(ch):
        rows = []
        for i in range(ch):
            rows += [i, ch + i]
        return rows

    def conv_out_rows():
        p = 2
        rows = []
        for ch in range(3):
            for ph in range(p):
                for pw in range(p):
                    rows.append(ch * p * p + pw * p + ph)
        return rows

    def transformer_block(reads, b, stem):
        n = lambda s: stem + "." + s
        table(reads, b.table, n("scale_shift_table"), 6)

        a = b.self_attn
        read_biased(reads, a.q, n("attn1.to_q"))
        read_biased(reads, a.k, n("attn1.to_k"))
        read_biased(reads, a.v, n("attn1.to_v"))
        reads.read(a.norm_q.w, n("attn1.norm_q.weight"))
        reads.read(a.norm_k.w, n("attn1.norm_k.weight"))
        read_biased(reads, a.out, n("attn1.to_out.0"))

        reads.read(b.norm2.w, n("norm2.weight"))
        reads.read(b.norm2.bias, n("norm2.bias"))

        cr = b.cross
        read_biased(reads, cr.q, n("attn2.to_q"))
        read_biased(reads, cr.k, n("attn2.to_k"))
        read_biased(reads, cr.v, n("attn2.to_v"))
        reads.read(cr.norm_q.w, n("attn2.norm_q.weight"))
        reads.read(cr.norm_k.w, n("attn2.norm_k.weight"))
        read_biased(reads, cr.out, n("attn2.to_out.0"))

        read_biased(reads, b.ffn.up, n("ffn.net.0.proj"))
        read_biased(reads, b.ffn.down, n("ffn.net.2"))

    def read_dit(reads, dit, prefix):
        at = lambda tail: prefix + tail
        dim = c.dim

        transmuted(reads, dit.patch_embed.w, at("patch_embedding.weight"))
        reads.read(dit.patch_embed.bias, at("patch_embedding.bias"))

        cond = lambda s: at("condition_embedder." + s)
        read_biased(reads, dit.text_embed.linear_1, cond("text_embedder.linear_1"))
        read_biased(reads, dit.text_embed.linear_2, cond("text_embedder.linear_2"))
        read_biased(reads, dit.time_embed.linear_1, cond("time_embedder.linear_1"))
        read_biased(reads, dit.time_embed.linear_2, cond("time_embedder.linear_2"))
        l2 = cond("time_embedder.linear_2")
        doubled = lambda e: concat(0, [e, e])
        reads.read_over(dit.head_proj.w, l2 + ".weight", doubled)
        reads.read_over(dit.head_proj.bias, l2 + ".bias", doubled)
        proj = cond("time_proj")
        swap = lambda e: reordered(e, adaln_order(6), dim)
        reads.read_over(dit.time_proj.w, proj + ".weight", swap)
        reads.read_over(dit.time_proj.bias, proj + ".bias", swap)

        for i, b in enumerate(dit.blocks):
            transformer_block(reads, b, at("blocks.{}".format(i)))

        table(reads, dit.head_table, at("scale_shift_table"), 2)
        rows = head_rows(c.channels)
        reads.read_over(dit.proj_out.w, at("proj_out.weight"), lambda e: e.gather(0, rows))
        reads.read_over(dit.proj_out.bias, at("proj_out.bias"), lambda e: e.gather(0, rows))

    def read_text_encoder(reads, te):
        at = lambda tail: "te." + tail
        reads.read(te.embed, at("shared.weight"))
        for l, w in enumerate(te.layers):
            attn = lambda s: at("encoder.block.{}.layer.0.{}".format(l, s))
            ffn_k = lambda s: at("encoder.block.{}.layer.1.{}".format(l, s))
            reads.read(w.attn_norm.w, attn("layer_norm.weight"))
            reads.read(w.q, attn("SelfAttention.q.weight"))
            reads.read(w.k, attn("SelfAttention.k.weight"))
            reads.read(w.v, attn("SelfAttention.v.weight"))
            reads.read(w.o, attn("SelfAttention.o.weight"))
            reads.read(w.rel_bias, attn("SelfAttention.relative_attention_bias.weight"))
            reads.read(w.ffn_norm.w, ffn_k("layer_norm.weight"))
            reads.read(w.wi_0, ffn_k("DenseReluDense.wi_0.weight"))
            reads.read(w.wi_1, ffn_k("DenseReluDense.wi_1.weight"))
            reads.read(w.wo, ffn_k("DenseReluDense.wo.weight"))
        reads.read(te.final_norm.w, at("encoder.final_layer_norm.weight"))

    def read_conv(reads, cv, stem, rows = None):
        name = stem + ".weight"
        held = stored(name)
        if rows != None:
            reads.read_over(cv.w, name, lambda e: e.gather(0, rows).transmute(cv.w.shape, held))
            reads.read_over(cv.bias, stem + ".bias", lambda e: e.gather(0, rows))
        else:
            reads.read_over(cv.w, name, lambda e: e.transmute(cv.w.shape, held))
            reads.read(cv.bias, stem + ".bias")

    def read_resnet(reads, r, stem):
        transmuted(reads, r.norm1.w, stem + ".norm1.gamma")
        read_conv(reads, r.conv1, stem + ".conv1")
        transmuted(reads, r.norm2.w, stem + ".norm2.gamma")
        read_conv(reads, r.conv2, stem + ".conv2")
        if r.shortcut != None:
            read_conv(reads, r.shortcut, stem + ".conv_shortcut")

    def read_mid_attention(reads, a, attn):
        transmuted(reads, a.norm.w, attn + ".norm.gamma")
        transmuted(reads, a.qkv.w, attn + ".to_qkv.weight")
        reads.read(a.qkv.bias, attn + ".to_qkv.bias")
        transmuted(reads, a.proj.w, attn + ".proj.weight")
        reads.read(a.proj.bias, attn + ".proj.bias")

    def read_vae(reads, v):
        at = lambda tail: "vae." + tail
        dec = v.dec
        enc = v.enc
        residual = c.spatial_compression == 16
        up_time_ch = [1024, 1024, 512, 256] if residual else [384, 384, 192, 96]
        z_ch = c.channels

        read_conv(reads, dec.post_quant, at("post_quant_conv"))
        read_conv(reads, dec.conv_in, at("decoder.conv_in"))

        read_resnet(reads, dec.mid_res0, at("decoder.mid_block.resnets.0"))
        read_mid_attention(reads, dec.mid_attn, at("decoder.mid_block.attentions.0"))
        read_resnet(reads, dec.mid_res1, at("decoder.mid_block.resnets.1"))

        for i, up in enumerate(dec.up):
            for r, b in enumerate(up.resnets):
                read_resnet(reads, b, at("decoder.up_blocks.{}.resnets.{}".format(i, r)))
            if up.resample != None:
                stem = at("decoder.up_blocks.{}.{}".format(i, "upsampler" if residual else "upsamplers.0"))
                if up.time_conv != None:
                    read_conv(reads, up.time_conv, stem + ".time_conv", time_conv_rows(up_time_ch[i]))
                read_conv(reads, up.resample, stem + ".resample.1")

        transmuted(reads, dec.norm_out.w, at("decoder.norm_out.gamma"))
        if residual:
            read_conv(reads, dec.conv_out, at("decoder.conv_out"), conv_out_rows())
            name = at("encoder.conv_in.weight")
            held = stored(name)
            cols = conv_out_rows()
            reads.read_over(enc.conv_in.w, name, lambda x: x.gather(1, cols).transmute(enc.conv_in.w.shape, held))
            reads.read(enc.conv_in.bias, at("encoder.conv_in.bias"))
            for i, b in enumerate(enc.down):
                for r, res in enumerate(b.resnets):
                    read_resnet(reads, res, at("encoder.down_blocks.{}.resnets.{}".format(i, r)))
                if b.resample != None:
                    stem = at("encoder.down_blocks.{}.downsampler".format(i))
                    read_conv(reads, b.resample, stem + ".resample.1")
                    if b.time_conv != None:
                        read_conv(reads, b.time_conv, stem + ".time_conv")
        else:
            read_conv(reads, dec.conv_out, at("decoder.conv_out"))
            read_conv(reads, enc.conv_in, at("encoder.conv_in"))
            idx = 0
            for b in enc.down:
                for res in b.resnets:
                    read_resnet(reads, res, at("encoder.down_blocks.{}".format(idx)))
                    idx += 1
                if b.resample != None:
                    stem = at("encoder.down_blocks.{}".format(idx))
                    read_conv(reads, b.resample, stem + ".resample.1")
                    if b.time_conv != None:
                        read_conv(reads, b.time_conv, stem + ".time_conv")
                    idx += 1

        read_resnet(reads, enc.mid_res0, at("encoder.mid_block.resnets.0"))
        read_mid_attention(reads, enc.mid_attn, at("encoder.mid_block.attentions.0"))
        read_resnet(reads, enc.mid_res1, at("encoder.mid_block.resnets.1"))

        transmuted(reads, enc.norm_out.w, at("encoder.norm_out.gamma"))
        read_conv(reads, enc.conv_out, at("encoder.conv_out"))
        name = at("quant_conv.weight")
        held = stored(name)
        reads.read_over(enc.quant.w, name, lambda x: x.slice(0, 0, z_ch).transmute(enc.quant.w.shape, held))
        reads.read_over(enc.quant.bias, at("quant_conv.bias"), lambda x: x.slice(0, 0, z_ch))

    def read(reads, m, prefix):
        read_dit(reads, m.dit, prefix)
        if m.dit2 != None:
            read_dit(reads, m.dit2, "dit2.")
        if m.te != None:
            read_text_encoder(reads, m.te)
        if m.vae != None:
            read_vae(reads, m.vae)

    # Its condition embedder: any pipeline holds tensors under `dit.`.
    video = lambda prefix: has(prefix + "condition_embedder.text_embedder.linear_1.weight")
    out = [
        checkpoint(
            "hf",
            recognizes = lambda checkpoint: video("dit."),
            extra = via(lambda reads, m: read(reads, m, "dit.")),
        ),
    ]
    if not c.whole:
        out.append(
            checkpoint(
                "hf",
                recognizes = lambda checkpoint: video(""),
                extra = via(lambda reads, m: read(reads, m, "")),
            ),
        )
    return out

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer/tokenizer.json"])
    return checkpoints_of(c)
