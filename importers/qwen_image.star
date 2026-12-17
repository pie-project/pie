# How a release is read onto the program `models/qwen_image.poem` makes. Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/staged.star", "via")

def checkpoints_of(c):
    def read_conv(reads, cv, stem):
        name = stem + ".weight"
        reads.read_expr(cv.w, src(name).transmute(cv.w.shape, stored(name)), names = name)
        reads.read(cv.bias, stem + ".bias")

    def read_gamma(reads, w, name):
        reads.read_expr(w, src(name).transmute(w.shape, stored(name)), names = name)

    def read_resnet(reads, r, stem):
        read_gamma(reads, r.norm1.w, stem + ".norm1.gamma")
        read_conv(reads, r.conv1, stem + ".conv1")
        read_gamma(reads, r.norm2.w, stem + ".norm2.gamma")
        read_conv(reads, r.conv2, stem + ".conv2")
        if r.shortcut != None:
            read_conv(reads, r.shortcut, stem + ".conv_shortcut")

    def read_mid(reads, mid, stem):
        read_resnet(reads, mid.res0, stem + ".resnets.0")
        n = lambda s: stem + ".attentions.0." + s
        read_gamma(reads, mid.norm.w, n("norm.gamma"))
        for leg, nm in [(mid.to_qkv, "to_qkv"), (mid.proj, "proj")]:
            wname = n(nm) + ".weight"
            reads.read_expr(leg.w, src(wname).transmute(leg.w.shape, stored(wname)), names = wname)
            reads.read(leg.bias, n(nm) + ".bias")
        read_resnet(reads, mid.res1, stem + ".resnets.1")

    def read_vae(reads, v):
        at = lambda tail: "vae." + tail
        read_conv(reads, v.dec_in, at("decoder.conv_in"))
        read_mid(reads, v.dec_mid, at("decoder.mid_block"))
        for i, (stage, upc) in enumerate(zip(v.dec_up_res, v.dec_up_conv)):
            for r, block in enumerate(stage):
                read_resnet(reads, block, at("decoder.up_blocks.{}.resnets.{}".format(i, r)))
            if upc != None:
                read_conv(reads, upc, at("decoder.up_blocks.{}.upsampler.resample.1".format(i)))
        read_gamma(reads, v.dec_norm.w, at("decoder.norm_out.gamma"))
        read_conv(reads, v.dec_out, at("decoder.conv_out"))

        read_conv(reads, v.enc_in, at("encoder.conv_in"))
        for i, (stage, dnc) in enumerate(zip(v.enc_dn_res, v.enc_dn_conv)):
            for r, block in enumerate(stage):
                read_resnet(reads, block, at("encoder.down_blocks.{}.resnets.{}".format(i, r)))
            if dnc != None:
                read_conv(reads, dnc, at("encoder.down_blocks.{}.downsampler.resample.1".format(i)))
        read_mid(reads, v.enc_mid, at("encoder.mid_block"))
        read_gamma(reads, v.enc_norm.w, at("encoder.norm_out.gamma"))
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

    def read_dit(reads, d, p):
        reads.read(d.img_in, p + "img_in.weight")
        reads.read(d.txt_norm.w, p + "txt_in.text_norm.weight")
        reads.read(d.txt_in_1, p + "txt_in.in_layer.weight")
        reads.read(d.txt_in_2, p + "txt_in.out_layer.weight")
        reads.read(d.t_embed.linear_1, p + "time_text_embed.timestep_embedder.linear_1.weight")
        reads.read(d.t_embed.linear_2, p + "time_text_embed.timestep_embedder.linear_2.weight")
        reads.read(d.modulation, p + "modulation.1.weight")
        for i, b in enumerate(d.blocks):
            bp = p + "transformer_blocks.{}.".format(i)
            reads.read(b.q, bp + "attn.to_q.weight")
            reads.read(b.k, bp + "attn.to_k.weight")
            reads.read(b.v, bp + "attn.to_v.weight")
            reads.read(b.q_norm.w, bp + "attn.norm_q.weight")
            reads.read(b.k_norm.w, bp + "attn.norm_k.weight")
            reads.read(b.out, bp + "attn.to_out.0.weight")
            reads.read(b.mlp_gate, bp + "img_mlp.gate_layer.weight")
            reads.read(b.mlp_up, bp + "img_mlp.proj.weight")
            reads.read(b.mlp_out, bp + "img_mlp.out.weight")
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
            recognizes = lambda chk: has("dit.txt_in.text_norm.weight") or has("txt_in.text_norm.weight"),
            extra = via(lambda reads, m: read(reads, m, "dit." if has("dit.txt_in.text_norm.weight") else "")),
        ),
    ]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["processor/tokenizer.json"])
    return checkpoints_of(c)
