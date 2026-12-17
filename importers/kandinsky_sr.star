# How a release is read onto the program `models/kandinsky_sr.poem` makes.
# Each weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/staged.star", "reads")

def read_b(r, proj, stem):
    r.read(proj.w, stem + ".weight")
    r.read(proj.bias, stem + ".bias")

def read_conv(r, cv, stem):
    name = stem + ".weight"
    r.read_expr(cv.w, src(name).transmute(cv.w.shape, stored(name)))
    r.read(cv.bias, stem + ".bias")

def read_gn(r, n, stem):
    r.read(n.w, stem + ".weight")
    r.read(n.bias, stem + ".bias")

def read_resnet(r, res, stem):
    read_gn(r, res.norm1, stem + ".norm1")
    read_conv(r, res.conv1, stem + ".conv1")
    read_gn(r, res.norm2, stem + ".norm2")
    read_conv(r, res.conv2, stem + ".conv2")
    if res.shortcut != None:
        read_conv(r, res.shortcut, stem + ".conv_shortcut")

def read_mid(r, mid, stem):
    read_resnet(r, mid.res0, stem + ".resnets.0")
    n = lambda s: stem + ".attentions.0." + s
    read_gn(r, mid.norm, n("group_norm"))
    read_b(r, mid.q, n("to_q"))
    read_b(r, mid.k, n("to_k"))
    read_b(r, mid.v, n("to_v"))
    read_b(r, mid.out, n("to_out.0"))
    read_resnet(r, mid.res1, stem + ".resnets.1")

def read_vae(r, v):
    at = lambda tail: "vae." + tail
    read_conv(r, v.dec_in, at("decoder.conv_in"))
    read_mid(r, v.dec_mid, at("decoder.mid_block"))
    for i, (stage, upc) in enumerate(zip(v.dec_up_res, v.dec_up_conv)):
        for j, block in enumerate(stage):
            read_resnet(r, block, at("decoder.up_blocks.{}.resnets.{}".format(i, j)))
        if upc != None:
            read_conv(r, upc, at("decoder.up_blocks.{}.upsamplers.0.conv".format(i)))
    read_gn(r, v.dec_norm, at("decoder.conv_norm_out"))
    read_conv(r, v.dec_out, at("decoder.conv_out"))

    read_conv(r, v.enc_in, at("encoder.conv_in"))
    for i, (stage, dnc) in enumerate(zip(v.enc_dn_res, v.enc_dn_conv)):
        for j, block in enumerate(stage):
            read_resnet(r, block, at("encoder.down_blocks.{}.resnets.{}".format(i, j)))
        if dnc != None:
            read_conv(r, dnc, at("encoder.down_blocks.{}.downsamplers.0.conv".format(i)))
    read_mid(r, v.enc_mid, at("encoder.mid_block"))
    read_gn(r, v.enc_norm, at("encoder.conv_norm_out"))
    read_conv(r, v.enc_out, at("encoder.conv_out"))

def read_dit(r, d, p):
    r.read(d.time_table, p + "time_embed_table")
    read_b(r, d.vis_in, p + "visual_embeddings.in_layer")
    for i, blk in enumerate(d.blocks):
        bp = p + "visual_transformer_blocks.{}.".format(i)
        r.read(blk.mod_table, bp + "visual_modulation_table")
        r.read(blk.xattn_bias, bp + "xattn_bias_table")
        read_b(r, blk.q, bp + "self_attention.to_query")
        read_b(r, blk.k, bp + "self_attention.to_key")
        read_b(r, blk.v, bp + "self_attention.to_value")
        r.read(blk.q_norm.w, bp + "self_attention.query_norm.weight")
        r.read(blk.k_norm.w, bp + "self_attention.key_norm.weight")
        read_b(r, blk.out, bp + "self_attention.out_layer")
        r.read(blk.ff_in, bp + "feed_forward.in_layer.weight")
        r.read(blk.ff_out, bp + "feed_forward.out_layer.weight")
    read_b(r, d.out_mod, p + "out_layer.modulation.out_layer")
    read_b(r, d.out_proj, p + "out_layer.out_layer")

def read_sr(b, s):
    r = reads(b)
    p = "dit." if has("dit.time_embed_table") else ""
    read_dit(r, s.dit, p)
    if has_prefix("vae."):
        read_vae(r, s.vae)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    return [
        checkpoint(
            "hf",
            recognizes = lambda chk: has("dit.time_embed_table") or has("time_embed_table"),
            extra = read_sr,
        ),
    ]
