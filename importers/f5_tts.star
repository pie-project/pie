# How a release of F5-TTS is read onto the program `models/f5_tts.poem`
# makes: the release's EMA state_dict, all under `ema_model.transformer.`.
# Each weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/codec.star", "read_tensor")

PREFIX = "ema_model.transformer."

def read_b(b, proj, stem):
    b.read(proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_dit_b(b, proj, stem):
    """A DiT projection: its weight held at the deployment's precision."""
    read_tensor(b, proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_ln(b, ln, stem):
    b.read(ln.w, stem + ".weight")
    b.read(ln.bias, stem + ".bias")

def read_conv(b, cv, stem):
    name = stem + ".weight"
    b.read_expr(cv.w, src(name).transmute(cv.w.shape, stored(name)))
    b.read(cv.bias, stem + ".bias")

def read_grouped_conv(b, gc, stem, g_ch):
    w_name = stem + ".weight"
    b_name = stem + ".bias"
    for i, cv in enumerate(gc.convs):
        b.read_expr(cv.w, src(w_name).slice(0, i * g_ch, g_ch).transmute(cv.w.shape, stored(w_name)))
        b.read_expr(cv.bias, src(b_name).slice(0, i * g_ch, g_ch))

def read_release(b, s, c):
    pfx = PREFIX
    b.read(s.text.embed, pfx + "text_embed.text_embed.weight")
    for i, blk in enumerate(s.text.blocks):
        bp = "{}text_embed.text_blocks.{}.".format(pfx, i)
        read_conv(b, blk.dwconv, bp + "dwconv")
        read_ln(b, blk.norm, bp + "norm")
        read_b(b, blk.pwconv1, bp + "pwconv1")
        b.read_expr(blk.grn_gamma, src(bp + "grn.gamma").transmute([c.text_ffn], stored(bp + "grn.gamma")))
        b.read_expr(blk.grn_beta, src(bp + "grn.beta").transmute([c.text_ffn], stored(bp + "grn.beta")))
        read_b(b, blk.pwconv2, bp + "pwconv2")

    g_ch = c.dim // c.conv_pos_groups
    read_b(b, s.in_emb.proj, pfx + "input_embed.proj")
    read_grouped_conv(b, s.in_emb.pos_conv0, pfx + "input_embed.conv_pos_embed.conv1d.0", g_ch)
    read_grouped_conv(b, s.in_emb.pos_conv1, pfx + "input_embed.conv_pos_embed.conv1d.2", g_ch)

    read_b(b, s.dit.time_fc1, pfx + "time_embed.time_mlp.0")
    read_b(b, s.dit.time_fc2, pfx + "time_embed.time_mlp.2")
    for i, blk in enumerate(s.dit.blocks):
        bp = "{}transformer_blocks.{}.".format(pfx, i)
        read_b(b, blk.ada, bp + "attn_norm.linear")
        read_dit_b(b, blk.q, bp + "attn.to_q")
        read_dit_b(b, blk.k, bp + "attn.to_k")
        read_dit_b(b, blk.v, bp + "attn.to_v")
        read_dit_b(b, blk.out, bp + "attn.to_out.0")
        read_dit_b(b, blk.ff1, bp + "ff.ff.0.0")
        read_dit_b(b, blk.ff2, bp + "ff.ff.2")
    read_b(b, s.dit.norm_out, pfx + "norm_out.linear")
    read_b(b, s.dit.proj_out, pfx + "proj_out")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["vocab.txt"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has(PREFIX + "proj_out.weight") and has(PREFIX + "text_embed.text_embed.weight"),
            extra = lambda b, s: read_release(b, s, c),
        ),
    ]
