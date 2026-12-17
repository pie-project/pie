# How a release of Haru is read onto the program `models/haru.poem`
# makes: each weight under its canonical name, the path of its field in
# the model's state.

load("./lib/codec.star", "read_expr", "read_tensor")

# How a Haru checkpoint is laid out (Hugging Face `lm.*`, `head.*`,
# `codec.*`): the audio part's weights, the projectors' included, read as
# the part `audio`.

def read_b(b, proj, stem, part):
    read_tensor(b, proj.w, stem + ".weight", part = part)
    read_tensor(b, proj.bias, stem + ".bias", part = part)

def read_conv(b, cv, stem, part):
    name = stem + ".weight"
    read_expr(b, cv.w, name, lambda: src(name).transmute(cv.w.shape, stored(name)), part = part)
    read_tensor(b, cv.bias, stem + ".bias", part = part)

def read_cn(b, blk, stem, part):
    read_conv(b, blk.conv, stem + ".conv", part)
    read_tensor(b, blk.norm.w, stem + ".norm.weight", part = part)
    read_tensor(b, blk.gamma, stem + ".gamma", part = part)
    read_tensor(b, blk.ffn_norm.w, stem + ".ffn_norm.weight", part = part)
    read_b(b, blk.fc1, stem + ".fc1", part)
    read_b(b, blk.fc2, stem + ".fc2", part)
    read_tensor(b, blk.ffn_gamma, stem + ".ffn_gamma", part = part)

def read_lm(b, s):
    read_tensor(b, s.embed, "lm.embed_tokens.weight")
    read_tensor(b, s.final_norm.w, "lm.norm.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "lm.layers.{}.{}".format(l, leaf)
        read_tensor(b, w.attn_norm.w, n("input_layernorm.weight"))
        read_tensor(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        mx = w.mixer
        if hasattr(mx, "qg_proj"):
            read_tensor(b, mx.qg_proj, n("self_attn.q_proj.weight"))
            read_tensor(b, mx.k_proj, n("self_attn.k_proj.weight"))
            read_tensor(b, mx.v_proj, n("self_attn.v_proj.weight"))
            read_tensor(b, mx.o_proj, n("self_attn.o_proj.weight"))
            read_tensor(b, mx.q_norm.w, n("self_attn.q_norm.weight"))
            read_tensor(b, mx.k_norm.w, n("self_attn.k_norm.weight"))
        else:
            read_tensor(b, mx.in_qkv, n("linear_attn.in_proj_qkv.weight"))
            read_tensor(b, mx.in_z, n("linear_attn.in_proj_z.weight"))
            read_tensor(b, mx.in_b, n("linear_attn.in_proj_b.weight"))
            read_tensor(b, mx.in_a, n("linear_attn.in_proj_a.weight"))
            conv = n("linear_attn.conv1d.weight")
            read_expr(b, mx.conv.w, conv, lambda: src(conv).transmute(mx.conv.w.shape, stored(conv)))
            read_tensor(b, mx.dt_bias, n("linear_attn.dt_bias"))
            read_tensor(b, mx.a_log, n("linear_attn.A_log"))
            read_tensor(b, mx.norm, n("linear_attn.norm.weight"))
            read_tensor(b, mx.out_proj, n("linear_attn.out_proj.weight"))
        read_tensor(b, w.mlp.gate, n("mlp.gate_proj.weight"))
        read_tensor(b, w.mlp.up, n("mlp.up_proj.weight"))
        read_tensor(b, w.mlp.down, n("mlp.down_proj.weight"))

def read_audio(b, s):
    part = "audio"
    h = getattr(s, "head", None)
    if h == None:
        return
    for ap, pfx in [(h.user_proj, "user_audio_proj"), (h.model_proj, "model_audio_proj")]:
        read_b(b, ap.fc1, pfx + ".fc1", part)
        read_b(b, ap.fc2, pfx + ".fc2", part)
        read_tensor(b, ap.norm.w, pfx + ".norm.weight", part = part)
    read_tensor(b, h.latent_proj, "head.latent_proj.weight", part = part)
    read_tensor(b, h.cond_proj, "head.cond_proj.weight", part = part)
    for te, nm in [(h.t_embed, "t_embed"), (h.dt_embed, "dt_embed"), (h.h_embed, "h_embed"), (h.omega_embed, "omega_embed")]:
        read_tensor(b, te.fc1, "head.{}.fc1.weight".format(nm), part = part)
        read_tensor(b, te.fc2, "head.{}.fc2.weight".format(nm), part = part)
    for i, fl in enumerate(h.layers):
        p = lambda leaf: "head.layers.{}.{}".format(i, leaf)
        read_tensor(b, fl.norm.w, p("norm.weight"), part = part)
        read_tensor(b, fl.ada, p("ada.weight"), part = part)
        for leg in ["gate", "up", "down"]:
            read_tensor(b, getattr(fl.ffn, leg), p("ffn.{}_proj.weight".format(leg)), part = part)
    read_tensor(b, h.final_ada, "head.final.ada.weight", part = part)
    read_tensor(b, h.final_proj, "head.final.proj.weight", part = part)
    cd = s.codec
    if cd == None:
        return
    read_conv(b, cd.dec_stem, "codec.decoder.stem", part)
    for si, st in enumerate(cd.dec_stages):
        for bi, blk in enumerate(st):
            read_cn(b, blk, "codec.decoder.stages.{}.{}".format(si, bi), part)
    for ui, up in enumerate(cd.dec_ups):
        read_conv(b, up, "codec.decoder.up.{}".format(ui), part)
    read_conv(b, cd.dec_head, "codec.decoder.head", part)
    read_conv(b, cd.enc_stem, "codec.encoder.stem", part)
    for si, st in enumerate(cd.enc_stages):
        for bi, blk in enumerate(st):
            read_cn(b, blk, "codec.encoder.stages.{}.{}".format(si, bi), part)
    for di, dn in enumerate(cd.enc_dns):
        read_conv(b, dn, "codec.encoder.down.{}".format(di), part)
    read_conv(b, cd.enc_head, "codec.encoder.head", part)

def checkpoints(b, s, m):
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("lm.embed_tokens.weight") and has("head.latent_proj.weight"),
            extra = lambda b, s: (read_lm(b, s), read_audio(b, s)),
        ),
    ]
