# How a release of Stable Audio Open is read onto the program
# `models/stable_audio.poem` makes: the release's DiT under `model.model.`
# and its Oobleck VAE under `pretransform.model.`, weight-normed or not. Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/codec.star", "read_expr", "read_tensor")

def held_of(names):
    """The first of `names` the checkpoint holds: a weight-normed release
    spells its weight otherwise."""
    for name in names:
        if has(name):
            return name
    return names[-1]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims

    def read_b(reads, proj, stem):
        read_tensor(reads, proj.w, stem + ".weight")
        read_tensor(reads, proj.bias, stem + ".bias")

    def read_gb(reads, ln, stem):
        read_tensor(reads, ln.w, stem + ".gamma")
        read_tensor(reads, ln.bias, stem + ".beta")

    def read_snake(reads, sn, stem):
        read_tensor(reads, sn.alpha, stem + ".alpha")
        read_tensor(reads, sn.beta, stem + ".beta")

    def read_wn_conv(reads, cv, stem, biased = True):
        names = [stem + ".weight", stem + ".weight_v", stem + ".parametrizations.weight.original1"]
        read_expr(reads, cv.w, names, lambda: (lambda name: src(name).transmute(cv.w.shape, stored(name)))(held_of(names)))
        if biased:
            read_tensor(reads, cv.bias, stem + ".bias")

    def read_res_unit(reads, u, stem):
        read_snake(reads, u.snake1, stem + ".layers.0")
        read_wn_conv(reads, u.conv1, stem + ".layers.1")
        read_snake(reads, u.snake2, stem + ".layers.2")
        read_wn_conv(reads, u.conv2, stem + ".layers.3")

    def read(reads, m):
        d = m.dit
        cp = "conditioner.conditioners."
        read_tensor(reads, d.sec_start.freqs, cp + "seconds_start.embedder.embedding.0.weights")
        read_b(reads, d.sec_start.proj, cp + "seconds_start.embedder.embedding.1")
        read_tensor(reads, d.sec_total.freqs, cp + "seconds_total.embedder.embedding.0.weights")
        read_b(reads, d.sec_total.proj, cp + "seconds_total.embedder.embedding.1")

        mp = "model.model."
        tf = mp + "timestep_features.weight"
        read_expr(reads, d.t_freqs, tf, lambda: src(tf).transmute([c.fourier_dim], stored(tf)))
        read_b(reads, d.t_fc1, mp + "to_timestep_embed.0")
        read_b(reads, d.t_fc2, mp + "to_timestep_embed.2")
        read_tensor(reads, d.cond_fc1, mp + "to_cond_embed.0.weight")
        read_tensor(reads, d.cond_fc2, mp + "to_cond_embed.2.weight")
        read_tensor(reads, d.global_fc1, mp + "to_global_embed.0.weight")
        read_tensor(reads, d.global_fc2, mp + "to_global_embed.2.weight")

        pre_w = mp + "preprocess_conv.weight"
        post_w = mp + "postprocess_conv.weight"
        read_expr(reads, d.pre_conv, pre_w, lambda: src(pre_w).transmute([c.latent_dim, c.latent_dim], stored(pre_w)))
        read_expr(reads, d.post_conv, post_w, lambda: src(post_w).transmute([c.latent_dim, c.latent_dim], stored(post_w)))
        read_tensor(reads, d.project_in, mp + "transformer.project_in.weight")
        read_tensor(reads, d.project_out, mp + "transformer.project_out.weight")

        for i, layer in enumerate(d.layers):
            lp = "{}transformer.layers.{}.".format(mp, i)
            read_gb(reads, layer.pre_norm, lp + "pre_norm")
            read_tensor(reads, layer.self_qkv, lp + "self_attn.to_qkv.weight")
            read_tensor(reads, layer.self_out, lp + "self_attn.to_out.weight")
            read_gb(reads, layer.cross_norm, lp + "cross_attend_norm")
            read_tensor(reads, layer.cross_q, lp + "cross_attn.to_q.weight")
            read_tensor(reads, layer.cross_kv, lp + "cross_attn.to_kv.weight")
            read_tensor(reads, layer.cross_out, lp + "cross_attn.to_out.weight")
            read_gb(reads, layer.ff_norm, lp + "ff_norm")
            read_b(reads, layer.ff1, lp + "ff.ff.0.proj")
            read_b(reads, layer.ff2, lp + "ff.ff.2")

        ep = "pretransform.model.encoder.layers."
        read_wn_conv(reads, m.vae_enc.first, ep + "0")
        for i, blk in enumerate(m.vae_enc.blocks):
            bp = "{}{}.".format(ep, i + 1)
            for j, u in enumerate(blk.units):
                read_res_unit(reads, u, bp + "layers.{}".format(j))
            read_snake(reads, blk.snake, bp + "layers.{}".format(len(blk.units)))
            read_wn_conv(reads, blk.down, bp + "layers.{}".format(len(blk.units) + 1))
        read_snake(reads, m.vae_enc.snake, ep + "{}".format(len(m.vae_enc.blocks) + 1))
        read_wn_conv(reads, m.vae_enc.last, ep + "{}".format(len(m.vae_enc.blocks) + 2))

        dp = "pretransform.model.decoder.layers."
        chs = list(reversed(c.vae_channels))
        strides = list(reversed(c.vae_strides))
        read_wn_conv(reads, m.vae_dec.first, dp + "0")
        for i, blk in enumerate(m.vae_dec.blocks):
            bp = "{}{}.".format(dp, i + 1)
            c_in, c_out, r = chs[i], chs[i + 1], strides[i]
            read_snake(reads, blk.snake, bp + "layers.0")
            up_stem = bp + "layers.1"
            up_ws = [up_stem + ".weight", up_stem + ".weight_v", up_stem + ".parametrizations.weight.original1"]
            read_expr(reads, blk.up.w, up_ws, lambda: (lambda up_w: src(up_w).permute([c_in, c_out, 2, r], [1, 3, 0, 2], stored(up_w), flip = [3]).transmute([c_out * r, 2 * c_in], stored(up_w)))(held_of(up_ws)))
            read_expr(reads, blk.up.bias, up_stem + ".bias", lambda: src(up_stem + ".bias").gather(0, [o // r for o in range(r * c_out)]))
            for j, u in enumerate(blk.units):
                read_res_unit(reads, u, bp + "layers.{}".format(j + 2))
        read_snake(reads, m.vae_dec.snake, dp + "{}".format(len(m.vae_dec.blocks) + 1))
        read_wn_conv(reads, m.vae_dec.last, dp + "{}".format(len(m.vae_dec.blocks) + 2), biased = False)

    return [
        checkpoint(
            "hf",
            recognizes = lambda chk: has("model.model.transformer.layers.0.self_attn.to_qkv.weight") and (
                has("pretransform.model.decoder.layers.0.weight_v") or has("pretransform.model.decoder.layers.0.weight")
            ),
            extra = lambda b, s: read(b, s),
        ),
    ]
