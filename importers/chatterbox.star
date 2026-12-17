# How a release of Chatterbox is read onto the program
# `models/chatterbox.poem` makes: the release's T3 and S3Gen weights, the
# vocoder's weight-normed or not. Each weight is read under its canonical
# name, the path of its field in the model's state.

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
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])

    def read_b(reads, proj, stem):
        read_tensor(reads, proj.w, stem + ".weight")
        read_tensor(reads, proj.bias, stem + ".bias")

    def read_ln(reads, ln, stem):
        read_tensor(reads, ln.w, stem + ".weight")
        read_tensor(reads, ln.bias, stem + ".bias")

    def read_conv(reads, cv, stem):
        name = stem + ".weight"
        read_expr(reads, cv.w, name, lambda: src(name).transmute(cv.w.shape, stored(name)))
        read_tensor(reads, cv.bias, stem + ".bias")

    def read_wn_conv(reads, cv, stem):
        names = [stem + ".weight", stem + ".parametrizations.weight.original1"]
        read_expr(reads, cv.w, names, lambda: (lambda name: src(name).transmute(cv.w.shape, stored(name)))(held_of(names)))
        read_tensor(reads, cv.bias, stem + ".bias")

    def read_flow_enc_layer(reads, layer, pfx):
        read_ln(reads, layer.norm_mha, pfx + ".norm_mha")
        read_b(reads, layer.q, pfx + ".self_attn.linear_q")
        read_b(reads, layer.k, pfx + ".self_attn.linear_k")
        read_b(reads, layer.v, pfx + ".self_attn.linear_v")
        read_b(reads, layer.out, pfx + ".self_attn.linear_out")
        read_ln(reads, layer.norm_ff, pfx + ".norm_ff")
        read_b(reads, layer.w1, pfx + ".feed_forward.w_1")
        read_b(reads, layer.w2, pfx + ".feed_forward.w_2")

    def read_cfm_stage(reads, st, pfx):
        read_conv(reads, st.res.conv1, pfx + ".0.block1.block.0")
        read_tensor(reads, st.res.gn1_w, pfx + ".0.block1.block.2.weight")
        read_tensor(reads, st.res.gn1_b, pfx + ".0.block1.block.2.bias")
        read_b(reads, st.res.time_mlp, pfx + ".0.mlp.1")
        read_conv(reads, st.res.conv2, pfx + ".0.block2.block.0")
        read_tensor(reads, st.res.gn2_w, pfx + ".0.block2.block.2.weight")
        read_tensor(reads, st.res.gn2_b, pfx + ".0.block2.block.2.bias")
        read_conv(reads, st.res.res_conv, pfx + ".0.res_conv")
        for j, tf in enumerate(st.tfs):
            tp = "{}.1.{}.".format(pfx, j)
            read_ln(reads, tf.norm1, tp + "norm1")
            read_tensor(reads, tf.q, tp + "attn1.to_q.weight")
            read_tensor(reads, tf.k, tp + "attn1.to_k.weight")
            read_tensor(reads, tf.v, tp + "attn1.to_v.weight")
            read_b(reads, tf.out, tp + "attn1.to_out.0")
            read_ln(reads, tf.norm3, tp + "norm3")
            read_b(reads, tf.ff1, tp + "ff.net.0.proj")
            read_b(reads, tf.ff2, tp + "ff.net.2")

    def read(reads, m):
        ce = m.cond_enc
        read_b(reads, ce.spkr_enc, "cond_enc.spkr_enc")
        read_tensor(reads, ce.emotion_adv, "cond_enc.emotion_adv_fc.weight")
        pq = "cond_enc.perceiver.pre_attention_query"
        read_expr(reads, ce.pre_query, pq, lambda: src(pq).transmute([c.perceiver_queries, c.hidden], stored(pq)))
        read_ln(reads, ce.norm, "cond_enc.perceiver.attn.norm")
        read_b(reads, ce.to_q, "cond_enc.perceiver.attn.to_q")
        read_b(reads, ce.to_k, "cond_enc.perceiver.attn.to_k")
        read_b(reads, ce.to_v, "cond_enc.perceiver.attn.to_v")
        read_b(reads, ce.proj_out, "cond_enc.perceiver.attn.proj_out")

        t3 = m.t3
        read_tensor(reads, t3.text_emb, "text_emb.weight")
        read_tensor(reads, t3.text_pos, "text_pos_emb.emb.weight")
        read_tensor(reads, t3.speech_emb, "speech_emb.weight")
        read_tensor(reads, t3.speech_pos, "speech_pos_emb.emb.weight")
        for l, layer in enumerate(t3.layers):
            p = lambda leaf: "tfmr.layers.{}.{}".format(l, leaf)
            read_tensor(reads, layer.attn_norm.w, p("input_layernorm.weight"))
            read_tensor(reads, layer.q, p("self_attn.q_proj.weight"))
            read_tensor(reads, layer.k, p("self_attn.k_proj.weight"))
            read_tensor(reads, layer.v, p("self_attn.v_proj.weight"))
            read_tensor(reads, layer.o, p("self_attn.o_proj.weight"))
            read_tensor(reads, layer.mlp_norm.w, p("post_attention_layernorm.weight"))
            read_tensor(reads, layer.mlp.gate, p("mlp.gate_proj.weight"))
            read_tensor(reads, layer.mlp.up, p("mlp.up_proj.weight"))
            read_tensor(reads, layer.mlp.down, p("mlp.down_proj.weight"))
        read_tensor(reads, t3.norm.w, "tfmr.norm.weight")
        read_tensor(reads, t3.speech_head, "speech_head.weight")
        read_tensor(reads, t3.text_head, "text_head.weight")

        se = m.s3_enc
        read_tensor(reads, se.input_embed, "flow.input_embedding.weight")
        read_b(reads, se.embed_lin, "flow.encoder.embed.out.0")
        read_ln(reads, se.embed_norm, "flow.encoder.embed.out.1")
        read_conv(reads, se.pre_conv1, "flow.encoder.pre_lookahead_layer.conv1")
        read_conv(reads, se.pre_conv2, "flow.encoder.pre_lookahead_layer.conv2")
        for i, layer in enumerate(se.encoders):
            read_flow_enc_layer(reads, layer, "flow.encoder.encoders.{}".format(i))
        read_conv(reads, se.up_conv, "flow.encoder.up_layer.conv")
        read_b(reads, se.up_lin, "flow.encoder.up_embed.out.0")
        read_ln(reads, se.up_norm, "flow.encoder.up_embed.out.1")
        for i, layer in enumerate(se.up_encoders):
            read_flow_enc_layer(reads, layer, "flow.encoder.up_encoders.{}".format(i))
        read_ln(reads, se.after_norm, "flow.encoder.after_norm")
        read_b(reads, se.encoder_proj, "flow.encoder_proj")

        cf = m.s3_cfm
        read_b(reads, cf.spk_affine, "flow.spk_embed_affine_layer")
        read_b(reads, cf.time_fc1, "flow.decoder.estimator.time_mlp.linear_1")
        read_b(reads, cf.time_fc2, "flow.decoder.estimator.time_mlp.linear_2")
        read_cfm_stage(reads, cf.down, "flow.decoder.estimator.down_blocks.0")
        read_conv(reads, cf.down_conv, "flow.decoder.estimator.down_blocks.0.2")
        for i, mid in enumerate(cf.mids):
            read_cfm_stage(reads, mid, "flow.decoder.estimator.mid_blocks.{}".format(i))
        read_cfm_stage(reads, cf.up, "flow.decoder.estimator.up_blocks.0")
        read_conv(reads, cf.up_conv, "flow.decoder.estimator.up_blocks.0.2")
        read_conv(reads, cf.final_conv, "flow.decoder.estimator.final_block.block.0")
        read_conv(reads, cf.final_proj, "flow.decoder.estimator.final_proj")

        vc = m.vocoder
        read_wn_conv(reads, vc.conv_pre, "mel2wav.conv_pre")
        ch = c.hifi_ch
        rb_idx = 0
        for i, k in enumerate(c.hifi_kernels):
            c_out = ch // 2
            up_stem = "mel2wav.ups.{}".format(i)
            up_ws = [up_stem + ".weight", up_stem + ".parametrizations.weight.original1"]
            read_expr(reads, vc.ups[i].w, up_ws, lambda: (lambda up_w: src(up_w).permute([ch, c_out, k], [1, 0, 2], stored(up_w)).transmute([c_out, ch * k], stored(up_w)))(held_of(up_ws)))
            read_tensor(reads, vc.ups[i].bias, up_stem + ".bias")
            for rb in vc.resblocks[i]:
                rp = "mel2wav.resblocks.{}.".format(rb_idx)
                for j in range(len(c.hifi_res_dilations)):
                    read_tensor(reads, rb.act1[j].alpha, rp + "activations1.{}.alpha".format(j))
                    read_wn_conv(reads, rb.convs1[j], rp + "convs1.{}".format(j))
                    read_tensor(reads, rb.act2[j].alpha, rp + "activations2.{}.alpha".format(j))
                    read_wn_conv(reads, rb.convs2[j], rp + "convs2.{}".format(j))
                rb_idx += 1
            ch = c_out
        read_wn_conv(reads, vc.conv_post, "mel2wav.conv_post")

    return [
        checkpoint(
            "hf",
            recognizes = lambda chk: has("speech_emb.weight") and has("tfmr.layers.0.self_attn.q_proj.weight") and has("flow.input_embedding.weight"),
            extra = lambda b, s: read(b, s),
        ),
    ]
