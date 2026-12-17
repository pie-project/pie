# How a release of Kokoro is read onto the program `models/kokoro.poem`
# makes: the release's PyTorch weights, weight-normed or not. Each weight is
# read under its canonical name, the path of its field in the model's
# state.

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
    b.read_tokenizer(s.tokenizer, ["config.json#vocab"])

    def read_b(reads, proj, stem):
        read_tensor(reads, proj.w, stem + ".weight")
        read_tensor(reads, proj.bias, stem + ".bias")

    def read_ln(reads, ln, stem):
        read_tensor(reads, ln.w, stem + ".weight")
        read_tensor(reads, ln.bias, stem + ".bias")

    def read_conv(reads, cv, stem, biased = True):
        names = [stem + ".weight", stem + ".weight_v"]
        read_expr(reads, cv.w, names, lambda: (lambda name: src(name).transmute(cv.w.shape, stored(name)))(held_of(names)))
        if biased:
            read_tensor(reads, cv.bias, stem + ".bias")

    def read_adain_blk(reads, blk, stem):
        read_b(reads, blk.norm1, stem + ".norm1.fc")
        read_conv(reads, blk.conv1, stem + ".conv1")
        read_b(reads, blk.norm2, stem + ".norm2.fc")
        read_conv(reads, blk.conv2, stem + ".conv2")
        if blk.conv1x1 != None:
            read_conv(reads, blk.conv1x1, stem + ".conv1x1", biased = False)
        if blk.pool != None:
            read_conv(reads, blk.pool, stem + ".pool")

    def read_bilstm(reads, cell, stem):
        read_tensor(reads, cell.fwd_ih.w, stem + ".weight_ih_l0")
        read_tensor(reads, cell.fwd_ih.bias, stem + ".bias_ih_l0")
        read_tensor(reads, cell.fwd_hh.w, stem + ".weight_hh_l0")
        read_tensor(reads, cell.fwd_hh.bias, stem + ".bias_hh_l0")
        read_tensor(reads, cell.bwd_ih.w, stem + ".weight_ih_l0_reverse")
        read_tensor(reads, cell.bwd_ih.bias, stem + ".bias_ih_l0_reverse")
        read_tensor(reads, cell.bwd_hh.w, stem + ".weight_hh_l0_reverse")
        read_tensor(reads, cell.bwd_hh.bias, stem + ".bias_hh_l0_reverse")

    def read(reads, m):
        read_tensor(reads, m.plbert.word_embed, "bert.embeddings.word_embeddings.weight")
        read_tensor(reads, m.plbert.pos_embed, "bert.embeddings.position_embeddings.weight")
        read_ln(reads, m.plbert.emb_norm, "bert.embeddings.LayerNorm")
        read_b(reads, m.plbert.emb_proj, "bert.encoder.embedding_hidden_mapping_in")
        ap = "bert.encoder.albert_layer_groups.0.albert_layers.0."
        read_b(reads, m.plbert.layer.q, ap + "attention.query")
        read_b(reads, m.plbert.layer.k, ap + "attention.key")
        read_b(reads, m.plbert.layer.v, ap + "attention.value")
        read_b(reads, m.plbert.layer.o, ap + "attention.dense")
        read_ln(reads, m.plbert.layer.attn_norm, ap + "attention.LayerNorm")
        read_b(reads, m.plbert.layer.ff1, ap + "ffn")
        read_b(reads, m.plbert.layer.ff2, ap + "ffn_output")
        read_ln(reads, m.plbert.layer.ff_norm, ap + "full_layer_layer_norm")
        read_b(reads, m.plbert.bert_proj, "bert_encoder")

        read_tensor(reads, m.text_cnn.embedding, "text_encoder.embedding.weight")
        for i, (cv, ln) in enumerate(zip(m.text_cnn.convs, m.text_cnn.norms)):
            read_conv(reads, cv, "text_encoder.cnn.{}.0".format(i))
            read_tensor(reads, ln.w, "text_encoder.cnn.{}.1.gamma".format(i))
            read_tensor(reads, ln.bias, "text_encoder.cnn.{}.1.beta".format(i))
        read_bilstm(reads, m.duration.text_lstm, "text_encoder.lstm")

        for i, (cell, norm) in enumerate(zip(m.duration.pred_lstms, m.duration.pred_norms)):
            read_bilstm(reads, cell, "predictor.text_encoder.lstms.{}".format(2 * i))
            read_b(reads, norm, "predictor.text_encoder.lstms.{}.fc".format(2 * i + 1))
        read_bilstm(reads, m.duration.dur_lstm, "predictor.lstm")
        read_b(reads, m.duration.duration_proj, "predictor.duration_proj.linear_layer")
        read_bilstm(reads, m.duration.shared_lstm, "predictor.shared")

        for i, blk in enumerate(m.prosody.f0):
            read_adain_blk(reads, blk, "predictor.F0.{}".format(i))
        for i, blk in enumerate(m.prosody.n):
            read_adain_blk(reads, blk, "predictor.N.{}".format(i))
        read_conv(reads, m.prosody.f0_proj, "predictor.F0_proj")
        read_conv(reads, m.prosody.n_proj, "predictor.N_proj")

        v = m.vocoder
        read_conv(reads, v.f0_conv, "decoder.F0_conv")
        read_conv(reads, v.n_conv, "decoder.N_conv")
        read_conv(reads, v.asr_res, "decoder.asr_res.0")
        read_adain_blk(reads, v.encode, "decoder.encode")
        for i, blk in enumerate(v.decode):
            read_adain_blk(reads, blk, "decoder.decode.{}".format(i))
        ch = c.istft_ch
        rb_idx = 0
        for i, r in enumerate(c.up_rates):
            c_out = ch // 2
            up_stem = "decoder.generator.ups.{}".format(i)
            up_ws = [up_stem + ".weight", up_stem + ".weight_v"]
            read_expr(reads, v.ups[i].w, up_ws, lambda: (lambda up_w: src(up_w).permute([ch, c_out, 2, r], [1, 3, 0, 2], stored(up_w), flip = [3]).transmute([c_out * r, 2 * ch], stored(up_w)))(held_of(up_ws)))
            read_expr(reads, v.ups[i].bias, up_stem + ".bias", lambda: src(up_stem + ".bias").gather(0, [o // r for o in range(r * c_out)]))
            for rb in v.resblocks[i]:
                rp = "decoder.generator.resblocks.{}.".format(rb_idx)
                for j in range(len(c.res_dilations)):
                    read_conv(reads, rb.convs1[j], rp + "convs1.{}".format(j))
                    read_conv(reads, rb.convs2[j], rp + "convs2.{}".format(j))
                    read_b(reads, rb.adain1[j], rp + "adain1.{}.fc".format(j))
                    read_b(reads, rb.adain2[j], rp + "adain2.{}.fc".format(j))
                    a1 = rp + "alpha1.{}".format(j)
                    a2 = rp + "alpha2.{}".format(j)
                    read_expr(reads, rb.alpha1[j].alpha, a1, lambda: src(a1).transmute([c_out], stored(a1)))
                    read_expr(reads, rb.alpha2[j].alpha, a2, lambda: src(a2).transmute([c_out], stored(a2)))
                rb_idx += 1
            ch = c_out
        read_conv(reads, v.conv_post, "decoder.generator.conv_post")

    return [
        checkpoint(
            "hf",
            recognizes = lambda chk: has("bert.embeddings.word_embeddings.weight") and (
                has("decoder.generator.conv_post.weight") or has("decoder.generator.conv_post.weight_v")
            ),
            extra = lambda b, s: read(b, s),
        ),
    ]
