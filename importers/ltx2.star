# How a release is read onto the program `models/ltx2.poem` makes. Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/staged.star", "via")

def checkpoints_of(c):
    dim = c.heads * c.head_dim
    audio_dim = c.audio_heads * c.audio_head_dim

    def read_biased(reads, proj, stem):
        reads.read(proj.w, stem + ".weight")
        reads.read(proj.bias, stem + ".bias")

    def adaln_order(slices):
        return {
            2: [1, 0],
            9: [1, 0, 2, 4, 3, 5, 7, 6, 8],
        }[slices]

    def reordered(e, order, width, axis = 0):
        return concat(axis, [e.slice(axis, i * width, width) for i in order])

    def ordered(name, order, width):
        if order == list(range(len(order))):
            return src(name)
        return reordered(src(name), order, width)

    def table(reads, w, name, order):
        held = stored(name)
        reads.read_expr(w, ordered(name, order, 1).transmute(w.shape, held), names = name)

    def banded(reads, w, name, start, length):
        held = stored(name)
        reads.read_expr(w, src(name).slice(0, start, length).transmute(w.shape, held), names = name)

    def zero_row(reads, w):
        if reads.probing:
            return
        want = encoding(w.dtype)
        if want.raw == None:
            fail("`{}`: declared {}; a stated zero row wants a raw dtype".format(w.name, want))
        reads.push(tensor(w.name, fill(0.0, w.shape, raw(want.raw)), want, shape = w.shape))

    def conv_out_rows():
        p = 4
        rows = []
        for ch in range(3):
            for ph in range(p):
                for pw in range(p):
                    rows.append(ch * p * p + pw * p + ph)
        return rows

    def read_vae_conv(reads, cv, stem, rows = None):
        name = stem + ".conv.weight"
        held = stored(name)
        bias = stem + ".conv.bias"
        if rows != None:
            reads.read_over(cv.w, name, lambda e: e.gather(0, rows).transmute(cv.w.shape, held))
            reads.read_over(cv.bias, bias, lambda e: e.gather(0, rows))
        else:
            reads.read_over(cv.w, name, lambda e: e.transmute(cv.w.shape, held))
            reads.read(cv.bias, bias)

    def read_vae_resnet(reads, r, stem):
        read_vae_conv(reads, r.conv1, stem + ".conv1")
        read_vae_conv(reads, r.conv2, stem + ".conv2")

    def read_vae(reads, v):
        at = lambda tail: "vae." + tail
        reads.read(v.latents_mean, at("latents_mean"))
        reads.read(v.latents_std, at("latents_std"))
        zero_row(reads, v.zero)

        read_vae_conv(reads, v.conv_in, at("decoder.conv_in"))
        for r, res in enumerate(v.mid):
            read_vae_resnet(reads, res, at("decoder.mid_block.resnets.{}".format(r)))
        for i, up in enumerate(v.up):
            stem = at("decoder.up_blocks.{}".format(i))
            read_vae_conv(reads, up.upsampler, stem + ".upsamplers.0.conv")
            for r, res in enumerate(up.resnets):
                read_vae_resnet(reads, res, "{}.resnets.{}".format(stem, r))
        read_vae_conv(reads, v.conv_out, at("decoder.conv_out"), conv_out_rows())

    def read_adaln(reads, head, stem, width, order):
        emb = stem + ".emb.timestep_embedder"
        read_biased(reads, head.embed.linear_1, emb + ".linear_1")
        read_biased(reads, head.embed.linear_2, emb + ".linear_2")
        proj = stem + ".linear"
        reads.read_expr(head.proj.w, ordered(proj + ".weight", order, width), names = proj + ".weight")
        reads.read_expr(head.proj.bias, ordered(proj + ".bias", order, width), names = proj + ".bias")

    def read_stream(reads, st, proj_in, time_embed, prefix, width):
        video = prefix == ""
        read_biased(reads, st.patchify, proj_in)
        read_adaln(reads, st.adaln, time_embed, width, adaln_order(9))
        l2 = time_embed + ".emb.timestep_embedder.linear_2"
        rows = list(range(width)) + list(range(width))
        twice = lambda tail: src(l2 + "." + tail).gather(0, rows)
        reads.read_expr(st.head_proj.w, twice("weight"), names = l2 + ".weight")
        reads.read_expr(st.head_proj.bias, twice("bias"), names = l2 + ".bias")
        table(reads, st.head_table, "dit.{}scale_shift_table".format(prefix), adaln_order(2))
        av = "dit.av_cross_attn_{}".format("video" if video else "audio")
        read_adaln(reads, st.av_ss, av + "_scale_shift", width, [0, 1, 2, 3])
        read_adaln(reads, st.av_gate, av + ("_a2v_gate" if video else "_v2a_gate"), width, [0])
        read_biased(reads, st.proj_out, "dit.{}proj_out".format(prefix))

    def read_attention(reads, a, stem):
        read_biased(reads, a.q, stem + ".to_q")
        read_biased(reads, a.k, stem + ".to_k")
        read_biased(reads, a.v, stem + ".to_v")
        reads.read(a.q_norm.w, stem + ".norm_q.weight")
        reads.read(a.k_norm.w, stem + ".norm_k.weight")
        read_biased(reads, a.gate, stem + ".to_gate_logits")
        read_biased(reads, a.out, stem + ".to_out.0")

    def read_ffn(reads, ff, stem, biased):
        if biased:
            read_biased(reads, ff.up, stem + ".net.0.proj")
            read_biased(reads, ff.down, stem + ".net.2")
        else:
            reads.read(ff.up, stem + ".net.0.proj.weight")
            reads.read(ff.down, stem + ".net.2.weight")

    def read_side(reads, sd, stem, prefix, biased):
        table(reads, sd.table, "{}.{}scale_shift_table".format(stem, prefix), adaln_order(9))
        av = "{}.{}_a2v_cross_attn_scale_shift_table".format(stem, "video" if prefix == "" else "audio")
        banded(reads, sd.av_ss_table, av, 0, 4)
        banded(reads, sd.av_gate_table, av, 4, 1)
        table(reads, sd.prompt_table, "{}.{}prompt_scale_shift_table".format(stem, prefix), adaln_order(2))
        read_attention(reads, sd.self_attn, "{}.{}attn1".format(stem, prefix))
        read_attention(reads, sd.cross, "{}.{}attn2".format(stem, prefix))
        read_ffn(reads, sd.ffn, "{}.{}ff".format(stem, prefix), biased)

    def read_connector(reads, conn, stem):
        registers = "connectors.{}_connector.learnable_registers".format(stem)
        reads.read_expr(conn.registers, concat(0, [src(registers)] * (1024 // 128)), names = registers)
        for l, b in enumerate(conn.blocks):
            at = "connectors.{}_connector.transformer_blocks.{}".format(stem, l)
            read_attention(reads, b.attn, at + ".attn1")
            read_ffn(reads, b.ffn, at + ".ff", True)

    def read_dit(reads, dit):
        at = lambda tail: "dit." + tail
        read_stream(reads, dit.video, at("proj_in"), at("time_embed"), "", dim)
        read_stream(reads, dit.audio, at("audio_proj_in"), at("audio_time_embed"), "audio_", audio_dim)
        read_adaln(reads, dit.prompt, at("prompt_adaln"), dim, adaln_order(2))
        read_adaln(reads, dit.audio_prompt, at("audio_prompt_adaln"), audio_dim, adaln_order(2))
        for i, b in enumerate(dit.blocks):
            stem = at("transformer_blocks.{}".format(i))
            read_side(reads, b.video, stem, "", False)
            read_side(reads, b.audio, stem, "audio_", True)
            read_attention(reads, b.a2v, stem + ".audio_to_video_attn")
            read_attention(reads, b.v2a, stem + ".video_to_audio_attn")
        read_connector(reads, dit.video_conn, "video")
        read_connector(reads, dit.audio_conn, "audio")

    def read_text_encoder(reads, te):
        at = lambda leaf: "te.model.language_model." + leaf
        reads.read(te.embed, at("embed_tokens.weight"))
        reads.read(te.final_norm.w, at("norm.weight"))
        for l, w in enumerate(te.layers):
            n = lambda leaf: at("layers.{}.{}".format(l, leaf))
            reads.read(w.attn_norm.w, n("input_layernorm.weight"))
            reads.read(w.post_attn_norm.w, n("post_attention_layernorm.weight"))
            reads.read(w.pre_ffw_norm.w, n("pre_feedforward_layernorm.weight"))
            reads.read(w.post_ffw_norm.w, n("post_feedforward_layernorm.weight"))
            reads.read(w.q, n("self_attn.q_proj.weight"))
            reads.read(w.k, n("self_attn.k_proj.weight"))
            v = n("self_attn.v_proj.weight")
            reads.read(w.v, v if has(v) else n("self_attn.k_proj.weight"))
            reads.read(w.o, n("self_attn.o_proj.weight"))
            reads.read(w.q_norm.w, n("self_attn.q_norm.weight"))
            reads.read(w.k_norm.w, n("self_attn.k_norm.weight"))
            reads.read(w.gate, n("mlp.gate_proj.weight"))
            reads.read(w.up, n("mlp.up_proj.weight"))
            reads.read(w.down, n("mlp.down_proj.weight"))
            reads.read(w.scalar, n("layer_scalar"))

        # The checkpoint stacks the states channel-major (`c·49 + state`), ours
        # state-major.
        gemma_hidden = 3840
        text_states = 49
        cols = [ch * text_states + st for st in range(text_states) for ch in range(gemma_hidden)]
        for p, stream_name in zip(te.proj, ["video", "audio"]):
            stem = "connectors.{}_text_proj_in".format(stream_name)
            reads.read_expr(p.w, src(stem + ".weight").gather(1, cols), names = stem + ".weight")
            reads.read(p.bias, stem + ".bias")

    def read(reads, m):
        read_dit(reads, m.dit)
        if m.te != None:
            read_text_encoder(reads, m.te)
        if m.vae != None:
            read_vae(reads, m.vae)

    return [
        # Its audio stream's attention to the video's: any pipeline holds
        # tensors under `dit.`.
        checkpoint("hf", recognizes = lambda checkpoint: has("dit.transformer_blocks.0.audio_to_video_attn.to_q.weight"), extra = via(read)),
    ]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer/tokenizer.json"])
    return checkpoints_of(c)
