# How a release of OmniVoice is read onto the program
# `models/omnivoice.poem` makes: Hugging Face's `llm.` backbone,
# `audio_embeddings` / `audio_heads`, and the audio tokenizer's `quantizer.`
# and `acoustic_decoder.`. Each weight is read under its canonical name, the
# path of its field in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor")

def read_b(b, proj, stem, part = None):
    read_tensor(b, proj.w, stem + ".weight", part = part)
    read_tensor(b, proj.bias, stem + ".bias", part = part)

def read_conv(b, cv, stem):
    name = stem + ".weight"
    read_expr(b, cv.w, name, lambda: src(name).transmute(cv.w.shape, stored(name)), part = "audio")
    read_tensor(b, cv.bias, stem + ".bias", part = "audio")

def read_snake(b, sn, name):
    read_expr(b, sn.alpha, name, lambda: src(name).transmute(sn.alpha.shape, stored(name)), part = "audio")

def read_up(b, blk, bp, ch, c_out, r):
    up_w = bp + "conv_t1.weight"
    up_b = bp + "conv_t1.bias"
    read_expr(
        b,
        blk.up.w,
        up_w,
        lambda: src(up_w).permute([ch, c_out, 2, r], [1, 3, 0, 2], stored(up_w), flip = [3]).transmute([c_out * r, 2 * ch], stored(up_w)),
        part = "audio",
    )
    read_expr(b, blk.up.bias, up_b, lambda: src(up_b).gather(0, [o // r for o in range(r * c_out)]), part = "audio")

def read_release(b, s, c):
    read_tensor(b, s.text_embed, "llm.embed_tokens.weight")
    read_tensor(b, s.audio_embed, "audio_embeddings.weight")
    for l, layer in enumerate(s.layers):
        p = lambda leaf: "llm.layers.{}.{}".format(l, leaf)
        read_tensor(b, layer.attn_norm.w, p("input_layernorm.weight"))
        read_tensor(b, layer.q, p("self_attn.q_proj.weight"))
        read_tensor(b, layer.k, p("self_attn.k_proj.weight"))
        read_tensor(b, layer.v, p("self_attn.v_proj.weight"))
        read_tensor(b, layer.o, p("self_attn.o_proj.weight"))
        read_tensor(b, layer.q_norm.w, p("self_attn.q_norm.weight"))
        read_tensor(b, layer.k_norm.w, p("self_attn.k_norm.weight"))
        read_tensor(b, layer.mlp_norm.w, p("post_attention_layernorm.weight"))
        read_tensor(b, layer.mlp.gate, p("mlp.gate_proj.weight"))
        read_tensor(b, layer.mlp.up, p("mlp.up_proj.weight"))
        read_tensor(b, layer.mlp.down, p("mlp.down_proj.weight"))
    read_tensor(b, s.norm.w, "llm.norm.weight")
    read_tensor(b, s.audio_heads, "audio_heads.weight")

    if s.codec_q != None:
        for i in range(c.codebooks):
            qp = "quantizer.quantizers.{}.".format(i)
            read_tensor(b, s.codec_q.books[i], qp + "codebook.embed", part = "audio")
            read_b(b, s.codec_q.proj_out[i], qp + "project_out", part = "audio")
        read_b(b, s.codec_q.fc2, "fc2", part = "audio")

    if s.codec_dec != None:
        d = s.codec_dec
        read_conv(b, d.conv1, "acoustic_decoder.conv1")
        ch = c.codec_width
        for i, (blk, r) in enumerate(zip(d.blocks, c.codec_rates)):
            bp = "acoustic_decoder.block.{}.".format(i)
            c_out = ch // 2
            read_snake(b, blk.snake, bp + "snake1.alpha")
            read_up(b, blk, bp, ch, c_out, r)
            for j, u in enumerate(blk.units):
                up = bp + "res_unit{}.".format(j + 1)
                read_snake(b, u.snake1, up + "snake1.alpha")
                read_conv(b, u.conv1, up + "conv1")
                read_snake(b, u.snake2, up + "snake2.alpha")
                read_conv(b, u.conv2, up + "conv2")
            ch = c_out
        read_snake(b, d.snake, "acoustic_decoder.snake1.alpha")
        read_conv(b, d.conv2, "acoustic_decoder.conv2")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("audio_embeddings.weight") and has("audio_heads.weight") and has("llm.embed_tokens.weight"),
            extra = lambda b, s: read_release(b, s, c),
        ),
    ]
