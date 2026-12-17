# How a release of Fish Drama-3 is read onto the program
# `models/fish_drama3.poem` makes: Hugging Face's `model.language_model.`
# trunk, its experts expert by expert, and the audio decoder under
# `audio_decoder*`. Each weight is read under its canonical name, the path of
# its field in the model's state.

load("./lib/codec.star", "dequantized", "kept", "land", "read_bank", "read_expr", "read_tensor")

def read_mtp(b, ml, pfx, emb_leaf):
    t = lambda w, leaf: read_tensor(b, w, pfx + "." + leaf, part = "audio")
    t(ml.cb_embed, emb_leaf)
    t(ml.enorm.w, "enorm.weight")
    t(ml.hnorm.w, "hnorm.weight")
    t(ml.eh_proj, "eh_proj.weight")
    t(ml.attn_norm.w, "transformer_layer.attention_norm.weight")
    t(ml.wqkv, "transformer_layer.attention.wqkv.weight")
    t(ml.q_norm.w, "transformer_layer.attention.q_norm.weight")
    t(ml.k_norm.w, "transformer_layer.attention.k_norm.weight")
    t(ml.wo, "transformer_layer.attention.wo.weight")
    t(ml.ffn_norm.w, "transformer_layer.ffn_norm.weight")
    t(ml.ffn.gate, "transformer_layer.feed_forward.w1.weight")
    t(ml.ffn.down, "transformer_layer.feed_forward.w2.weight")
    t(ml.ffn.up, "transformer_layer.feed_forward.w3.weight")
    t(ml.final_norm.w, "final_layernorm.weight")

def read_release(b, s):
    read_tensor(b, s.embed, "model.language_model.embed_tokens.weight")
    read_tensor(b, s.final_norm.w, "model.language_model.norm.weight")
    read_tensor(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.language_model.layers.{}.{}".format(l, leaf)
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
        f = w.mlp
        read_tensor(b, f.router, n("mlp.gate.weight"))
        count = f.gate.shape[0]
        for bk, leaf in [(f.gate, "gate_proj"), (f.up, "up_proj"), (f.down, "down_proj")]:
            names = [n("mlp.experts.{}.{}.weight".format(e, leaf)) for e in range(count)]
            # While probed, the bank's legs as stored; read, a bank kept at
            # its codes, or one landed from each expert's dequantized legs.
            if not b.reads_weights or kept(bk):
                read_bank(b, bk, [[k] for k in names])
            else:
                land(b, bk, concat(0, [dequantized(b, k).transmute([1] + bk.shape[1:], raw(dtype.bf16)) for k in names]))
        read_tensor(b, f.shared.gate, n("mlp.shared_expert.gate_proj.weight"))
        read_tensor(b, f.shared.up, n("mlp.shared_expert.up_proj.weight"))
        read_tensor(b, f.shared.down, n("mlp.shared_expert.down_proj.weight"))
        read_tensor(b, f.shared_gate, n("mlp.shared_expert_gate.weight"))
    ad = s.audio_dec
    if ad != None:
        read_tensor(b, ad.codebook_embeddings, "audio_decoder.codebook_embeddings.weight", part = "audio")
        for i, ml in enumerate(ad.shared):
            read_mtp(b, ml, "audio_decoder_mtp_shared.layers.{}".format(i), "semantic_embedding.weight")
        for i, ml in enumerate(ad.mtp):
            read_mtp(b, ml, "audio_decoder_mtp.layers.{}".format(i), "codebook_embedding.weight")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.language_model.embed_tokens.weight") and has("audio_decoder_mtp_shared.layers.0.enorm.weight"),
            extra = read_release,
        ),
    ]
