# How a release of TimesFM 2.0 or 2.5 is read onto the program
# `models/timesfm2.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

def read_b(b, proj, stem):
    b.read(proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_res_b(b, blk, stem, hidden_leaf):
    read_b(b, blk.hidden_layer, stem + "." + hidden_leaf)
    read_b(b, blk.output_layer, stem + ".output_layer")
    read_b(b, blk.residual_layer, stem + ".residual_layer")

def read_res(b, blk, stem, hidden_leaf):
    b.read(blk.hidden_layer, stem + "." + hidden_leaf + ".weight")
    b.read(blk.output_layer, stem + ".output_layer.weight")
    b.read(blk.residual_layer, stem + ".residual_layer.weight")

def read_v25(b, s):
    """TimesFM 2.5: `tokenizer`, `stacked_xf.{l}`,
    `output_projection_{point,quantiles}`."""
    read_res_b(b, s.input_ff, "tokenizer", "hidden_layer")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "stacked_xf.{}.{}".format(l, leaf)
        b.read(w.pre_attn_norm.w, n("pre_attn_ln.scale"))
        b.read(w.attn.qkv, n("attn.qkv_proj.weight"))
        b.read(w.attn.q_norm.w, n("attn.query_ln.scale"))
        b.read(w.attn.k_norm.w, n("attn.key_ln.scale"))
        b.read(w.attn.scaling, n("attn.per_dim_scale.per_dim_scale"))
        b.read(w.attn.o, n("attn.out.weight"))
        b.read(w.post_attn_norm.w, n("post_attn_ln.scale"))
        b.read(w.pre_ff_norm.w, n("pre_ff_ln.scale"))
        b.read(w.fc1, n("ff0.weight"))
        b.read(w.fc2, n("ff1.weight"))
        b.read(w.post_ff_norm.w, n("post_ff_ln.scale"))
    read_res(b, s.point_head, "output_projection_point", "hidden_layer")
    if s.quantile_head != None:
        read_res(b, s.quantile_head, "output_projection_quantiles", "hidden_layer")

def read_v20(b, s):
    """TimesFM 2.0: `decoder.` (`input_ff_layer`, `freq_emb`, `layers.{l}`)
    and `horizon_ff_layer`."""
    if s.freq_embed != None:
        b.read(s.freq_embed, "decoder.freq_emb.weight")
    read_res_b(b, s.input_ff, "decoder.input_ff_layer", "input_layer")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "decoder.layers.{}.{}".format(l, leaf)
        b.read(w.pre_attn_norm.w, n("input_layernorm.weight"))
        read_b(b, w.attn.q, n("self_attn.q_proj"))
        read_b(b, w.attn.k, n("self_attn.k_proj"))
        read_b(b, w.attn.v, n("self_attn.v_proj"))
        read_b(b, w.attn.o, n("self_attn.o_proj"))
        b.read(w.attn.scaling, n("self_attn.scaling"))
        b.read(w.pre_ff_norm.w, n("mlp.layer_norm.weight"))
        b.read(w.pre_ff_norm.bias, n("mlp.layer_norm.bias"))
        read_b(b, w.fc1, n("mlp.gate_proj"))
        read_b(b, w.fc2, n("mlp.down_proj"))
    read_res_b(b, s.point_head, "horizon_ff_layer", "input_layer")

def checkpoints(b, s, m):
    """TimesFM 2.5's checkpoint where the model packs its q, k and v
    (`m.dims.qkv_packed`), else TimesFM 2.0's."""
    if m.dims.qkv_packed:
        recognizes = lambda ckpt: (
            has("stacked_xf.0.attn.qkv_proj.weight")
            and has("tokenizer.hidden_layer.weight")
            and has("output_projection_point.output_layer.weight")
        )
        read = read_v25
    else:
        recognizes = lambda ckpt: (
            has("decoder.layers.0.self_attn.q_proj.weight")
            and has("decoder.input_ff_layer.input_layer.weight")
            and has("horizon_ff_layer.output_layer.weight")
        )
        read = read_v20
    return [checkpoint("hf", recognizes = recognizes, extra = read)]
