# How a release of ERNIE-5.5 Flash is read onto the program
# `models/ernie5.poem` makes (`baidu/ERNIE-5.5-Flash-Preview`): bf16, or as
# released, block FP8 beside routed experts MXFP4 a leg at a time (e2m1
# pairs beside e8m0 `weight_scale_inv`), widened where the deployment does
# not keep them. Each weight is read under its canonical name, the path of
# its field in the model's state.

load("./lib/codec.star", "land", "read_expr", "read_tensor", "read_weight")

def read_hc(b, hc, prefix):
    read_tensor(b, hc.base, prefix + ".bias")
    mp = prefix + ".mapping_proj.weight"
    alphas = [prefix + ".alpha_pre", prefix + ".alpha_post", prefix + ".alpha_res"]
    if not b.reads_weights:
        b.reads_leaf(hc.dynamic, mp)
        b.reads_leaf(hc.scale, alphas)
        return
    b.read_expr(hc.dynamic, src(mp).permute([hc.dynamic.shape[1], hc.dynamic.shape[0]], [1, 0], stored(mp)))
    b.read_expr(hc.scale, concat(0, [src(a) for a in alphas]))

def read_mla(b, a, n):
    read_weight(b, a.q_a_proj, n("self_attn.q_a_proj.weight"), quantized = "widen")
    read_tensor(b, a.q_a_norm.w, n("self_attn.q_a_layernorm.weight"))
    read_weight(b, a.q_b_proj, n("self_attn.q_b_proj.weight"), quantized = "widen")
    read_weight(b, a.kv_a_proj, n("self_attn.kv_a_proj_with_mqa.weight"), quantized = "widen")
    read_tensor(b, a.kv_a_norm.w, n("self_attn.kv_a_layernorm.weight"))
    read_weight(b, a.kv_b_proj, n("self_attn.kv_b_proj.weight"), quantized = "widen")
    read_weight(b, a.gate, n("self_attn.gate_proj.weight"), quantized = "widen")
    read_weight(b, a.o_proj, n("self_attn.o_proj.weight"), quantized = "widen")
    read_tensor(b, a.sink, n("self_attn.core_attention.softmax_offset"))
    ix = a.indexer
    read_weight(b, ix.q_proj, n("self_attn.core_attention.indexer.wq_b.weight"), quantized = "widen")
    read_weight(b, ix.k_proj, n("self_attn.core_attention.indexer.wk.weight"), quantized = "widen")
    read_weight(b, ix.weights_proj, n("self_attn.core_attention.indexer.weights_proj.weight"), quantized = "widen")
    read_tensor(b, ix.k_norm.w, n("self_attn.core_attention.indexer.k_norm.weight"))
    read_tensor(b, ix.k_norm.bias, n("self_attn.core_attention.indexer.k_norm.bias"))

def read_vha(b, a, n):
    read_weight(b, a.q_down, n("self_attn.linear_q_down_proj.weight"), quantized = "widen")
    read_tensor(b, a.q_norm.w, n("self_attn.q_layernorm.weight"))
    read_weight(b, a.q_up, n("self_attn.linear_q_up_proj.weight"), quantized = "widen")
    read_weight(b, a.kv_down, n("self_attn.linear_kv_proj.weight"), quantized = "widen")
    read_tensor(b, a.kv_norm.w, n("self_attn.kv_layernorm.weight"))
    read_weight(b, a.gate, n("self_attn.gate_proj.weight"), quantized = "widen")
    read_tensor(b, a.o_down, n("self_attn.linear_o_group_proj"))
    read_weight(b, a.o_up, n("self_attn.o_proj.weight"), quantized = "widen")
    read_tensor(b, a.sink, n("self_attn.core_attention.attn_sink"))
    cp = lambda leaf: n("self_attn.core_attention.compressor." + leaf)
    read_tensor(b, a.compressor.wkv, cp("linear_wkv.weight"))
    read_tensor(b, a.compressor.wgate, cp("linear_wgate.weight"))
    read_tensor(b, a.compressor.ape, cp("ape"))
    read_tensor(b, a.compressor.norm.w, cp("norm.weight"))

def mxfp4_widened(b, name, scale):
    """The MXFP4 codes `name` (e2m1 pairs, a byte each) as bf16: each code
    times two to its block's e8m0 exponent (`scale`, one a 32 of each row)."""
    rows, cols = shape(name)[0], 2 * shape(name)[1]
    e = src(scale)
    if stored(scale) != raw(dtype.e8m0):
        e = e.transmute([rows, cols // 32], raw(dtype.e8m0))
    b.extend([
        tensor(name + ".e8m0", e, raw(dtype.e8m0), internal = True),
        tensor(name + ".exps", out(name + ".e8m0").cast(raw(dtype.f32)), raw(dtype.f32), internal = True),
        tensor(name + ".bf16", src(name).transmute([rows, cols], encoding(dtype.mxfp4)).scale_by(out(name + ".exps")), raw(dtype.bf16), internal = True),
    ])
    return out(name + ".bf16")

def read_experts(b, bank, n, leaf, count):
    """A routed bank from each expert's leg `leaf`: MXFP4 codes and
    exponents as released where the deployment keeps them, widened by their
    exponents where it does not, else the legs stacked as stored."""
    names = [n("block_sparse_moe.experts.{}.{}.weight".format(e, leaf)) for e in range(count)]
    sc_names = [k + "_scale_inv" for k in names]
    if not b.reads_weights:
        b.reads_leaf(bank, names)
    elif bank.dtype in [dtype.mxfp4, dtype.mxfp4a8] and has(sc_names[0]):
        b.extend([
            tensor(bank.name, concat(0, [src(k).transmute([1] + bank.shape[1:], encoding(dtype.mxfp4)) for k in names]), encoding(dtype.mxfp4), shape = bank.shape),
            tensor(scales_name(bank.name), concat(0, [src(k).transmute([1] + scales_shape(bank)[1:], encoding(dtype.e8m0)) for k in sc_names]), encoding(dtype.e8m0), shape = scales_shape(bank), scaling = bank),
        ])
    elif has(sc_names[0]):
        land(b, bank, concat(0, [mxfp4_widened(b, k, sc).transmute([1] + bank.shape[1:], raw(dtype.bf16)) for k, sc in zip(names, sc_names)]))
    else:
        dims = list(bank.shape)
        if bank.cut_axis != None:
            dims[bank.cut_axis] = -1
        b.read_expr(bank, concat(0, [src(k) for k in names]).transmute(dims, stored(names[0])))

def read_hf(b, s, c):
    read_tensor(b, s.embed, "model.embed_tokens.weight")
    read_tensor(b, s.final_norm.w, "model.norm.weight")
    read_tensor(b, s.head, "lm_head.weight")
    if c.multimax:
        read_tensor(b, s.multimax_ranges, "model.lm_head.multimax_ranges")
        read_tensor(b, s.multimax_ts, "model.lm_head.multimax_ts")
    # The streams' collapse before the final norm.
    hc = s.hc_out
    read_tensor(b, hc.base, "model.mhc_contract.hc_head_base")
    hf = "model.mhc_contract.hc_head_fn"
    read_expr(b, hc.dynamic, hf, lambda: src(hf).permute([hc.dynamic.shape[1], hc.dynamic.shape[0]], [1, 0], stored(hf)))
    read_tensor(b, hc.scale, "model.mhc_contract.hc_head_scale")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read_hc(b, w.attn_hc, n("self_attention_hyper_connection"))
        read_hc(b, w.mlp_hc, n("mlp_hyper_connection"))
        read_tensor(b, w.attn_norm.w, n("input_layernorm.weight"))
        read_tensor(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        if hasattr(w.attn, "q_a_proj"):
            read_mla(b, w.attn, n)
        else:
            read_vha(b, w.attn, n)
        if c.vha_rank:
            read_tensor(b, w.attn.vha_u, n("self_attn.vha_postmix_U"))
            read_tensor(b, w.attn.vha_v, n("self_attn.vha_postmix_V"))
        f = w.mlp
        if not hasattr(f, "router"):
            read_weight(b, f.gate, n("mlp.gate_proj.weight"), quantized = "widen")
            read_weight(b, f.up, n("mlp.up_proj.weight"), quantized = "widen")
            read_weight(b, f.down, n("mlp.down_proj.weight"), quantized = "widen")
            continue
        read_tensor(b, f.router, n("block_sparse_moe.gate.weight"))
        if c.split_routing:
            read_tensor(b, f.router_1, n("block_sparse_moe.gate.weight_1"))
        if c.learned_scaling:
            read_tensor(b, f.gain, n("block_sparse_moe.gate.routed_scaling_factor_param"))
        read_tensor(b, f.bias, n("block_sparse_moe.e_score_correction_bias"))
        read_weight(b, f.fc1_latent, n("block_sparse_moe.fc1_latent_proj.weight"), quantized = "widen")
        read_tensor(b, f.latent_norm.w, n("block_sparse_moe.latent_norm.weight"))
        read_weight(b, f.fc2_latent, n("block_sparse_moe.fc2_latent_proj.weight"), quantized = "widen")
        read_experts(b, f.gate, n, "w1", c.experts)
        read_experts(b, f.up, n, "w3", c.experts)
        read_experts(b, f.down, n, "w2", c.experts)
        sh = lambda leaf: n("block_sparse_moe.shared_experts.{}.weight".format(leaf))
        read_weight(b, f.shared.gate, sh("w1"), quantized = "widen")
        read_weight(b, f.shared.up, sh("w3"), quantized = "widen")
        read_weight(b, f.shared.down, sh("w2"), quantized = "widen")

def checkpoints(b, s, m):
    """The formats an ERNIE-5.5 Flash release is read in, onto the model `m`."""
    c = m.dims
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.embed_tokens.weight") and has("model.layers.0.self_attn.vha_postmix_U"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
