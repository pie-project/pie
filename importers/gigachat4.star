# How a release of GigaChat-4 is read onto the program
# `models/gigachat4.poem` makes. Each weight is read under its canonical
# name, the path of its field in the model's state.

load("./lib/codec.star", "bank", "dequantized", "kept", "kind", "land", "read_expr", "read_weight")

# How a GigaChat-4 checkpoint is laid out (Hugging Face `model.layers.`):
# bf16, or (the releases) block FP8, widened to bf16 where the deployment
# does not keep it; or mlx_lm's affine codes, its experts stacked under
# `mlp.switch_mlp.` and its latent up-projection split in two.

def widened_rows(b, name, at, width):
    """Rows `at` to `at + width` of `name` widened to bf16 by their block
    factors, in a tensor of their own (joined e4m3 runs, left to the landing
    cast, were read with no factors at all)."""
    leg = "{}.rows{}".format(name, at)
    b.push(tensor(leg, src(name).slice(0, at, width).cast(raw(dtype.bf16)), raw(dtype.bf16), internal = True))
    return out(leg)

def mlx_widened(b, name, dims):
    """mlx_lm's affine codes `name` (4- or 8-bit, groups of 64) widened to
    bf16 at `dims`."""
    stem = name[:-len(".weight")]
    codes = encoding(dtype.u8g64) if 32 * shape(name)[-1] == 8 * dims[-1] else encoding(dtype.u4g64)
    bf16 = raw(dtype.bf16)
    b.push(tensor(stem + ".codes", src(name).transmute(dims, codes), codes, internal = True))
    b.push(tensor(stem + ".s", src(stem + ".scales"), bf16, internal = True))
    b.push(tensor(stem + ".b", src(stem + ".biases"), bf16, internal = True))
    b.push(tensor(stem + ".scaled", out(stem + ".codes").scale_by(out(stem + ".s")), bf16, shape = dims, internal = True))
    b.push(tensor(stem + ".bf16", out(stem + ".scaled").bias_by(out(stem + ".b")), bf16, shape = dims, internal = True))
    return out(stem + ".bf16")

def mlx_kv_b(b, c, w, stem):
    """The latent up-projection from mlx_lm's split of it: `embed_q` (each
    head's nope rows of the keys, transposed) and `unembed_out` (each head's
    value rows), interleaved head by head as `kv_b_proj` holds them."""
    h, nope, v, r = c.mla_heads, c.qk_nope_head_dim, c.v_head_dim, c.kv_lora_rank
    bf16 = raw(dtype.bf16)
    q = mlx_widened(b, stem + "embed_q.weight", [h, r, nope])
    b.push(tensor(stem + "embed_q.t", q.transmute([h * r, nope], bf16).permute([h * r, nope], [1, 0], bf16), bf16, internal = True))
    o = mlx_widened(b, stem + "unembed_out.weight", [h, v, r])
    b.push(tensor(stem + "kv_b.rows", concat(0, [out(stem + "embed_q.t").transmute([nope * h, r], bf16), o.transmute([h * v, r], bf16)]), bf16, internal = True))
    rows = []
    for head in range(h):
        rows += [i * h + head for i in range(nope)] + [nope * h + head * v + i for i in range(v)]
    land(b, w, out(stem + "kv_b.rows").gather(0, rows))

def read_gn(b, gn, stem):
    read_weight(b, gn.norm.w, stem + ".weight")
    read_weight(b, gn.gate_up, stem + ".gate_up_projection.weight")
    read_weight(b, gn.gate_down, stem + ".gate_down_projection.weight")

def read_gdn(b, g, n, c):
    # Stored a key head at a time, [q | k | v | z] within each (and [b | a]
    # within each head of in_proj_ba); the model reads all q, then k, then
    # v, as the conv's channels run.
    v_g = (c.v_heads // c.k_heads) * c.v_dim
    stride = 2 * c.k_dim + 2 * v_g
    pick = lambda at, width: [h * stride + at + i for h in range(c.k_heads) for i in range(width)]
    per = c.v_heads // c.k_heads
    ba_pick = lambda at: [h * 2 * per + at + i for h in range(c.k_heads) for i in range(per)]
    qkvz = n("self_attn.in_proj_qkvz.weight")
    if not b.reads_weights:
        b.reads_leaf(g.in_qkv, qkvz)
        b.reads_leaf(g.in_z, qkvz)
    elif has(n("self_attn.in_proj_qkvz.scales")):
        # mlx_lm's affine codes: their rows gathered as stored.
        b.read_gathered(g.in_qkv, qkvz, pick(0, c.k_dim) + pick(c.k_dim, c.k_dim) + pick(2 * c.k_dim, v_g))
        b.read_gathered(g.in_z, qkvz, pick(2 * c.k_dim + v_g, v_g))
    elif kept(g.in_qkv) or kind(qkvz) == None:
        read_weight(b, g.in_qkv, qkvz, rows = pick(0, c.k_dim) + pick(c.k_dim, c.k_dim) + pick(2 * c.k_dim, v_g), quantized = "widen")
        read_weight(b, g.in_z, qkvz, rows = pick(2 * c.k_dim + v_g, v_g), quantized = "widen")
    else:
        # A row gather lowers only over a source, not over a widening's
        # computed rows. Each head's q, k, v and z rows start on a block
        # row, so each run is widened by its block factors in a tensor of
        # its own, and the runs are joined.
        runs = lambda at, width: [widened_rows(b, qkvz, h * stride + at, width) for h in range(c.k_heads)]
        qkv = [r for at, width in [(0, c.k_dim), (c.k_dim, c.k_dim), (2 * c.k_dim, v_g)] for r in runs(at, width)]
        land(b, g.in_qkv, concat(0, qkv))
        land(b, g.in_z, concat(0, runs(2 * c.k_dim + v_g, v_g)))
    ba = n("self_attn.in_proj_ba.weight")
    if b.reads_weights and has(n("self_attn.in_proj_ba.scales")):
        b.read_gathered(g.in_b, ba, ba_pick(0))
        b.read_gathered(g.in_a, ba, ba_pick(per))
    else:
        read_expr(b, g.in_b, ba, lambda: src(ba).gather(0, ba_pick(0)))
        read_expr(b, g.in_a, ba, lambda: src(ba).gather(0, ba_pick(per)))
    conv = n("self_attn.conv1d.weight")
    read_expr(b, g.conv.w, conv, lambda: src(conv).transmute(g.conv.w.shape, stored(conv)))
    read_weight(b, g.dt_bias, n("self_attn.dt_bias"))
    read_weight(b, g.a_log, n("self_attn.A_log"))
    read_weight(b, g.norm, n("self_attn.norm.weight"))
    read_weight(b, g.out_proj, n("self_attn.out_proj.weight"), quantized = "widen")

def read_mla(b, a, n, c):
    read_weight(b, a.q_a_proj, n("self_attn.q_a_proj.weight"), quantized = "widen")
    read_gn(b, a.q_a_norm, n("self_attn.q_a_layernorm"))
    read_weight(b, a.q_b_proj, n("self_attn.q_b_proj.weight"), quantized = "widen")
    read_weight(b, a.kv_a_proj, n("self_attn.kv_a_proj_with_mqa.weight"), quantized = "widen")
    read_gn(b, a.kv_a_norm, n("self_attn.kv_a_layernorm"))
    if has(n("self_attn.embed_q.weight")):
        # mlx_lm splits the latent up-projection in two.
        if not b.reads_weights:
            b.reads_leaf(a.kv_b_proj, [n("self_attn.embed_q.weight"), n("self_attn.unembed_out.weight")])
        else:
            mlx_kv_b(b, c, a.kv_b_proj, n("self_attn."))
    else:
        read_weight(b, a.kv_b_proj, n("self_attn.kv_b_proj.weight"), quantized = "widen")
    read_weight(b, a.gate, n("self_attn.gate_proj.weight"), quantized = "widen")
    read_weight(b, a.o_proj, n("self_attn.o_proj.weight"), quantized = "widen")
    ix = a.indexer
    read_weight(b, ix.q_proj, n("self_attn.indexer.wq_b.weight"), quantized = "widen")
    read_weight(b, ix.k_proj, n("self_attn.indexer.wk.weight"), quantized = "widen")
    read_weight(b, ix.weights_proj, n("self_attn.indexer.weights_proj.weight"), quantized = "widen")
    read_weight(b, ix.k_norm.w, n("self_attn.indexer.k_norm.weight"))

def read_routed(b, f, n, c):
    read_weight(b, f.router, n("mlp.gate.weight"))
    read_weight(b, f.bias, n("mlp.gate.e_score_correction_bias"))
    for w, leaf in [(f.gate, "gate_proj"), (f.up, "up_proj"), (f.down, "down_proj")]:
        names = [n("mlp.experts.{}.{}.weight".format(e, leaf)) for e in range(c.experts)]
        if has(n("mlp.switch_mlp.{}.weight".format(leaf))):
            # mlx_lm's stacked bank.
            read_weight(b, w, n("mlp.switch_mlp.{}.weight".format(leaf)))
        elif not b.reads_weights:
            b.reads_leaf(w, names)
        elif kept(w):
            bank(b, w, [[k] for k in names])
        else:
            land(b, w, concat(0, [dequantized(b, k).transmute([1] + w.shape[1:], raw(dtype.bf16)) for k in names]))
    read_weight(b, f.shared.gate, n("mlp.shared_experts.gate_proj.weight"), quantized = "widen")
    read_weight(b, f.shared.up, n("mlp.shared_experts.up_proj.weight"), quantized = "widen")
    read_weight(b, f.shared.down, n("mlp.shared_experts.down_proj.weight"), quantized = "widen")

def read_hf(b, s, c):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_gn(b, s.final_norm, "model.norm")
    read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read_gn(b, w.attn_norm, n("input_layernorm"))
        read_gn(b, w.post_attn_norm, n("post_self_attn_layernorm"))
        read_gn(b, w.mlp_norm, n("post_attention_layernorm"))
        read_gn(b, w.post_mlp_norm, n("post_feedforward_layernorm"))
        if hasattr(w.mixer, "q_a_proj"):
            read_mla(b, w.mixer, n, c)
        else:
            read_gdn(b, w.mixer, n, c)
        f = w.mlp
        if not hasattr(f, "router"):
            read_weight(b, f.gate, n("mlp.gate_proj.weight"), quantized = "widen")
            read_weight(b, f.up, n("mlp.up_proj.weight"), quantized = "widen")
            read_weight(b, f.down, n("mlp.down_proj.weight"), quantized = "widen")
        else:
            read_routed(b, f, n, c)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.embed_tokens.weight") and has("model.layers.0.input_layernorm.gate_up_projection.weight"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
