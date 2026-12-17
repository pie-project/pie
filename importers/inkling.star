# How a release of Inkling is read onto the program `models/inkling.poem`
# makes. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "flattened", "read_expr", "read_weight")

# How an Inkling checkpoint is laid out: the language model under
# `model.llm.`, its MLPs' gate and up projections interleaved row by row;
# its routed experts bf16 or (NVFP4 releases, past the dense layers)
# ModelOpt's NVFP4, widened to bf16 as they are read.

# An NVFP4 expert bank (ModelOpt's: e2m1 codes two a byte, an e4m3 scale a
# 16 along each row, an f32 scale an expert), its first `count` experts and,
# with `rows`, those rows of each in that order, widened to bf16, one kernel
# op a tensor: the codes times their block scales (exact in bf16), times the
# expert's scale, rounded once.

def nvfp4_widened(b, name, count, rows = None):
    dims = shape(name)
    out_rows = dims[1] if rows == None else len(rows)
    kept = lambda expr: expr if count == dims[0] else expr.slice(0, 0, count)
    cut = lambda expr: kept(expr) if rows == None else kept(expr).gather(1, rows)
    at = name
    F32 = raw(dtype.f32)
    BF16 = raw(dtype.bf16)
    b.push(tensor(at + ".codes", cut(src(name)), raw(dtype.u8), internal = True))
    codes = out(at + ".codes").transmute([count, out_rows, 2 * dims[2]], encoding(dtype.nvfp4))
    b.extend([
        tensor(at + ".scales", cut(src(name + ".scale")).cast(F32), F32, internal = True),
        tensor(at + ".blocked", codes.scale_by(out(at + ".scales")), BF16, internal = True),
        tensor(at + ".gain", kept(src(name + ".scale2")).transmute([count, 1, 1], F32), F32, shape = [count, 1, 1], internal = True),
        tensor(at + ".bf16", out(at + ".blocked").scale_by(out(at + ".gain")), BF16, internal = True),
    ])
    return out(at + ".bf16")

def read_routed(b, f, n, c):
    """A layer's routed experts and their sinks: the miniature's first
    experts, the router's sink rows after the release's every expert, the
    shared experts after the routed ones in each bank."""
    router, gate_bias = n("mlp.gate.weight"), n("mlp.gate.bias")
    shared_w13 = n("mlp.shared_experts.shared_w13_weight")
    shared_w2 = n("mlp.shared_experts.shared_w2_weight")
    w13, w2 = n("mlp.experts.w13_weight"), n("mlp.experts.w2_weight")
    if not b.reads_weights:
        b.reads_leaf(f.router, router)
        b.reads_leaf(f.bias, gate_bias)
        b.reads_leaf(f.scale, n("mlp.gate.global_scale"))
        # NVFP4 routed experts are widened to join the shared ones' bf16.
        yields = dtype.bf16 if has(w13 + ".scale") else None
        b.reads_leaf(f.gate_up, [w13, shared_w13], yields = yields)
        b.reads_leaf(f.down, [w2, shared_w2], yields = yields)
        return
    stored = shape(gate_bias)[0]
    first = lambda expr: expr if c.experts == stored else expr.slice(0, 0, c.experts)
    if c.experts == stored:
        b.read_expr(f.router, src(router))
    else:
        b.read_expr(f.router, concat(0, [src(router).slice(0, 0, c.experts), src(router).slice(0, stored, c.sink)]))
    b.read_expr(f.bias, first(src(gate_bias)))
    b.read(f.scale, n("mlp.gate.global_scale"))
    # A w13's gate rows (its even ones), then its up rows.
    apart = [2 * i for i in range(c.moe_inter)] + [2 * i + 1 for i in range(c.moe_inter)]
    if has(w13 + ".scale"):
        # NVFP4 (the release's routed experts past layer 2): the rows
        # gathered from the stored codes and scales, widened.
        gate_up = nvfp4_widened(b, w13, c.experts, apart)
        down = nvfp4_widened(b, w2, c.experts)
    else:
        gate_up = first(src(w13)).gather(1, apart)
        down = first(src(w2))
    # The routed experts, then the shared ones.
    b.read_expr(f.gate_up, concat(0, [gate_up, src(shared_w13).gather(1, apart)]))
    b.read_expr(f.down, concat(0, [down, src(shared_w2)]))

def read_hf(b, s, c):
    trunk = "model.llm."
    at = lambda leaf: trunk + leaf
    read_weight(b, s.embed, at("embed.weight"))
    read_weight(b, s.embed_norm.w, at("embed_norm.weight"))
    read_weight(b, s.final_norm.w, at("norm.weight"))
    unembed = at("unembed.weight")
    read_expr(b, s.unembed, unembed, lambda: src(unembed).slice(0, 0, c.vocab))
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}layers.{}.{}".format(trunk, l, leaf)
        read_weight(b, w.attn_norm.w, n("attn_norm.weight"))
        read_weight(b, w.mlp_norm.w, n("mlp_norm.weight"))
        read_weight(b, w.q_proj, n("attn.wq_du.weight"))
        read_weight(b, w.k_proj, n("attn.wk_dv.weight"))
        read_weight(b, w.v_proj, n("attn.wv_dv.weight"))
        read_weight(b, w.r_proj, n("attn.wr_du.weight"))
        read_weight(b, w.o_proj, n("attn.wo_ud.weight"))
        read_weight(b, w.q_norm.w, n("attn.q_norm.weight"))
        read_weight(b, w.k_norm.w, n("attn.k_norm.weight"))
        read_weight(b, w.rel_proj, n("attn.rel_logits_proj.proj"))
        for conv_w, leaf in [
            (w.k_conv.w, "attn.k_sconv.weight"),
            (w.v_conv.w, "attn.v_sconv.weight"),
            (w.attn_conv.w, "attn_sconv.weight"),
            (w.mlp_conv.w, "mlp_sconv.weight"),
        ]:
            read_expr(b, conv_w, n(leaf), lambda: flattened(n(leaf), conv_w.shape))
        f = w.mlp
        if l < c.dense_layers:
            w13 = n("mlp.w13_dn.weight")
            read_expr(b, f.gate, w13, lambda: src(w13).stride(0, 0, c.dense_inter, 2))
            read_expr(b, f.up, w13, lambda: src(w13).stride(0, 1, c.dense_inter, 2))
            read_weight(b, f.down, n("mlp.w2_md.weight"))
            read_weight(b, f.scale, n("mlp.global_scale"))
            continue
        read_routed(b, f, n, c)

def checkpoints(b, s, m):
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            # Its relative-bias projection and its short convolutions
            # are its own.
            recognizes = lambda ckpt: has("model.llm.layers.0.attn.wr_du.weight") and has("model.llm.layers.0.mlp_sconv.weight"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
