# How a release of Inkling 2 is read onto the program `models/inkling2.poem`
# makes, its routed experts widened or packed as the program holds them
# (`m.dims.packed`). Each weight is read under its canonical name, the path
# of its field in the model's state.

load("./lib/codec.star", "exponents", "flattened", "recip")

# Which layers attend in full, and which the loop runs, as the program
# lays them out.
def is_full(c, l):
    return (l + 1) % c.global_every == 0

def is_loop(c, l):
    return c.loop_start <= l and l < c.loop_end

# A packed bank's format, the layer's: NVFP4 before `c.mx_from`, MXFP8
# from it on.
def packed_experts(c, l):
    return dtype.nvfp4 if l < c.mx_from else dtype.mxfp8

# The residual scale of a short conv over a projection's output (the
# attention's or the MLP's): what that projection's weights carry.
def conv_residual_scale(c):
    return 1.0 / sqrt(c.conv_width + 1)

# A bank of experts as bf16, the first `count` of them, times `factor`: NVFP4
# (e2m1 pairs under an e4m3 scale a 16 and an expert's `amax / denominator`)
# or MXFP8 (e4m3 codes under an e8m0 exponent a 32), widened and rounded
# once; with `rows`, its rows in that order, gathered from the stored codes
# and scales.

def experts_widened(reads, name, count, factor, rows = None):
    scaled = lambda expr: expr if factor == 1.0 else expr.scale(factor)
    dims = shape(name)
    # The first `count` experts: the stored axis whole where it holds no more
    # (a slice of a whole axis denotes its operand).
    kept = lambda expr: expr if count == dims[0] else expr.slice(0, 0, count)
    cut = lambda expr: kept(expr) if rows == None else kept(expr).gather(1, rows)
    at = name
    F32 = raw(dtype.f32)
    BF16 = raw(dtype.bf16)
    if has(name + "_amax"):
        cols = 2 * dims[2]
        # A transmute renames a whole tensor: the codes kept land first.
        reads.push(tensor(at + ".codes", cut(src(name)), raw(dtype.u8), internal = True))
        codes = out(at + ".codes").transmute([count, dims[1], cols], encoding(dtype.nvfp4))
        reads.extend([
            tensor(at + ".scales", cut(src(name + "_scale")).cast(F32), F32, internal = True),
            # A code times its e4m3 scale is exact in bf16; the expert's gain
            # then rounds it once.
            tensor(at + ".blocked", codes.scale_by(out(at + ".scales")), BF16, internal = True),
        ])
        den = recip(reads, at + ".denominator", src(name + "_outer_scale_denominator").transmute([1, 1, 1], F32), [1, 1, 1])
        reads.extend([
            tensor(at + ".amax", scaled(kept(src(name + "_amax")).transmute([count, 1, 1], F32)), F32, shape = [count, 1, 1], internal = True),
            tensor(at + ".gain", out(at + ".amax").scale_by(den), F32, shape = [count, 1, 1], internal = True),
        ])
        reads.push(tensor(at + ".bf16", out(at + ".blocked").scale_by(out(at + ".gain")), BF16, internal = True))
    else:
        # One kernel op a tensor (as `mx_widened`): the exponents as e8m0, in
        # f32, times the factor where it is not one; the codes in f32, scaled,
        # rounded once.
        reads.extend([
            tensor(at + ".e8m0", cut(exponents(name)), raw(dtype.e8m0), internal = True),
            tensor(at + ".exps_f32", out(at + ".e8m0").cast(F32), F32, internal = True),
        ])
        exps = at + ".exps_f32"
        if factor != 1.0:
            reads.push(tensor(at + ".exps", out(exps).scale(factor), F32, internal = True))
            exps = at + ".exps"
        reads.extend([
            tensor(at + ".f32", cut(src(name)).cast(F32), F32, internal = True),
            tensor(at + ".scaled", out(at + ".f32").scale_by(out(exps)), F32, internal = True),
            tensor(at + ".bf16", out(at + ".scaled").cast(BF16), BF16, internal = True),
        ])
    return out(at + ".bf16")

# `experts_widened` of mlx_lm's renaming of the same bank (`stem` its
# `.weight`, `.scales` and, NVFP4, `.global_scale`): the release's bytes
# viewed as u32 words, its block scales as raw bytes beside them, and in
# place of the release's `amax` and denominator their quotient times
# `6 * 448` a single f32 an expert.

def mlx_experts_widened(reads, stem, count, factor, rows = None):
    name = stem + ".weight"
    dims = shape(name)
    kept = lambda expr: expr if count == dims[0] else expr.slice(0, 0, count)
    cut = lambda expr: kept(expr) if rows == None else kept(expr).gather(1, rows)
    at = name
    F32 = raw(dtype.f32)
    BF16 = raw(dtype.bf16)
    held = shape(stem + ".scales")
    # The words kept land first, renamed as codes inside the op that scales
    # them: a cast of a renamed checkpoint tensor reads the stored dtype, so
    # nothing here casts one.
    reads.push(tensor(at + ".words", cut(src(name)), raw(dtype.u32), internal = True))
    words = out(at + ".words")
    if has(stem + ".global_scale"):
        codes = words.transmute([count, dims[1], 8 * dims[2]], encoding(dtype.nvfp4))
        gain = kept(src(stem + ".global_scale")).transmute([count, 1, 1], F32).scale(factor / (6.0 * 448.0))
        reads.extend([
            # The block scales land as e4m3 first, so the widen reads them as
            # e4m3 and not as the bytes they are stored as.
            tensor(at + ".e4m3", cut(src(stem + ".scales").transmute(held, raw(dtype.e4m3))), raw(dtype.e4m3), internal = True),
            tensor(at + ".scales", out(at + ".e4m3").cast(F32), F32, internal = True),
            tensor(at + ".blocked", codes.scale_by(out(at + ".scales")), BF16, internal = True),
            tensor(at + ".gain", gain, F32, shape = [count, 1, 1], internal = True),
            tensor(at + ".bf16", out(at + ".blocked").scale_by(out(at + ".gain")), BF16, internal = True),
        ])
    else:
        reads.extend([
            tensor(at + ".e8m0", cut(src(stem + ".scales").transmute(held, raw(dtype.e8m0))), raw(dtype.e8m0), internal = True),
            tensor(at + ".exps_f32", out(at + ".e8m0").cast(F32), F32, internal = True),
        ])
        exps = at + ".exps_f32"
        if factor != 1.0:
            reads.push(tensor(at + ".exps", out(exps).scale(factor), F32, internal = True))
            exps = at + ".exps"
        # The e4m3 codes, each times its block's exponent (and the factor)
        # in f32, rounded once.
        codes = words.transmute([count, dims[1], 4 * dims[2]], encoding(dtype.e4m3tensor))
        reads.push(tensor(at + ".bf16", codes.scale_by(out(exps)), BF16, internal = True))
    return out(at + ".bf16")

# mlx_lm's renaming of a bank (`stem` its `.weight`, `.scales` and, NVFP4,
# `.global_scale`) landed as the packed bank `w`, the first `count` experts,
# its codes and block scales byte for byte; with `rows`, its rows in that
# order. NVFP4: e2m1 codes two a byte under an e4m3 scale a 16 and the
# expert's gain, mlx's `global_scale` over `6 * 448` (the release's `amax`
# over its denominator), landed once a row. MXFP8: e4m3 codes under an e8m0
# exponent a 32. The format is the layer's, so the checkpoint has to store
# that one.
def mlx_experts_packed(reads, w, stem, count, rows = None):
    name = stem + ".weight"
    dims = shape(name)
    kept = lambda expr: expr if count == dims[0] else expr.slice(0, 0, count)
    cut = lambda expr: kept(expr) if rows == None else kept(expr).gather(1, rows)
    F32 = raw(dtype.f32)
    held = shape(stem + ".scales")
    nvfp4 = has(stem + ".global_scale")
    if (w.dtype == dtype.nvfp4) != nvfp4:
        fail("`{}` is declared {}, and the checkpoint stores `{}` as {}".format(w.name, w.dtype, stem, "NVFP4 (it has a `global_scale`)" if nvfp4 else "MXFP8 (it has no `global_scale`)"))
    if stored(name) != raw(dtype.u32) or stored(stem + ".scales") != raw(dtype.u8):
        fail("`{}`: mlx_lm stores a packed bank's codes as u32 words and its scales as bytes, and these are {} and {}".format(stem, stored(name), stored(stem + ".scales")))
    # The codes as the words hold them: eight e2m1 codes or four e4m3 ones a
    # word, the lower first.
    per_word = 8 if nvfp4 else 4
    whole = [dims[0], dims[1], per_word * dims[2]]
    if nvfp4:
        reads.extend([
            tensor(w.name, cut(src(name).transmute(whole, grouped(w))), grouped(w)),
            tensor(scales_name(w.name), cut(src(stem + ".scales").transmute(held, raw(dtype.e4m3))), raw(dtype.e4m3), shape = scales_shape(w), scaling = w),
            # Each row's gain read from its expert's, as the widened bank's is.
            tensor(global_scales_name(w.name), kept(src(stem + ".global_scale")).transmute([count, 1], F32).gather(1, [0] * w.shape[1]).scale(1.0 / (6.0 * 448.0)), F32, shape = [count, w.shape[1]], tensor_scaling = w),
            # The release quantizes no activation and states no input scale;
            # the bank's plane for one holds the unit scale, which nothing
            # here reads (this deployment multiplies activations as they are).
            tensor(input_scales_name(w.name), fill(0.0, [count], F32).bias(1.0), F32, shape = [count]),
        ])
    else:
        reads.extend([
            tensor(w.name, cut(src(name).transmute(whole, raw(dtype.e4m3))), raw(dtype.e4m3), shape = list(w.shape)),
            tensor(scales_name(w.name), cut(src(stem + ".scales").transmute(held, raw(dtype.e8m0))), raw(dtype.e8m0), shape = [count, w.shape[1], w.shape[2] // 32]),
        ])

# How an Inkling 2 checkpoint is laid out: the release's own, the language
# model under `model.llm.`; its experts' gate and up projections
# interleaved row by row, NVFP4 on the first layers and MXFP8 on the last,
# dequantized to bf16 here; its loop's message queries stored as two
# tables. Or mlx_lm's renaming of it (mlx-community's 4-bit release),
# transformers' names under `model.language_model.`, its projections,
# embedding and head 4-bit in 64-wide groups, its experts the release's
# codes as u32 words, its message queries one table a looped layer;
# nothing folded. Each short conv's residual scale is folded into the
# projection its input comes from (a 4-bit one's scales and biases), and
# each attention residual's `1 / sqrt(hidden)` into its query. While the
# reads are probed, each weight notes the tensors it reads.

def read_hf(b, m, c, mlx, packed):
    conv_scale = conv_residual_scale(c)
    own_scale = 1.0 / sqrt(2 * c.conv_width + 1)
    attn_scale = 1.0 / sqrt(c.hidden)
    F32 = raw(dtype.f32)
    BF16 = raw(dtype.bf16)
    probing = not b.reads_weights
    trunk = "model.language_model." if mlx else "model.llm."
    at = lambda leaf: trunk + leaf
    # A name as the release states it, or as mlx_lm renames it.
    pick = lambda native, renamed: renamed if mlx else native

    def note(w, names):
        b.reads_leaf(w, names)

    def read(w, name):
        if probing:
            note(w, name)
        else:
            b.read(w, name)

    def expr(w, names, fn):
        if probing:
            note(w, names)
        else:
            b.read_expr(w, fn())

    # An attention residual's query: stored f32, `1 / sqrt(hidden)` folded
    # in, landed bf16.
    def query(w, name, fn):
        if probing:
            note(w, name)
            return
        b.push(tensor(w.name + ".scaled", fn().scale(attn_scale), F32, shape = [c.hidden], internal = True))
        b.push(tensor(w.name, out(w.name + ".scaled").cast(BF16), BF16, shape = [c.hidden]))

    n_experts = c.experts
    read(m.embed, at(pick("embed.weight", "embed_tokens.weight")))
    read(m.embed_norm.w, at("embed_norm.weight"))
    read(m.final_norm.w, at("norm.weight"))
    out_q = at(pick("attn_res.output_query", "final_input.query"))
    query(m.out_q, out_q, lambda: src(out_q))
    # The blends' unit gain: no checkpoint tensor, ones in the query's shape.
    if not probing:
        b.push(tensor(m.ones.name + ".f32", fill(0.0, [c.hidden], F32).bias(1.0), F32, shape = [c.hidden], internal = True))
        b.push(tensor(m.ones.name, out(m.ones.name + ".f32").cast(BF16), BF16, shape = [c.hidden]))
    unembed = pick(at("unembed.weight"), "lm_head.weight")
    if probing:
        note(m.unembed, unembed)
    else:
        b.read_rows(m.unembed, unembed, 0, c.vocab)
    for l, w in enumerate(m.layers):
        n = lambda leaf: "{}layers.{}.{}".format(trunk, l, leaf)
        attn = lambda native, renamed: n(pick("attn." + native, "self_attn." + renamed))
        full = is_full(c, l)
        a = w.attn

        # The attention residuals' queries, `1 / sqrt(hidden)` folded in.
        if l > 0:
            stored_q = pick(at("attn_res.attn_queries.{}".format(l - 1)), n("attention_input.query"))
            if full:
                for j, q in enumerate(w.attn_q):
                    query(q, stored_q, lambda: src(stored_q).slice(0, j, 1).transmute([c.hidden], F32))
            else:
                query(w.attn_q[0], stored_q, lambda: src(stored_q))
        mlp_q = pick(at("attn_res.mlp_queries.{}".format(l)), n("mlp_input.query"))
        query(w.mlp_q, mlp_q, lambda: src(mlp_q))
        if full:
            for norm, x in zip(w.norms, ["q", "k", "v"]):
                read(norm.w, n(pick("{}_input_norm.weight", "{}_input_layernorm.weight").format(x)))
        else:
            read(w.norms[0].w, n(pick("attn_norm.weight", "input_layernorm.weight")))
        read(w.mlp_norm.w, n(pick("mlp_norm.weight", "post_attention_layernorm.weight")))

        if is_loop(c, l):
            i = l - c.loop_start
            if mlx:
                # One table of the query, key, value and MLP messages'
                # queries a looped layer.
                msgs = at("message_input.query")
                for j in range(4):
                    query(w.msg_q[j], msgs, lambda: src(msgs).slice(0, i, 1).slice(1, j, 1).transmute([c.hidden], F32))
            else:
                q_rows = at("middle_cycle_cross_pass_queries")
                kv_rows = at("middle_cycle_cross_pass_kv_queries")
                for j, (rows, row) in enumerate([(q_rows, 2 * i), (kv_rows, 2 * i), (kv_rows, 2 * i + 1), (q_rows, 2 * i + 1)]):
                    query(w.msg_q[j], rows, lambda: src(rows).slice(0, row, 1).transmute([c.hidden], F32))
            for g, native, renamed in zip(w.gates, ["attn", "k", "v", "mlp"], ["q", "k", "v", "mlp"]):
                if mlx:
                    ctl = lambda x: n("{}_message_gate.{}.weight".format(renamed, {"down": "down_proj", "forget": "forget_gate_proj", "gain": "message_gate_proj"}[x]))
                else:
                    ctl = lambda x: n("controllers.{}.{}_weight".format(native, x))
                down = ctl("down")
                expr(g.down_h, down, lambda: src(down).slice(1, 0, c.hidden))
                expr(g.down_m, down, lambda: src(down).slice(1, c.hidden, c.hidden))
                read(g.forget, ctl("forget"))
                read(g.gain, ctl("gain"))

        # Attention: the convs' residual scales ride on the projections
        # feeding them; a row's own taps run newest last, as the static
        # ones do (stored newest first).
        read(a.q_proj, attn("wq_du.weight", "q_proj.weight"))
        q_scale = attn("q_l2_clip.scale", "q_l2_clip.scale")
        expr(a.q_scale, q_scale, lambda: flattened(q_scale, a.q_scale.shape))
        kv_scale = own_scale if full else conv_scale
        for proj, name in [(a.k_proj, attn("wk_dv.weight", "k_proj.weight")), (a.v_proj, attn("wv_dv.weight", "v_proj.weight"))]:
            if probing:
                note(proj, name)
            else:
                b.read_scaled(proj, name, kv_scale)
        if full:
            w_taps = c.conv_width
            newest_last = []
            for h in range(c.kv_heads):
                newest_last.extend([h * w_taps + w_taps - 1 - j for j in range(w_taps)])
            kv_w = c.kv_heads * c.head_dim
            for taps, conv, x in [(a.k_taps, a.k_conv, "k"), (a.v_taps, a.v_conv, "v")]:
                proj = attn("{}_sconv.weight_proj", "{}_sconv.weight_proj.weight").format(x)
                if probing:
                    note(taps, proj)
                else:
                    b.read_gathered(taps, proj, newest_last)
                static = attn("{}_sconv.static_w", "{}_sconv.static_weight").format(x)
                expr(conv.w, static, lambda: src(static).permute([w_taps, kv_w], [1, 0], stored(static), flip = [1]))
        else:
            for conv, x in [(a.k_conv, "k"), (a.v_conv, "v")]:
                name = attn("{}_sconv.weight", "{}_sconv.conv1d.weight").format(x)
                expr(conv.w, name, lambda: flattened(name, conv.w.shape))
        read(a.r_proj, attn("wr_du.weight", "r_proj.weight"))
        r_scale = attn("rel_l2_clip.scale", "rel_l2_clip.scale")
        expr(a.r_scale, r_scale, lambda: flattened(r_scale, a.r_scale.shape))
        read(a.rel_proj, attn("rel_logits_proj.proj", "rel_logits_proj.proj"))
        read(a.sink_proj, attn("attn_sink_proj.weight", "sink_proj.weight"))
        read(a.gate_proj, attn("gate_attn.weight", "gate_proj.weight"))
        o_proj = attn("wo_ud.weight", "o_proj.weight")
        if probing:
            note(a.o_proj, o_proj)
        else:
            b.read_scaled(a.o_proj, o_proj, conv_scale)
        for conv, native, renamed in [
            (w.attn_conv, "attn_sconv.weight", "post_attention_convolution.conv1d.weight"),
            (w.mlp_conv, "mlp_sconv.weight", "post_mlp_convolution.conv1d.weight"),
        ]:
            name = n(pick(native, renamed))
            expr(conv.w, name, lambda: flattened(name, conv.w.shape))

        # The routed experts, the first `n_experts` of the release's,
        # slicing only a longer axis.
        f = w.mlp
        first = lambda leaf: src(n(leaf)) if n_experts == shape(n(leaf))[0] else src(n(leaf)).slice(0, 0, n_experts)
        expr(f.router, n("mlp.gate.weight"), lambda: first("mlp.gate.weight"))
        bias = pick("mlp.gate.bias", "mlp.gate.e_score_correction_bias")
        expr(f.bias, n(bias), lambda: first(bias))
        stems = [n("mlp.experts.gate_up_proj"), n("mlp.experts.down_proj")] if mlx else [n("mlp.experts.w13_weight"), n("mlp.experts.w2_weight")]
        if packed and not mlx:
            fail("`{}`: packed experts are read from mlx_lm's renaming of the release (its codes as words, its NVFP4 gain an expert as `global_scale`), and this checkpoint is the release's own".format(f.gate_up.name))
        if probing:
            # Kept packed, in the layer's format; else, whatever codes the
            # release keeps them in, widened.
            held = packed_experts(c, l) if packed else dtype.bf16
            b.reads_leaf(f.gate_up, stems[0], yields = held)
            b.reads_leaf(f.down, stems[1], yields = held)
            continue
        # Gate and up are stored interleaved row by row: the even rows
        # first, then the odd.
        apart = [2 * i for i in range(c.moe_inter)] + [2 * i + 1 for i in range(c.moe_inter)]
        if packed:
            mlx_experts_packed(b, f.gate_up, stems[0], n_experts, apart)
            mlx_experts_packed(b, f.down, stems[1], n_experts)
            continue
        widened = mlx_experts_widened if mlx else experts_widened
        gate_up = widened(b, stems[0], n_experts, 1.0, apart)
        down = widened(b, stems[1], n_experts, conv_scale)
        b.push(tensor(f.gate_up.name, gate_up, BF16))
        b.push(tensor(f.down.name, down, BF16))

def checkpoints(b, s, m):
    c = m.dims
    packed = c.packed
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            # Its relative-bias projection and its loop's message
            # queries are its own.
            recognizes = lambda ckpt: has("model.llm.layers.0.attn.wr_du.weight") and has("model.llm.middle_cycle_cross_pass_queries"),
            extra = lambda b, s: read_hf(b, s, c, False, packed),
        ),
        # mlx_lm's renaming, by its quantized embedding and its message
        # queries' table.
        checkpoint(
            "mlx",
            recognizes = lambda ckpt: has("model.language_model.embed_tokens.scales") and has("model.language_model.message_input.query"),
            extra = lambda b, s: read_hf(b, s, c, True, packed),
        ),
    ]
