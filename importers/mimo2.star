# How a release of MiMo-V2.6 is read onto the program `models/mimo2.poem`
# makes: Transformers' names, the routed experts one MXFP4 plane each
# (`.weight` beside `.weight_scale`), the dense projections FP8 beside
# `weight_scale_inv` (kept FP8, a factor a laid row, or read out through
# their block factors), the fused qkv pre-sharded in `c.shards` chunks
# ([Q_0|K_0|V_0|Q_1|...]). Each weight is read under its canonical name, the
# path of its field in the model's state.

FP8 = raw(dtype.e4m3)

def kept(w):
    """Whether `w` keeps the release's FP8 codes, a factor a row."""
    return w.dtype in [dtype.e4m3g128, dtype.e4m3g128a8]

def factor_rows(start, count, chunk):
    """Rows `start .. start + count`' factor rows in a `weight_scale_inv` of
    128-row blocks, counted afresh in each `chunk` rows."""
    return [(r // chunk) * ((chunk + 127) // 128) + (r % chunk) // 128 for r in range(start, start + count)]

def kept_read(b, w, codes, factors, rows):
    """`w` from its laid e4m3 `codes` and the f32 `factors` of its `rows`."""
    b.extend([
        tensor(w.name, codes, encoding(dtype.e4m3)),
        tensor(scales_name(w.name), factors, encoding(dtype.f32), shape = [rows, w.shape[1] // 128]),
    ])

def kept_legs(b, w, names):
    """`w` as its legs `names` stacked on the rows, each row its block's factor."""
    factors = [src(nm[:-len(".weight")] + ".weight_scale_inv").gather(0, factor_rows(0, shape(nm)[0], shape(nm)[0])) for nm in names]
    codes = [src(nm) for nm in names]
    one = len(names) == 1
    kept_read(b, w, codes[0] if one else concat(0, codes), factors[0] if one else concat(0, factors), w.shape[0])

def readable(b, w, name, rows = None, chunks = 0):
    """The tensor `name` (its `rows` = (start, count), if given) at `w`'s
    dtype: an fp8 plane is read out through its block factors on its own
    first, since a join reads whole planes, its rows stored cut into
    `chunks` each scaled apart, if stated."""
    whole = src(name)
    part = whole.slice(0, rows[0], rows[1]) if rows != None else whole
    if stored(name) != FP8:
        return part
    tag = name if rows == None else "{}.{}+{}".format(name, rows[0], rows[1])
    held = "{}.{}".format(w.name, tag)
    b.push(tensor(held, part.cast(encoding(w.dtype), chunks = chunks), encoding(w.dtype), internal = True))
    return out(held)

def read_qkv(b, c, at, name):
    """Each head's rows out of the chunk that holds it, unpadded: the
    attention prologue lays them out."""
    hidden = c.hidden
    kv = c.full_kv_heads if at.sinks == None else c.window_kv_heads
    if c.q_heads % c.shards != 0 or kv % c.shards != 0:
        fail("`{}`: {} query and {} kv heads do not cut into the {} chunks it is stored in".format(name, c.q_heads, kv, c.shards))
    per_q = c.q_heads // c.shards
    per_kv = kv // c.shards
    qk = c.qk_head_dim
    vd = c.v_head_dim
    chunk = per_q * qk + per_kv * (qk + vd)
    held = shape(name)
    if held != [c.shards * chunk, hidden]:
        fail("`{}`: {} chunks of {} heads of queries and {} of keys and values are [{}, {}], and it is stored {}".format(
            name, c.shards, per_q, per_kv, c.shards * chunk, hidden, held))
    starts = []
    for h in range(c.q_heads):
        starts.append(((h // per_q) * chunk + (h % per_q) * qk, qk))
    for g in range(kv):
        starts.append(((g // per_kv) * chunk + per_q * qk + (g % per_kv) * qk, qk))
    for g in range(kv):
        starts.append(((g // per_kv) * chunk + (per_q + per_kv) * qk + (g % per_kv) * vd, vd))
    if kept(at.qkv):
        # Each head as stored; the attention prologue lays it out.
        parts = []
        factors = []
        for start, rows in starts:
            parts.append(src(name).slice(0, start, rows))
            factors += factor_rows(start, rows, chunk)
        scales = src(name[:-len(".weight")] + ".weight_scale_inv").gather(0, factors)
        kept_read(b, at.qkv, concat(0, parts), scales, at.qkv.shape[0])
        return
    parts = [readable(b, at.qkv, name, (start, rows), chunks = c.shards) for start, rows in starts]
    b.push(tensor(at.qkv.name, concat(0, parts), encoding(at.qkv.dtype), shape = at.qkv.shape))

def packed_bank(b, w, stems):
    """A routed bank from MXFP4 legs: each `*.weight` a `[rows, cols/2]` u8
    plane of e2m1 nibble pairs beside a `[rows, cols/32]` u8 e8m0
    `*.weight_scale`, stacked on the leading axis and read as the bank's
    `[experts, ...]` rectangle."""
    if w.dtype not in [dtype.mxfp4, dtype.mxfp4a8]:
        fail("`{}`: MiMo-V2.6's experts are released MXFP4; this deployment reads them as {}".format(w.name, w.dtype))
    rows, cols = w.shape[1], w.shape[2]
    codes = []
    scales = []
    for stem in stems:
        if stored(stem + ".weight") != raw(dtype.u8) or not has(stem + ".weight_scale"):
            fail("`{}`: `{}.weight` is read as MXFP4 codes beside their `{}.weight_scale` exponents".format(w.name, stem, stem))
        codes.append(src(stem + ".weight").transmute([1, rows, cols], encoding(dtype.mxfp4)))
        scales.append(src(stem + ".weight_scale").transmute([1, rows, cols // 32], encoding(dtype.e8m0)))
    b.extend([
        tensor(w.name, concat(0, codes), encoding(dtype.mxfp4)),
        tensor(scales_name(w.name), concat(0, scales), encoding(dtype.e8m0), shape = scales_shape(w), scaling = w),
    ])

def laid(name):
    """The dtype the release's plane `name` is read kept at: FP8 codes laid a
    factor a row (`e4m3g128`), the release's 128-square tiles gathered a row
    each, as the qkv's heads are cut out of its chunks; None for a plane read
    as it is stored."""
    return dtype.e4m3g128 if stored(name) == FP8 else None

def read_release(b, s, c):
    probing = not b.reads_weights
    leaf = lambda w, names: b.reads_leaf(w, names) if probing else b.read(w, names)
    leaf(s.embed, "model.embed_tokens.weight")
    leaf(s.final_norm.w, "model.norm.weight")
    leaf(s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        at = w.attn
        leaf(w.attn_norm.w, n("input_layernorm.weight"))
        leaf(w.mlp_norm.w, n("post_attention_layernorm.weight"))
        # A plane laid anew states the dtype its read yields: noted while
        # probed, checked against what the read lands while read.
        qkv = n("self_attn.qkv_proj.weight")
        if probing or laid(qkv) != None:
            b.reads_leaf(at.qkv, qkv, yields = laid(qkv))
        if not probing:
            read_qkv(b, c, at, qkv)
        leaf(at.o_proj, n("self_attn.o_proj.weight"))
        if at.sinks != None:
            leaf(at.sinks, n("self_attn.attention_sink_bias"))
        f = w.mlp
        if not hasattr(f, "router"):
            legs = [(f.gate, n("mlp.gate_proj.weight")), (f.up, n("mlp.up_proj.weight")), (f.down, n("mlp.down_proj.weight"))]
            for leg, name in legs:
                if probing or laid(name) != None:
                    b.reads_leaf(leg, name, yields = laid(name))
            if probing:
                continue
            if kept(f.gate):
                for leg, name in legs:
                    kept_legs(b, leg, [name])
            else:
                for leg, name in legs[:2]:
                    b.push(tensor(leg.name, readable(b, leg, name), encoding(leg.dtype)))
                b.read(f.down, legs[2][1])
            continue
        leaf(f.router, n("mlp.gate.weight"))
        leaf(f.bias, n("mlp.gate.e_score_correction_bias"))
        expert = lambda e, leg: n("mlp.experts.{}.{}_proj".format(e, leg))
        for bank, leg in [(f.gate, "gate"), (f.up, "up"), (f.down, "down")]:
            stems = [expert(e, leg) for e in range(bank.shape[0])]
            if probing:
                b.reads_leaf(bank, [stem + ".weight" for stem in stems])
            else:
                packed_bank(b, bank, stems)

def v2_flash(b, s):
    """MiMo-V2-Flash, the release before V2.6: recognized, to be refused by
    name once read (probed, it holds the table, so it is told from releases
    of other families)."""
    if not b.reads_weights:
        b.reads_leaf(s.embed, "model.embed_tokens.weight")
        return
    fail("MiMo-V2-Flash is not supported: its release stores q, k and v apart and its experts FP8 in 128-square blocks; the mimo2 entries read MiMo-V2.6's (its qkv fused, its experts MXFP4)")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.layers.0.self_attn.qkv_proj.weight") and not has("model.layers.0.mlp.gate_up_proj.weight"),
            extra = lambda b, s: read_release(b, s, c),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.layers.0.self_attn.q_proj.weight") and has("model.layers.1.self_attn.attention_sink_bias"),
            extra = v2_flash,
        ),
    ]

