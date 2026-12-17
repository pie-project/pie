# How a release of DeepSeek-V4 (V4-Flash, V4-Pro, V4.1-Flash and the small
# V4 base) is read onto the program `models/deepseek4.poem` makes:
# DeepSeek's release (`embed.weight`, per-expert `w1`/`w2`/`w3`, MXFP4 codes
# beside `.scale` exponents), MLX's stacked conversion, or an artifact a
# draft head is overlaid onto (`pie model import --aux`, its planes under
# `aux.`); the base from transformers' deepseek-v3 names. A GGUF is refused
# by name. Each weight is read under its canonical name, the path of its
# field in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor", landed = "land")

# How a DeepSeek-V4 checkpoint is read. V4.1-Flash: its per-expert release
# layout, MLX's stacked one, or an artifact DSpark's head is overlaid onto.
# V4-Flash and V4-Pro: the release layout (dense planes bf16, or fp8 beside
# `.scale` exponents), MLX's, or an artifact its MTP head is overlaid onto.
# A draft head's weights (a part's) are read where the checkpoint holds
# them, and the part cut where it holds none.

AFFINE = [dtype.u4g64, dtype.u8g64, dtype.u4g32, dtype.u2g32, dtype.u2g64, dtype.u2g128]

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

def mxfp4_bank(b, w, parts):
    """A routed bank `[experts, rows, cols]` from one plane per expert, at
    whatever representation the file stores them: bf16 rows are stacked,
    MLX affine trios by the affine reader, and MXFP4 codes (`w.weight` nibble
    pairs beside `w.scale` e8m0 exponents) with their exponents, kept or,
    where the bank holds another dtype, each code widened by its exponent."""
    rows, cols = w.shape[1], w.shape[2]
    stem_of = lambda part: part[:-len(".weight")] if part.endswith(".weight") else part
    if w.dtype == dtype.mxfp4:
        codes = []
        scales = []
        for part in parts:
            stem = part[:-len(".weight")] if part.endswith(".weight") else part
            scale = stem + ".scale"
            if not has(scale):
                fail("`{}`: `{}` is read as MXFP4 codes, whose exponents are stored beside it as `{}`, and the checkpoint holds none".format(w.name, part, scale))
            codes.append(src(part).transmute([1, rows, cols], encoding(dtype.mxfp4)))
            scales.append(src(scale).transmute([1, rows, cols // 32], encoding(dtype.e8m0)))
        b.extend([
            tensor(w.name, concat(0, codes), encoding(dtype.mxfp4)),
            tensor(scales_name(w.name), concat(0, scales), encoding(dtype.e8m0), shape = scales_shape(w), scaling = w),
        ])
    elif w.dtype in AFFINE:
        b.read_stack(w, [[part] for part in parts])
    elif has(stem_of(parts[0]) + ".scale") and stored(parts[0]) in [raw(dtype.i8), raw(dtype.u8)]:
        landed(b, w, concat(0, [mxfp4_widened(b, part, stem_of(part) + ".scale").transmute([1, rows, cols], raw(dtype.bf16)) for part in parts]))
    else:
        b.read_expr(w, concat(0, [src(part).transmute([1, rows, cols], encoding(w.dtype)) for part in parts]))

def reader(b, part = None):
    """`b`'s reads of a weight, of the part `part` where one is given: noted,
    not read, while the reads are probed; skipped where the part is cut."""

    def probed(w, names, prefix = False):
        b.reads_leaf(w, names)
        if part != None:
            b.reads_part(part, names, prefix = prefix)

    def cut(w):
        return w == None and part != None

    def read(w, name):
        read_tensor(b, w, name, part = part)

    def widened(w, name):
        # `w` as `b.read` lands it, held at bf16 where the checkpoint is
        # served as stored: no grouped product reads a release's block FP8.
        if b.reads_weights:
            read(w, name)
            return
        b.reads_leaf(w, name, yields = dtype.bf16)
        if part != None:
            b.reads_part(part, name)

    def read_over(w, name, fn):
        if not b.reads_weights:
            probed(w, name)
        elif not cut(w):
            b.read_over(w, name, fn)

    def bank(w, names):
        if not b.reads_weights:
            probed(w, names, prefix = True)
        elif not cut(w):
            mxfp4_bank(b, w, names)

    def concat_rows(w, names):
        if not b.reads_weights:
            probed(w, names)
        elif not cut(w):
            b.read_concat(w, names)

    def expr(w, names, value):
        read_expr(b, w, names, value, part = part)

    return struct(read = read, widened = widened, read_over = read_over, bank = bank, concat_rows = concat_rows, expr = expr)

def owned(b):
    """Reads of the planes an artifact already holds: each weight as the
    artifact lays it, whatever the release named it; nothing while probed."""
    legs = {}

    def own(w, name = None, over = None):
        if not b.reads_weights:
            return
        # The join a weight is a leg of, if any.
        j = joined(w.name)
        if j == None:
            b.read_own(w)
            return
        # A joined weight's legs are held once, as the join.
        legs[w.name] = w
        if all([leg in legs for leg in j.legs]):
            b.read_own(join([legs[leg] for leg in j.legs], j.name, axis = j.axis))

    return struct(read = own, widened = own, read_over = own, bank = lambda w, names: own(w))

# V4-Flash and V4-Pro.

def mlx_reads(s, streams):
    """The weights of `s` by their MLX names, a draft head's under `aux.`: each
    `(weight, names, axis, part)`."""
    one = lambda w, name, part = None: struct(weight = w, names = [name], axis = None, part = part)

    def layer_reads(w, n, reads, part = None):
        for mix, tag in [(w.attn_mix, "attn_hc"), (w.mlp_mix, "ffn_hc")]:
            reads.append(one(mix.scale, n(tag + ".scale"), part))
            reads.append(one(mix.base, n(tag + ".base"), part))
            if mix.dynamic != None:
                reads.append(one(mix.dynamic, n(tag + ".fn"), part))
        if w.attn_norm != None:
            reads.append(one(w.attn_norm.w, n("attn_norm.weight"), part))
        if w.mlp_norm != None:
            reads.append(one(w.mlp_norm.w, n("ffn_norm.weight"), part))
        at = w.attn
        for leaf, name in [
            (at.q_down, "attn.wq_a.weight"),
            (at.q_norm.w, "attn.q_norm.weight"),
            (at.q_up, "attn.wq_b.weight"),
            (at.kv_down, "attn.wkv.weight"),
            (at.kv_norm.w, "attn.kv_norm.weight"),
            (at.o_down, "attn.wo_a.weight"),
            (at.o_up, "attn.wo_b.weight"),
            (at.sink, "attn.attn_sink"),
        ]:
            reads.append(one(leaf, n(name), part))
        if at.pool != None and at.pool.compressor != None:
            comp = at.pool.compressor
            reads.append(one(comp.wkv, n("attn.compressor.wkv.weight"), part))
            if comp.wgate != None:
                reads.append(one(comp.wgate, n("attn.compressor.wgate.weight"), part))
            if comp.ape != None:
                reads.append(one(comp.ape, n("attn.compressor.ape"), part))
            reads.append(one(comp.norm.w, n("attn.compressor.norm.weight"), part))
        ix = at.indexer
        if ix != None:
            reads.append(one(ix.wq_b, n("attn.indexer.wq_b.weight"), part))
            reads.append(one(ix.weights_proj, n("attn.indexer.weights_proj.weight"), part))
            if ix.compressor != None:
                comp = ix.compressor
                reads.append(one(comp.wkv, n("attn.indexer.compressor.wkv.weight"), part))
                if comp.wgate != None:
                    reads.append(one(comp.wgate, n("attn.indexer.compressor.wgate.weight"), part))
                if comp.ape != None:
                    reads.append(one(comp.ape, n("attn.indexer.compressor.ape"), part))
                reads.append(one(comp.norm.w, n("attn.indexer.compressor.norm.weight"), part))
        f = w.mlp
        reads.append(one(f.router, n("ffn.gate.weight"), part))
        if f.tid2eid != None:
            reads.append(one(f.tid2eid, n("ffn.gate.tid2eid"), part))
        else:
            reads.append(one(f.bias, n("ffn.gate.e_score_correction_bias"), part))
        reads.append(one(f.gate_up.gate, n("ffn.switch_mlp.gate_proj.weight"), part))
        reads.append(one(f.gate_up.up, n("ffn.switch_mlp.up_proj.weight"), part))
        reads.append(one(f.down, n("ffn.switch_mlp.down_proj.weight"), part))
        reads.append(one(f.shared.gate, n("ffn.shared_experts.gate_proj.weight"), part))
        reads.append(one(f.shared.up, n("ffn.shared_experts.up_proj.weight"), part))
        reads.append(one(f.shared.down, n("ffn.shared_experts.down_proj.weight"), part))

    reads = [one(s.embed, "model.embed_tokens.weight")]
    reads.append(one(s.head, "lm_head.weight"))
    reads.append(one(s.final_norm.w, "model.norm.weight"))
    reads.append(one(s.hc_head.base, "model.hc_head.base"))
    reads.append(one(s.hc_head.dynamic, "model.hc_head.fn"))
    reads.append(one(s.hc_head.scale, "model.hc_head.scale"))
    for l, w in enumerate(s.layers):
        layer_reads(w, lambda tail: "model.layers.{}.{}".format(l, tail), reads)
    mtp = s.mtp
    if mtp != None:
        reads.append(one(mtp.enorm.w, "aux.enorm.weight", "mtp"))
        reads.append(one(mtp.hnorm.w, "aux.hnorm.weight", "mtp"))
        reads.append(one(mtp.e_proj, "aux.e_proj.weight", "mtp"))
        reads.append(struct(weight = mtp.h_proj, names = ["aux.h_proj.weight"] * streams, axis = 0, part = "mtp"))
        layer_reads(mtp.block, lambda tail: "aux.decoder." + tail, reads, "mtp")
        reads.append(one(mtp.hc_head.base, "aux.hc_head.base", "mtp"))
        reads.append(one(mtp.hc_head.dynamic, "aux.hc_head.fn", "mtp"))
        reads.append(one(mtp.hc_head.scale, "aux.hc_head.scale", "mtp"))
        reads.append(one(mtp.norm.w, "aux.norm.weight", "mtp"))
    return reads

def land(b, r, hidden):
    """The MLX read `r` landed: one tensor as stored, several joined."""
    rd = reader(b, r.part)
    w = r.weight
    if r.axis == None:
        rd.read(w, r.names[0])
    elif w != None and w.dtype in AFFINE:
        rd.concat_rows(w, r.names)
    else:
        rd.expr(w, r.names[0], lambda: concat(r.axis, [
            src(name).transmute([-1, -1, hidden], encoding(w.dtype)) if len(w.shape) == 3 else src(name)
            for name in r.names
        ]))

def flash_mlx(b, s):
    for r in mlx_reads(s, flash_streams(s)):
        land(b, r, flash_hidden(s))

def flash_streams(s):
    return s.hc_head.base.shape[0]

def flash_hidden(s):
    return s.embed.shape[1]

def own_with_aux(b, s):
    """An artifact the release's MTP head is overlaid onto: its trunk the
    artifact's own planes, the head read from its `aux.` overlay."""
    for r in mlx_reads(s, flash_streams(s)):
        if r.part != None:
            land(b, r, flash_hidden(s))
        elif b.reads_weights:
            b.read_own(r.weight)

def compressor_reads(rd, comp, at):
    rd.read(comp.wkv, at + ".wkv.weight")
    if comp.wgate != None:
        rd.read(comp.wgate, at + ".wgate.weight")
    if comp.ape != None:
        rd.read(comp.ape, at + ".ape")
    rd.read(comp.norm.w, at + ".norm.weight")

def head_reads(rd, h, at):
    rd.read(h.base, at + "hc_head_base")
    rd.read(h.dynamic, at + "hc_head_fn")
    rd.read(h.scale, at + "hc_head_scale")

def release_layer(rd, w, at):
    n = lambda tail: at + tail
    for mix, tag in [(w.attn_mix, "attn"), (w.mlp_mix, "ffn")]:
        rd.read(mix.scale, n("hc_{}_scale".format(tag)))
        rd.read(mix.base, n("hc_{}_base".format(tag)))
        if mix.dynamic != None:
            rd.read(mix.dynamic, n("hc_{}_fn".format(tag)))
    if w.attn_norm != None:
        rd.read(w.attn_norm.w, n("attn_norm.weight"))
    if w.mlp_norm != None:
        rd.read(w.mlp_norm.w, n("ffn_norm.weight"))
    a = w.attn
    rd.read(a.q_down, n("attn.wq_a.weight"))
    rd.read(a.q_norm.w, n("attn.q_norm.weight"))
    rd.read(a.q_up, n("attn.wq_b.weight"))
    rd.read(a.kv_down, n("attn.wkv.weight"))
    rd.read(a.kv_norm.w, n("attn.kv_norm.weight"))
    rd.widened(a.o_down, n("attn.wo_a.weight"))
    rd.read(a.o_up, n("attn.wo_b.weight"))
    rd.read(a.sink, n("attn.attn_sink"))
    if a.pool != None and a.pool.compressor != None:
        compressor_reads(rd, a.pool.compressor, n("attn.compressor"))
    ix = a.indexer
    if ix != None:
        rd.read(ix.wq_b, n("attn.indexer.wq_b.weight"))
        rd.read(ix.weights_proj, n("attn.indexer.weights_proj.weight"))
        if ix.compressor != None:
            compressor_reads(rd, ix.compressor, n("attn.indexer.compressor"))
    f = w.mlp
    rd.read(f.router, n("ffn.gate.weight"))
    if f.tid2eid != None:
        rd.read(f.tid2eid, n("ffn.gate.tid2eid"))
    else:
        rd.read(f.bias, n("ffn.gate.bias"))
    num_experts = f.down.shape[0]
    expert = lambda e, leg: n("ffn.experts.{}.{}.weight".format(e, leg))
    rd.bank(f.gate_up.gate, [expert(e, "w1") for e in range(num_experts)])
    rd.bank(f.gate_up.up, [expert(e, "w3") for e in range(num_experts)])
    rd.bank(f.down, [expert(e, "w2") for e in range(num_experts)])
    rd.read(f.shared.gate, n("ffn.shared_experts.w1.weight"))
    rd.read(f.shared.up, n("ffn.shared_experts.w3.weight"))
    rd.read(f.shared.down, n("ffn.shared_experts.w2.weight"))

def release(b, s):
    rd = reader(b)
    rd.read(s.embed, "embed.weight")
    rd.read(s.head, "head.weight")
    rd.read(s.final_norm.w, "norm.weight")
    head_reads(rd, s.hc_head, "")
    for l, w in enumerate(s.layers):
        release_layer(rd, w, "layers.{}.".format(l))
    mtp = s.mtp
    if mtp != None:
        hd = reader(b, "mtp")
        hd.read(mtp.enorm.w, "mtp.0.enorm.weight")
        hd.read(mtp.hnorm.w, "mtp.0.hnorm.weight")
        hd.read(mtp.e_proj, "mtp.0.e_proj.weight")
        # one projection the hyper-connection streams share, read once a stream
        hd.expr(mtp.h_proj, "mtp.0.h_proj.weight", lambda: concat(0, [src("mtp.0.h_proj.weight")] * flash_streams(s)))
        release_layer(hd, mtp.block, "mtp.0.")
        head_reads(hd, mtp.hc_head, "mtp.0.")
        hd.read(mtp.norm.w, "mtp.0.norm.weight")

def unsupported_gguf():
    """llama.cpp's GGUF of V4 or V4.1: recognized, to be refused by name."""
    return checkpoint(
        "gguf",
        recognizes = lambda ckpt: text_attribute("general.architecture") in ["deepseek4", "deepseek41"],
        extra = lambda b, s: fail("DeepSeek-V4's GGUF format is not supported; import it from the safetensors release"),
    )

def flash_checkpoints(b, s):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        # Its hyper-connections, whose head V4.1 drops: ESM-C's table is
        # `embed.weight` too.
        checkpoint("hf", recognizes = lambda ckpt: has("layers.0.hc_attn_base") and has("hc_head_base"), extra = release),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("aux.e_proj.weight") and not has("embed.weight") and not has("model.embed_tokens.weight"),
            extra = own_with_aux,
        ),
        checkpoint("mlx", recognizes = lambda ckpt: has("model.hc_head.base"), extra = flash_mlx),
        unsupported_gguf(),
    ]

# V4.1-Flash.

def v41_block(rd, w, n, mlx):
    at = w.attn
    for mix, tag in [(w.attn_mix, "attn"), (w.mlp_mix, "ffn")]:
        name = lambda plane: n("{}_hc.{}".format(tag, plane)) if mlx else n("hc_{}_{}".format(tag, plane))
        rd.read(mix.scale, name("scale"))
        rd.read(mix.base, name("base"))
        if mix.dynamic != None:
            rd.read(mix.dynamic, name("fn"))
    if w.attn_norm != None:
        rd.read(w.attn_norm.w, n("attn_norm.weight"))
    if w.mlp_norm != None:
        rd.read(w.mlp_norm.w, n("ffn_norm.weight"))

    rd.read(at.q_down, n("attn.wq_a.weight"))
    rd.read(at.q_norm.w, n("attn.q_norm.weight"))
    rd.read(at.q_up, n("attn.wq_b.weight"))
    rd.read(at.kv_down, n("attn.wkv.weight"))
    rd.read(at.kv_norm.w, n("attn.kv_norm.weight"))
    (rd.read if mlx else rd.widened)(at.o_down, n("attn.wo_a.weight"))
    rd.read(at.o_up, n("attn.wo_b.weight"))
    rd.read(at.sink, n("attn.attn_sink"))

    if at.pool != None and at.pool.compressor != None:
        comp = at.pool.compressor
        rd.read(comp.wkv, n("attn.compressor.wkv.weight"))
        if comp.wgate != None:
            rd.read(comp.wgate, n("attn.compressor.wgate.weight"))
        rd.read(comp.norm.w, n("attn.compressor.norm.weight"))
    ix = at.indexer
    if ix != None:
        rd.read(ix.wq_b, n("attn.indexer.wq_b.weight"))
        rd.read(ix.weights_proj, n("attn.indexer.weights_proj.weight"))
        if ix.wk != None:
            rd.read(ix.wk, n("attn.indexer.wk.weight"))
            rd.read(ix.k_norm.w, n("attn.indexer.k_norm.weight"))

    f = w.mlp
    rd.read(f.router, n("ffn.gate.weight"))
    rd.read(f.bias, n("ffn.gate.e_score_correction_bias" if mlx else "ffn.gate.bias"))
    num_experts = f.down.shape[0]
    expert = lambda e, leg: n("ffn.experts.{}.{}.weight".format(e, leg))
    if mlx:
        rd.read(f.gate_up.gate, n("ffn.switch_mlp.gate_proj.weight"))
        rd.read(f.gate_up.up, n("ffn.switch_mlp.up_proj.weight"))
        rd.read(f.down, n("ffn.switch_mlp.down_proj.weight"))
    else:
        rd.bank(f.gate_up.gate, [expert(e, "w1") for e in range(num_experts)])
        rd.bank(f.gate_up.up, [expert(e, "w3") for e in range(num_experts)])
        rd.bank(f.down, [expert(e, "w2") for e in range(num_experts)])
    rd.read(f.shared.gate, n("ffn.shared_experts.gate_proj.weight" if mlx else "ffn.shared_experts.w1.weight"))
    rd.read(f.shared.up, n("ffn.shared_experts.up_proj.weight" if mlx else "ffn.shared_experts.w3.weight"))
    rd.read(f.shared.down, n("ffn.shared_experts.down_proj.weight" if mlx else "ffn.shared_experts.w2.weight"))

    if w.engram != None:
        e = w.engram
        rd.read(e.table, n("engram.embed.weight"))
        rd.read(e.wkv, n("engram.wkv.weight"))
        # The gate's normalisations carry `weight + 1`.
        rd.read_over(e.q_weight, n("engram.q_weight"), lambda x: x.bias(-1.0))
        rd.read_over(e.k_weight, n("engram.k_weight"), lambda x: x.bias(-1.0))

def read_v41(b, s, mlx, onto = False):
    # Onto an artifact, the trunk is the artifact's own and only the head
    # is read (from its overlay).
    rd = owned(b) if onto else reader(b)
    rd.read(s.embed, "model.embed_tokens.weight" if mlx else "embed.weight")
    rd.read(s.head, "lm_head.weight" if mlx else "head.weight")
    rd.read(s.final_norm.w, "model.norm.weight" if mlx else "norm.weight")
    if s.token_map != None:
        if b.reads_weights and not onto and not has("engram.token_map"):
            fail(
                "this checkpoint carries no `engram.token_map`, and the release publishes none: the table its Engram layers hash tokens by, each token's id to the id its normalized text shares with tokens that read alike. " +
                "The release's own `inference/engram.py` defines it (`build_compressed_token_map` over its tokenizer). " +
                "Write it as the tensor `engram.token_map`, int64 of shape [{}], one id a token, in a .safetensors file of its own in the checkpoint's directory (as `engram_token_map.safetensors`), and import again".format(s.token_map.shape[0]),
            )
        rd.read(s.token_map, "engram.token_map")

    for l, w in enumerate(s.layers):
        v41_block(rd, w, lambda tail: ("model.layers.{}.{}" if mlx else "layers.{}.{}").format(l, tail), mlx)

    # DSpark's head, read from DeepSeek's release only: in the release
    # itself, or overlaid onto an artifact (`--aux`, its planes under `aux.`).
    ds = s.dspark
    if ds != None and not mlx:
        mtp = "aux.mtp" if onto or (not has("mtp.0.main_proj.weight") and has("aux.mtp.0.main_proj.weight")) else "mtp"
        hd = reader(b, "dspark")
        hd.read(ds.main_proj, mtp + ".0.main_proj.weight")
        hd.read(ds.main_norm.w, mtp + ".0.main_norm.weight")
        for st_idx, w in enumerate(ds.stages):
            v41_block(hd, w, lambda name: "{}.{}.{}".format(mtp, st_idx, name), False)
        last = len(ds.stages) - 1
        hd.read(ds.norm.w, "{}.{}.norm.weight".format(mtp, last))
        hd.read(ds.markov_embed, "{}.{}.markov_head.embed.weight".format(mtp, last))
        hd.read(ds.markov_head, "{}.{}.markov_head.head.weight".format(mtp, last))

def v41_checkpoints(b, s):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        # Its hyper-connections, without V4's head of them: ESM-C's table is
        # `embed.weight` too.
        checkpoint("hf", recognizes = lambda ckpt: has("layers.0.hc_attn_base") and not has("hc_head_base"), extra = lambda b, s: read_v41(b, s, False)),
        checkpoint(
            "mlx",
            recognizes = lambda ckpt: has("model.layers.0.ffn.switch_mlp.gate_proj.weight"),
            extra = lambda b, s: read_v41(b, s, True),
        ),
        # An artifact with DSpark's head overlaid (`pie model import --aux`).
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("aux.mtp.0.main_proj.weight") and not has("embed.weight"),
            extra = lambda b, s: read_v41(b, s, False, onto = True),
        ),
        unsupported_gguf(),
    ]

# The small V4 base: transformers' deepseek-v3 names.

def stacked(w, names):
    """The bank `w` as its experts' planes `names`, each a row of it."""
    return lambda: concat(0, [src(name).transmute([1, w.shape[1], w.shape[2]], encoding(w.dtype)) for name in names])

def huggingface(b, s):
    rd = reader(b)
    rd.read(s.embed, "model.embed_tokens.weight")
    rd.read(s.final_norm.w, "model.norm.weight")
    for l, w in enumerate(s.layers):
        n = lambda tail: "model.layers.{}.{}".format(l, tail)
        at = w.attn
        rd.read(w.attn_mix.scale, n("hc_attn_scale"))
        rd.read(w.attn_mix.base, n("hc_attn_base"))
        rd.read(w.mlp_mix.scale, n("hc_mlp_scale"))
        rd.read(w.mlp_mix.base, n("hc_mlp_base"))
        rd.read(at.q_down, n("self_attn.q_a_proj.weight"))
        rd.read(at.q_norm.w, n("self_attn.q_a_layernorm.weight"))
        rd.read(at.q_up, n("self_attn.q_b_proj.weight"))
        rd.read(at.kv_down, n("self_attn.kv_a_proj_with_mqa.weight"))
        rd.read(at.kv_norm.w, n("self_attn.kv_a_layernorm.weight"))
        rd.read(at.o_down, n("self_attn.o_a_proj.weight"))
        rd.read(at.o_up, n("self_attn.o_b_proj.weight"))
        rd.read(at.sink, n("self_attn.sinks"))
        f = w.mlp
        if not hasattr(f, "router"):
            rd.read(f.gate, n("mlp.gate_proj.weight"))
            rd.read(f.up, n("mlp.up_proj.weight"))
            rd.read(f.down, n("mlp.down_proj.weight"))
            continue
        num_experts = f.down.shape[0]
        rd.read(f.router, n("mlp.gate.weight"))
        rd.read(f.bias, n("mlp.gate.e_score_correction_bias"))
        for leg, half in [(f.gate, "gate_proj"), (f.up, "up_proj"), (f.down, "down_proj")]:
            names = [n("mlp.experts.{}.{}.weight".format(e, half)) for e in range(num_experts)]
            rd.expr(leg, names, stacked(leg, names))

def base_checkpoints(b, s):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.embed_tokens.weight") and has("model.layers.0.hc_attn_base"),
            extra = huggingface,
        ),
        unsupported_gguf(),
    ]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions, `m.dims.variant` which of the family's)."""
    variant = m.dims.variant
    if variant == "v4_base":
        return base_checkpoints(b, s)
    if variant == "v41":
        return v41_checkpoints(b, s)
    return flash_checkpoints(b, s)
