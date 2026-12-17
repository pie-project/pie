# What an importer reads a release with: the codecs by which a release's
# quantized weights land as the weights a program declares, thin readers
# over them (`read_*`) that note what each weight reads while the mapping is
# probed, and the reshapes a format's tensors need.
#
# The codecs: a weight's legs (`weight`) or a bank's experts' legs (`bank`)
# are read as the checkpoint stores them: a release's block FP8 (e4m3 codes
# beside 128-square block factors, `*.weight_scale_inv` or
# compressed-tensors' `.weight_scale`, or modelopt's one `.weight_scale`),
# compressed-tensors' per-channel FP8 (one `.weight_scale` a row), MXFP8
# (e4m3 codes beside an e8m0 exponent a 1x32 block) and modelopt's NVFP4
# (e2m1 pairs, e4m3 scales a 16, a tensor scale and an input scale). A weight
# read plainly is read as stored; a quantized leg of it is refused, left to
# the import's own read or dequantized to bf16 first, as the mapping says
# (`quantized`).

E4M3 = raw(dtype.e4m3)

E8M0 = raw(dtype.e8m0)

F32 = raw(dtype.f32)

BF16 = raw(dtype.bf16)

TILE = [dtype.e4m3tile128, dtype.e4m3tile128a8]

CHANNEL = [dtype.e4m3g128, dtype.e4m3g128a8]

MX = [dtype.mxfp8, dtype.mxfp8a8g32]

# Block FP8.

def fp8_proj(w):
    """Whether the projection `w` keeps the release's own FP8."""
    return w != None and w.dtype in [dtype.e4m3tile128, dtype.e4m3tile128a8]

def block_factors(reads, name):
    """The block factors `name`, read as f32: as stored, or, stored bf16 (as
    Qwen's FP8 releases store them), widened exactly into an f32 tensor of
    their own, which the join reads."""
    if stored(name) == raw(dtype.f32):
        return src(name)
    reads.push(tensor(name + ".f32", src(name).cast(raw(dtype.f32)), raw(dtype.f32), internal = True))
    return out(name + ".f32")

def factors_name(name):
    """Where the 128-square block factors of the FP8 codes `name` are stored:
    `*.weight_scale_inv`, or compressed-tensors' `*.weight_scale` where it
    holds one factor a block."""
    stem = name[:-len(".weight")]
    scale = stem + ".weight_scale"
    if not has(stem + ".weight_scale_inv") and has(scale) and stored(scale) in [BF16, F32]:
        blocks = [(n + 127) // 128 for n in shape(name)]
        if len(blocks) == 2 and shape(scale) == blocks and blocks[0] * blocks[1] > 1:
            return scale
    return stem + ".weight_scale_inv"

def fp8_read(reads, w, names):
    """The projection `w` as the release stores it: its legs' e4m3 codes
    joined along the rows, and their f32 block factors joined likewise, byte
    for byte."""
    rows, cols = w.shape[0], w.shape[1]
    codes = [src(name) for name in names]
    factors = []
    for name in names:
        factor = factors_name(name)
        if modelopt_fp8(name):
            # modelopt's one scale a projection, every 128-square block's
            # factor: the codes are read as they are.
            leg_rows = shape(name)[0]
            if leg_rows % 128 != 0 or cols % 128 != 0:
                fail("`{}`: `{}` is {} and its one scale lands as 128-square block factors only on whole blocks".format(w.name, name, shape(name)))
            one = src(name[:-len(".weight")] + ".weight_scale").transmute([1, 1], raw(dtype.f32))
            factors.append(one.gather(1, [0] * (cols // 128)).gather(0, [0] * (leg_rows // 128)))
            continue
        if not has(factor):
            fail("`{}`: `{}` holds FP8 codes whose block factors are stored beside it as `{}`, and the checkpoint holds none".format(w.name, name, factor))
        factors.append(block_factors(reads, factor))
    counted = [(rows + 127) // 128, (cols + 127) // 128]
    reads.extend([
        tensor(w.name, codes[0] if len(codes) == 1 else concat(0, codes), encoding(dtype.e4m3), shape = w.shape),
        tensor(scales_name(w.name), factors[0] if len(factors) == 1 else concat(0, factors), encoding(dtype.f32), shape = counted),
    ])

def fp8_rows(reads, w, names, rows):
    """The projection `w` as the release stores the one leg `names`, its
    rows gathered in the order `rows` lists them: the codes row for row, the
    block factors a block row for every 128 rows, which `rows` keeps whole."""
    if len(names) != 1:
        fail("`{}`: a row gather reads one leg, not {}".format(w.name, names))
    name = names[0]
    blocks = []
    for at in range(0, len(rows), 128):
        run = rows[at:at + 128]
        if len(run) != 128 or run[0] % 128 != 0 or run != list(range(run[0], run[0] + 128)):
            fail("`{}`: its rows gather `{}` within its 128-square blocks, which the block factors cannot follow".format(w.name, name))
        blocks.append(run[0] // 128)
    scale = factors_name(name)
    factors = src(scale).gather(0, blocks)
    if stored(scale) != raw(dtype.f32):
        reads.push(tensor(scale + ".f32", factors.cast(raw(dtype.f32)), raw(dtype.f32), internal = True))
        factors = out(scale + ".f32")
    n, k = w.shape[0], w.shape[1]
    reads.extend([
        tensor(w.name, src(name).gather(0, rows), encoding(dtype.e4m3), shape = w.shape),
        tensor(scales_name(w.name), factors, encoding(dtype.f32), shape = [n // 128, (k + 127) // 128]),
    ])

def modelopt_fp8(name):
    """Whether `name` is stored as modelopt's FP8: e4m3 codes under one
    `.weight_scale`, not a release's 128-square block factors."""
    scale = name[:-len(".weight")] + ".weight_scale"
    return stored(name) == raw(dtype.e4m3) and has(scale) and factors_name(name) != scale and not has(name + "_scale_inv")

def released_fp8(w):
    """Whether the bank `w` keeps the release's own FP8: e4m3 codes under
    one f32 factor a 128x128 block."""
    return w.dtype in [dtype.e4m3tile128, dtype.e4m3tile128a8]

def fp8_bank(reads, w, legs):
    """A routed bank as the release stores it, byte for byte: each expert's
    legs (`legs[e]`) e4m3 codes and `*.weight_scale_inv` block factors,
    stacked on the leading axis as the bank's `[experts, ...]` rectangle."""
    experts, rows, cols = w.shape[0], w.shape[1], w.shape[2]
    per = rows // len(legs[0])
    codes = []
    factors = []
    for names in legs:
        for name in names:
            factor = factors_name(name)
            if not has(factor):
                fail("`{}`: `{}` holds FP8 codes whose block factors are stored beside it as `{}`, and the checkpoint holds none".format(w.name, name, factor))
            codes.append(src(name).transmute([1, per, cols], encoding(dtype.e4m3)))
            factors.append(block_factors(reads, factor).transmute([1, per // 128, cols // 128], encoding(dtype.f32)))
    counted = [experts, rows // 128, cols // 128]
    codes = concat(0, codes)
    factors = concat(0, factors)
    # Two legs an expert (gate, up) stack to `[2E, inter, cols]`, which is
    # the declared `[E, 2*inter, cols]` rectangle byte for byte.
    if len(legs[0]) > 1:
        codes = codes.transmute(list(w.shape), encoding(dtype.e4m3))
        factors = factors.transmute(counted, encoding(dtype.f32))
    reads.extend([
        tensor(w.name, codes, encoding(dtype.e4m3)),
        tensor(scales_name(w.name), factors, encoding(dtype.f32), shape = counted),
    ])

# A cast inside a join or a cut has no block factors to read, so an FP8
# tensor that is joined or cut is first dequantized whole into a bf16 tensor
# of its own, and the join or the cut reads that.


# Per-channel FP8 (compressed-tensors).

def channel_fp8(name):
    """Whether `name` is stored as compressed-tensors' per-channel FP8: e4m3
    codes beside a `.weight_scale` of one value a row."""
    stem = name[:-len(".weight")]
    scale = stem + ".weight_scale"
    if stored(name) != E4M3 or not has(scale):
        return False
    held = shape(scale)
    return len(held) == 2 and held[0] == shape(name)[0] and held[1] == 1

def channel_kept(w):
    """Whether `w` keeps per-channel FP8 codes (`e4m3g128`, a factor a row
    every 128 along it)."""
    return w != None and w.dtype in [dtype.e4m3g128, dtype.e4m3g128a8]

def factors(reads, name, cols, own = False):
    """`name`'s row scales as the f32 factors `[rows, cols / 128]` of its
    128-wide spans: a bf16 scale widened exactly first; `own`, an f32 one
    too spread into a tensor of its own."""
    scale = name[:-len(".weight")] + ".weight_scale"
    if not channel_fp8(name):
        fail("`{}` is read as per-channel FP8, e4m3 codes under one `{}` a row, and is stored {} beside {}".format(
            name, scale, stored(name), shape(scale) if has(scale) else "no scale"))
    rows, spans = shape(name)[0], (cols + 127) // 128
    wide = scale + ".f32"
    spread = src(scale).gather(1, [0] * spans)
    # An f32 scale's spread lowers to byte runs, one a factor; a bf16 one is
    # widened into a tensor of its own first.
    if stored(scale) == F32 and not own:
        return spread
    reads.push(tensor(wide, spread if stored(scale) == F32 else spread.cast(F32), F32, shape = [rows, spans], internal = True))
    return out(wide)

def channel_fp8_read(reads, w, names):
    """The projection `w` from its legs `names` (joined along the rows):
    their codes as stored, each row's scale its factors."""
    cols = w.shape[1]
    codes = [src(name) for name in names]
    rows = [factors(reads, name, cols) for name in names]
    one = len(names) == 1
    reads.extend([
        tensor(w.name, codes[0] if one else concat(0, codes), encoding(dtype.e4m3), shape = w.shape),
        tensor(scales_name(w.name), rows[0] if one else concat(0, rows), encoding(dtype.f32), shape = [w.shape[0], (cols + 127) // 128]),
    ])

def channel_fp8_bank(reads, w, legs):
    """A routed bank, each expert's legs (`legs[e]`) per-channel FP8, stacked
    on the leading axis as the bank's `[experts, rows, cols]` rectangle."""
    experts, rows, cols = w.shape[0], w.shape[1], w.shape[2]
    per = rows // len(legs[0])
    spans = (cols + 127) // 128
    codes = []
    scales = []
    for names in legs:
        for name in names:
            codes.append(src(name).transmute([1, per, cols], encoding(dtype.e4m3)))
            # Each leg's factors a tensor of its own: a bank's join of their
            # spreads would be a byte run a factor, past what a copy list holds
            # at a release's width (GLM-4.5-Air's 128 experts: 5.8M).
            scales.append(factors(reads, name, cols, own = True).transmute([1, per, spans], encoding(dtype.f32)))
    counted = [experts, rows, spans]
    codes = concat(0, codes)
    scales = concat(0, scales)
    if len(legs[0]) > 1:
        codes = codes.transmute(list(w.shape), encoding(dtype.e4m3))
        scales = scales.transmute(counted, encoding(dtype.f32))
    reads.extend([
        tensor(w.name, codes, encoding(dtype.e4m3)),
        tensor(scales_name(w.name), scales, encoding(dtype.f32), shape = counted),
    ])


# MXFP8.

def mx_proj(w):
    """Whether `w` keeps the release's own MXFP8."""
    return w != None and w.dtype in [dtype.mxfp8, dtype.mxfp8a8g32]

def exponents_of(name):
    """Where the exponents of the MXFP8 codes `name` are stored, or None."""
    stem = name[:-len(".weight")] if name.endswith(".weight") else None
    for beside in [name + "_scale_inv", stem + ".weight_scale" if stem != None else None, name + "_scale"]:
        if beside != None and has(beside):
            return beside
    return None

def codes(name):
    """The e4m3 codes `name`, as stored."""
    if stored(name) != E4M3:
        fail("`{}` is read as MXFP8 codes, e4m3, and is stored {}".format(name, stored(name)))
    return src(name)

def exponents(name, rows = None):
    """The e8m0 exponents of the codes `name`, one a 32 of each row, as
    stored (bytes) read as e8m0; `rows`, if given, the rows kept, in order."""
    beside = exponents_of(name)
    if beside == None:
        fail("`{}` holds MXFP8 codes whose exponents are stored beside it (`_scale_inv` or `.weight_scale`), and the checkpoint holds none".format(name))
    dims = shape(name)
    want = dims[:-1] + [dims[-1] // 32]
    if dims[-1] % 32 != 0 or shape(beside) != want or stored(beside) not in [raw(dtype.u8), E8M0]:
        fail("`{}` is stored {} {}; the exponents of `{}` {} are one byte a 1x32 block, {}".format(beside, stored(beside), shape(beside), name, dims, want))
    e = src(beside)
    if rows != None:
        e = e.gather(0, rows)
        want = [len(rows)] + want[1:]
    if stored(beside) == E8M0:
        return e
    return e.transmute(want, E8M0)

def mx_read(reads, w, names, rows = None):
    """The projection `w` as the release stores it: its legs' e4m3 codes
    joined along the rows, their exponents likewise; `rows`, if given, the
    joined rows it keeps, in order."""
    n, k = w.shape[0], w.shape[1]
    if rows != None and len(names) != 1:
        fail("`{}`: a row gather reads one leg, not {}".format(w.name, names))
    c = [codes(name) for name in names]
    e = [exponents(name, rows) for name in names]
    c = c[0] if len(c) == 1 else concat(0, c)
    e = e[0] if len(e) == 1 else concat(0, e)
    if rows != None:
        c = c.gather(0, rows)
    reads.extend([
        tensor(w.name, c, encoding(dtype.e4m3), shape = [n, k]),
        tensor(scales_name(w.name), e, encoding(dtype.e8m0), shape = [n, k // 32]),
    ])

def mx_bank(reads, w, legs):
    """A routed bank as the release stores it, byte for byte: each expert's
    legs (`legs[e]`) e4m3 codes and exponents, stacked on the leading axis
    as the bank's `[experts, rows, k]` rectangle (gate and up stack to `[2E,
    inter, k]`, the same bytes)."""
    experts, rows, cols = w.shape[0], w.shape[1], w.shape[2]
    per = rows // len(legs[0])
    c = []
    e = []
    for names in legs:
        for name in names:
            c.append(codes(name).transmute([1, per, cols], E4M3))
            e.append(exponents(name).transmute([1, per, cols // 32], E8M0))
    c = concat(0, c)
    e = concat(0, e)
    if len(legs[0]) > 1:
        c = c.transmute(list(w.shape), E4M3)
        e = e.transmute([experts, rows, cols // 32], E8M0)
    reads.extend([
        tensor(w.name, c, encoding(dtype.e4m3)),
        tensor(scales_name(w.name), e, encoding(dtype.e8m0), shape = [experts, rows, cols // 32]),
    ])

def mx_stacked_bank(reads, w, name):
    """A routed bank stored stacked as `w` lays it, `[experts, rows, k]`
    codes beside `[experts, rows, k / 32]` exponents."""
    experts, rows, cols = w.shape[0], w.shape[1], w.shape[2]
    if shape(name) != list(w.shape):
        fail("`{}` is stored {} and `{}` is declared {}".format(name, shape(name), w.name, w.shape))
    reads.extend([
        tensor(w.name, codes(name), encoding(dtype.e4m3), shape = list(w.shape)),
        tensor(scales_name(w.name), exponents(name), encoding(dtype.e8m0), shape = [experts, rows, cols // 32]),
    ])

def mx_widened(reads, name):
    """The MXFP8 codes `name` as bf16, for a weight read at bf16: each code
    times its block's exponent (exact in f32), rounded once."""
    c, e = codes(name), exponents(name)
    # The exponents land as e8m0 first, so the widen reads them as e8m0
    # (2^(e - 127)) and not as the bytes they are stored as.
    reads.extend([
        tensor(name + ".e8m0", e, E8M0, internal = True),
        tensor(name + ".exps", out(name + ".e8m0").cast(F32), F32, internal = True),
        tensor(name + ".f32", c.cast(F32), F32, internal = True),
        tensor(name + ".scaled", out(name + ".f32").scale_by(out(name + ".exps")), F32, internal = True),
        tensor(name + ".bf16", out(name + ".scaled").cast(BF16), BF16, internal = True),
    ])
    return out(name + ".bf16")


# modelopt: NVFP4 banks, a projection kept e4m3 under one tensor scale.

def nvfp4_bank(reads, w, experts):
    """A routed bank of modelopt NVFP4 experts, `experts` each expert's leg
    stems: `.weight` (e2m1 pairs), `.weight_scale` (e4m3 per 16), and scalars
    `.weight_scale_2` (tensor scale, landed once a row) and `.input_scale`.
    Legs stack into `[experts, rows, cols]`; an expert's legs read one
    activation, so its first leg's input scale is the expert's."""
    if w.dtype != dtype.nvfp4:
        fail("`{}`: this checkpoint's experts are NVFP4, and this deployment reads them as {}; import the deployment that keeps them NVFP4".format(w.name, w.dtype))
    count, rows, cols = w.shape[0], w.shape[1], w.shape[2]
    legs = len(experts[0])
    per_leg = rows // legs
    for stems in experts:
        for stem in stems:
            if not nvfp4_stored(stem + ".weight"):
                fail("`{}`: `{}` is stored {}, not NVFP4 beside a `weight_scale_2`; this deployment reads it as NVFP4".format(w.name, stem + ".weight", stored(stem + ".weight")))
    if len(experts) != count or per_leg * legs != rows:
        fail("`{}` is {} and the checkpoint holds {} experts of {} legs".format(w.name, w.shape, len(experts), legs))
    codes = []
    scales = []
    tensors = []
    inputs = []
    for stems in experts:
        for stem in stems:
            codes.append(src(stem + ".weight").transmute([1, per_leg, cols], grouped(w)))
            scales.append(src(stem + ".weight_scale").transmute([1, per_leg, cols // 16], E4M3))
            tensors.append(src(stem + ".weight_scale_2").transmute([1, 1], F32).gather(1, [0] * per_leg))
        inputs.append(src(stems[0] + ".input_scale").transmute([1], F32))
    counted = scales_shape(w)

    # One leg an expert stacks to the bank's own rectangle; two read it as
    # their `[2 * experts, rows / 2, ...]` stack.
    whole = lambda expr, shape, encoding: expr if legs == 1 else expr.transmute(shape, encoding)
    reads.extend([
        tensor(w.name, whole(concat(0, codes), w.shape, grouped(w)), grouped(w)),
        tensor(scales_name(w.name), whole(concat(0, scales), counted, E4M3), E4M3, shape = counted, scaling = w),
        tensor(global_scales_name(w.name), whole(concat(0, tensors), [count, rows], F32), F32, shape = [count, rows], tensor_scaling = w),
        tensor(input_scales_name(w.name), concat(0, inputs), F32, shape = [count]),
    ])

# compressed-tensors: NVFP4 banks, their scalars the reciprocals of modelopt's.

def recip(reads, name, expr, shape):
    """`1 / expr` (read from `name`) as an f32 tensor of its own: a unary needs
    a kernel, which a bank's join of byte runs cannot hold."""
    inverse = name + ".recip"
    reads.push(tensor(inverse, expr.unary("recip"), F32, shape = shape, internal = True))
    return out(inverse)

def lifted_to(name, dims):
    """The f32 tensor `name` at `dims`: as stored where it is stored so (a
    transmute to its own type denotes nothing), else transmuted to them."""
    if shape(name) == dims:
        return src(name)
    return src(name).transmute(dims, F32)

def nvfp4_packed_bank(reads, w, experts):
    """A routed bank of compressed-tensors NVFP4 experts ("nvfp4-pack-quantized",
    MiniMax-M3.1-Flash's), `experts` each expert's leg stems: `.weight_packed`
    (e2m1 pairs), `.weight_scale` (e4m3 per 16), and scalars
    `.weight_global_scale` / `.input_global_scale`, which divide where modelopt's
    `.weight_scale_2` / `.input_scale` multiply: read as their reciprocals.
    Legs stack into `[experts, rows, cols]`; an expert's legs read one
    activation, so its first leg's input scale is the expert's."""
    if w.dtype not in [dtype.nvfp4, dtype.nvfp4a4]:
        fail("`{}`: this checkpoint's experts are NVFP4, and this deployment reads them as {}; import the deployment that keeps them NVFP4".format(w.name, w.dtype))
    count, rows, cols = w.shape[0], w.shape[1], w.shape[2]
    legs = len(experts[0])
    per_leg = rows // legs
    if len(experts) != count or per_leg * legs != rows:
        fail("`{}` is {} and the checkpoint holds {} experts of {} legs".format(w.name, w.shape, len(experts), legs))
    codes = []
    scales = []
    tensors = []
    inputs = []
    for stems in experts:
        for stem in stems:
            codes.append(src(stem + ".weight_packed").transmute([1, per_leg, cols], grouped(w)))
            scales.append(src(stem + ".weight_scale").transmute([1, per_leg, cols // 16], E4M3))
            tensors.append(recip(reads, stem + ".weight_global_scale", src(stem + ".weight_global_scale").transmute([1, 1], F32).gather(1, [0] * per_leg), [1, per_leg]))
        inputs.append(recip(reads, stems[0] + ".input_global_scale", lifted_to(stems[0] + ".input_global_scale", [1]), [1]))
    counted = scales_shape(w)
    whole = lambda expr, shape, encoding: expr if legs == 1 else expr.transmute(shape, encoding)
    reads.extend([
        tensor(w.name, whole(concat(0, codes), w.shape, grouped(w)), grouped(w)),
        tensor(scales_name(w.name), whole(concat(0, scales), counted, E4M3), E4M3, shape = counted, scaling = w),
        tensor(global_scales_name(w.name), whole(concat(0, tensors), [count, rows], F32), F32, shape = [count, rows], tensor_scaling = w),
        tensor(input_scales_name(w.name), concat(0, inputs), F32, shape = [count]),
    ])

def fp8_tensor_leg(reads, name):
    """The modelopt FP8 projection `name` as bf16: its e4m3 codes widened to
    f32, scaled by the f32 `{stem}.weight_scale` it is stored under, and
    rounded once to bf16. Its `{stem}.input_scale` is not read: the
    projection runs on bf16 activations."""
    stem = name[:-len(".weight")]
    scale = stem + ".weight_scale"
    if stored(name) != E4M3 or not has(scale) or stored(scale) != F32:
        fail("`{}` is read as modelopt FP8, e4m3 codes under one `{}`, and is stored {}".format(name, scale, stored(name)))
    factor = name + ".factor"
    wide = name + ".f32"
    scaled = name + ".scaled"
    reads.extend([
        tensor(factor, src(scale).transmute([1, 1], F32), F32, shape = [1, 1], internal = True),
        tensor(wide, src(name).cast(F32), F32, internal = True),
        tensor(scaled, out(wide).scale_by(out(factor)), F32, internal = True),
        tensor(name + ".bf16", out(scaled).cast(BF16), BF16, internal = True),
    ])
    return out(name + ".bf16")


def nvfp4_stacked_bank(reads, w, stem, legs = None):
    """A routed bank of modelopt NVFP4 experts stored stacked: `{stem}` e2m1
    pairs `[experts, rows, cols / 2]`, `_weight_scale` (e4m3 per 16), and
    `_weight_scale_2` / `_input_scale` (`[experts]`, or `[experts, legs]`
    where gate and up stack). Tensor scales land once a row; an expert's
    legs read one activation, so its first leg's input scale is the expert's."""
    if w.dtype not in [dtype.nvfp4, dtype.nvfp4a4]:
        fail("`{}`: this checkpoint's experts are NVFP4, and this deployment reads them as {}; import the deployment that keeps them NVFP4".format(w.name, w.dtype))
    count, rows, cols = w.shape[0], w.shape[1], w.shape[2]
    legs = legs if legs != None else 1
    per_leg = rows // legs
    counted = scales_shape(w)
    picks = []
    for leg in range(legs):
        picks.extend([leg] * per_leg)
    # One leg a bank stores its scalars `[experts]`; two, `[experts, legs]`.
    per_expert = lambda name: src(name) if legs == 1 else src(name).slice(1, 0, 1).transmute([count], F32)
    per_row = lambda name: (src(name).transmute([count, 1], F32) if legs == 1 else src(name)).gather(1, picks)
    reads.extend([
        tensor(w.name, src(stem).transmute(w.shape, grouped(w)), grouped(w)),
        tensor(scales_name(w.name), src(stem + "_weight_scale"), E4M3, shape = counted, scaling = w),
        tensor(global_scales_name(w.name), per_row(stem + "_weight_scale_2"), F32, shape = [count, rows], tensor_scaling = w),
        tensor(input_scales_name(w.name), per_expert(stem + "_input_scale"), F32, shape = [count]),
    ])

# A quantized leg dequantized to bf16, for a weight read plainly.

def channel_widened(reads, name):
    """The per-channel FP8 projection `name` as bf16: its e4m3 codes widened
    to f32, each row times its scale, rounded once."""
    rows = shape(name)[0]
    scale = name[:-len(".weight")] + ".weight_scale"
    reads.extend([
        tensor(name + ".rows", src(scale) if stored(scale) == F32 else src(scale).cast(F32), F32, shape = [rows, 1], internal = True),
        tensor(name + ".f32", src(name).cast(F32), F32, internal = True),
        tensor(name + ".scaled", out(name + ".f32").scale_by(out(name + ".rows")), F32, internal = True),
    ])
    return out(name + ".scaled").cast(BF16)

def nvfp4_widened(reads, name):
    """The modelopt NVFP4 projection `name` as bf16: its e2m1 codes times
    their e4m3 scale a 16 times the tensor's `weight_scale_2`."""
    stem = name[:-len(".weight")]
    rows, half = shape(name)[0], shape(name)[1]
    cols = 2 * half
    reads.extend([
        tensor(name + ".scales", src(stem + ".weight_scale").cast(F32), F32, internal = True),
        tensor(name + ".tensor", src(stem + ".weight_scale_2").transmute([1, 1], F32), F32, shape = [1, 1], internal = True),
        tensor(name + ".blocked", src(name).transmute([rows, cols], encoding(dtype.nvfp4)).scale_by(out(name + ".scales")), BF16, internal = True),
    ])
    return out(name + ".blocked").scale_by(out(name + ".tensor"))

def nvfp4_packed_widened(reads, stem):
    """The compressed-tensors NVFP4 leg `stem` (MiniMax-M3.1-Flash's experts)
    as bf16: its e2m1 codes (`.weight_packed`) times their e4m3 scale a 16,
    divided by its `.weight_global_scale`."""
    name = stem + ".weight_packed"
    rows, half = shape(name)[0], shape(name)[1]
    cols = 2 * half
    reads.extend([
        tensor(stem + ".scales", src(stem + ".weight_scale").cast(F32), F32, internal = True),
        tensor(stem + ".blocked", src(name).transmute([rows, cols], encoding(dtype.nvfp4)).scale_by(out(stem + ".scales")), BF16, internal = True),
    ])
    tensor_scale = recip(reads, stem + ".weight_global_scale", src(stem + ".weight_global_scale").transmute([1, 1], F32), [1, 1])
    reads.push(tensor(stem + ".bf16", out(stem + ".blocked").scale_by(tensor_scale), BF16, internal = True))
    return out(stem + ".bf16")

def block_widened(reads, name):
    """The block FP8 tensor `name` as bf16, dequantized by its block factors."""
    reads.push(tensor(name + ".bf16", src(name).cast(BF16), BF16, internal = True))
    return out(name + ".bf16")

def nvfp4_stored(name):
    """Whether `name` is stored as modelopt's NVFP4: e2m1 pairs beside a
    `weight_scale_2`."""
    return name.endswith(".weight") and has(name[:-len(".weight")] + ".weight_scale_2")

def kind(name):
    """How the leg `name` is stored: plain, or the scheme that quantizes it."""
    if stored(name) == E4M3:
        if channel_fp8(name):
            return "per-channel FP8"
        if modelopt_fp8(name):
            return "modelopt FP8"
        if exponents_of(name) != None and stored(exponents_of(name)) in [raw(dtype.u8), E8M0]:
            return "MXFP8"
        return "block FP8"
    if nvfp4_stored(name):
        return "NVFP4"
    return None

def dequantized(reads, name):
    """The leg `name` as bf16: as stored where it is not quantized, else
    dequantized by its scheme's scales."""
    k = kind(name)
    if k == None:
        return src(name)
    if k == "per-channel FP8":
        return channel_widened(reads, name)
    if k == "modelopt FP8":
        return fp8_tensor_leg(reads, name)
    if k == "MXFP8":
        return mx_widened(reads, name)
    if k == "NVFP4":
        return nvfp4_widened(reads, name)
    return block_widened(reads, name)

def land(reads, w, value):
    """`w` from the bf16 `value`, encoded to its own dtype."""
    if w.dtype == dtype.bf16:
        reads.push(tensor(w.name, value, BF16))
    else:
        reads.push(tensor(w.name, value.cast(grouped(w)), grouped(w)))

# What a package calls.

def kept(w):
    """Whether `w` keeps a release's quantized encoding (block or per-channel
    FP8, MXFP8, NVFP4): the release's own planes are what it reads."""
    return w != None and w.dtype in TILE + CHANNEL + MX + [dtype.nvfp4, dtype.nvfp4a4]

def weight(reads, w, names, rows = None, quantized = "refuse"):
    """The weight `w` from its legs `names` (one name, or several joined
    along its rows), `rows` (if given) the joined rows it keeps, in order: as
    the release stores it where `w` keeps the release's encoding, else read
    as stored. A quantized leg of a weight read so is, by `quantized`:
    refused where its codes are e4m3 (`"refuse"`); left to the importer's
    own read (`"read"`); or dequantized to bf16 here (`"widen"`)."""
    if quantized not in ["refuse", "read", "widen"]:
        fail("`{}`: a quantized leg is refused, read or widened, not {}".format(w.name, quantized))
    if type(names) == "string":
        names = [names]
    if w.dtype in TILE:
        for name in names:
            if channel_fp8(name):
                fail("`{}` is stored per-channel FP8, and this deployment reads it as 128-square blocks; import the deployment that keeps it e4m3g128a8".format(name))
        if rows != None:
            fp8_rows(reads, w, names, rows)
        else:
            fp8_read(reads, w, names)
        return
    if w.dtype in CHANNEL:
        if rows != None:
            fail("`{}`: a row gather of per-channel FP8 codes would leave their row scales behind; no reading here moves both".format(w.name))
        channel_fp8_read(reads, w, names)
        return
    if w.dtype in MX:
        mx_read(reads, w, names, rows)
        return
    # An NVFP4 weight reads NVFP4 legs as the importer reads their planes.
    keeps = lambda name: kind(name) == "NVFP4" and w.dtype in [dtype.nvfp4, dtype.nvfp4a4]
    held = [name for name in names if kind(name) != None and not keeps(name)]
    if quantized == "refuse":
        for name in held:
            if stored(name) == E4M3:
                fail("`{}`: `{}` is stored {} and this deployment reads it as {}; import the deployment that keeps it".format(w.name, name, kind(name), w.dtype))
    if held and quantized == "widen":
        # One block FP8 leg the importer dequantizes as it reads it.
        if len(names) == 1 and rows == None and kind(names[0]) == "block FP8":
            reads.read(w, names[0])
            return
        values = [dequantized(reads, name) for name in names]
        value = values[0] if len(values) == 1 else concat(0, values)
        if rows != None:
            value = value.gather(0, rows)
        land(reads, w, value)
        return
    if rows != None:
        if w.dtype in [dtype.nvfp4, dtype.nvfp4a4] or any([kind(name) == "NVFP4" for name in names]):
            fail("`{}`: a row gather of NVFP4 codes would leave their scales behind; no reading here moves both".format(w.name))
        reads.read_expr(w, src(names[0]).gather(0, rows))
    elif len(names) == 1:
        reads.read(w, names[0])
    else:
        reads.read_concat(w, names)

def stack(reads, w, legs):
    """The routed bank `w` from each expert's bf16 legs `legs[e]`, joined
    along the rows and stacked on the leading axis, encoded to its dtype."""
    experts, rows, cols = w.shape[0], w.shape[1], w.shape[2]
    for names in legs:
        for name in names:
            if stored(name) == E4M3:
                fail("`{}`: `{}` is stored FP8 and this deployment reads it as {}; import the deployment that keeps the release's FP8".format(w.name, name, w.dtype))
    joined = lambda names: src(names[0]) if len(names) == 1 else concat(0, [src(name) for name in names])
    value = concat(0, [joined(names).transmute([1, rows, cols], BF16) for names in legs])
    if w.dtype == dtype.bf16:
        reads.push(tensor(w.name, value, BF16))
    else:
        reads.push(tensor(w.name, value.cast(grouped(w)), grouped(w)))

def bank(reads, w, experts):
    """The routed bank `w` from each expert's legs `experts[e]` (their
    `.weight` tensors), stacked on its leading axis: as the release stores
    it where `w` keeps the release's encoding, else bf16 legs encoded to
    `w`'s dtype."""
    if w.dtype in TILE:
        fp8_bank(reads, w, experts)
    elif w.dtype in CHANNEL:
        channel_fp8_bank(reads, w, experts)
    elif w.dtype in MX:
        mx_bank(reads, w, experts)
    elif w.dtype in [dtype.nvfp4, dtype.nvfp4a4]:
        nvfp4_bank(reads, w, [[name[:-len(".weight")] for name in legs] for legs in experts])
    else:
        stack(reads, w, experts)

def stacked_bank(reads, w, stem, legs = None):
    """The routed bank `w` stored stacked under `stem`: NVFP4 codes and their
    scales, or MXFP8 codes and their exponents."""
    if w.dtype in MX:
        mx_stacked_bank(reads, w, stem)
    else:
        nvfp4_stacked_bank(reads, w, stem, legs)

# A checkpoint's names mapped onto the layout's.

def at_path(m, path):
    """The weight at `path` in the layout `m` (`layers.3.q`): each part an
    attribute, or an index where it is a number. None where a step is None
    or names no field: a layer without that weight."""
    x = m
    for part in path.split("."):
        if x == None:
            return None
        x = x[int(part)] if part.isdigit() else getattr(x, part, None)
    return x

def named(m, path):
    """Whether `path` names a field of the layout `m`, None or not."""
    x = m
    for part in path.split("."):
        if x == None:
            return True
        if part.isdigit():
            x = x[int(part)]
        elif not hasattr(x, part):
            return False
        else:
            x = getattr(x, part)
    return True

def fused(reads, legs, name, axis = 0, rows = None):
    """The weights `legs` from the one tensor `name` a release stores them
    in, each the next run along `axis` (its rows, a bank's 1), or of `rows`
    (that axis's indices, in the order the legs take them): read as it is
    where the compiler joins them so, else each leg its run of it."""
    j = joined(legs[0].name)
    if j != None and j.legs == [leg.name for leg in legs]:
        w = join(legs, j.name, axis = axis)
        if rows == None:
            reads.read(w, name)
        else:
            reads.read_expr(w, src(name).gather(axis, rows))
        return
    if kind(name) != None:
        fail("`{}` is stored {} and joins `{}`, which the compiler does not join; no reading here takes a run of it apart".format(name, kind(name), [leg.name for leg in legs]))
    at = 0
    for leg in legs:
        width = leg.shape[axis]
        if rows == None:
            reads.read_expr(leg, src(name).slice(axis, at, width))
        else:
            reads.read_expr(leg, src(name).gather(axis, rows[at:at + width]))
        at += width

def leg_names(rows, path, l, bank):
    """The names the row of `rows` landing at `path` (at layer `l`) reads: a
    row naming experts where the leg is a `bank`, one that does not where not."""
    for row in rows:
        names = [row[0]] if type(row[0]) == "string" else row[0]
        if row[1].format(l = l) == path and any(["{e}" in name for name in names]) == bank:
            return [name.replace("{l}", str(l)) for name in names]
    fail("`{}` is joined with weights no row of this format reads".format(path))

def mapped_row(reads, m, row, l, quantized, rows):
    """Reads `row` at layer `l`, where it names a weight of the shape it reads;
    a weight the compiler joins with others is read once, joined, from all
    their rows (of `rows`), where the first of them is."""
    names, path = row[0], row[1]
    names = [names] if type(names) == "string" else names
    w = at_path(m, path.format(l = l))
    if w == None:
        return
    experts = any(["{e}" in name for name in names])
    # A row naming experts reads a bank; one that does not, a weight that is
    # not: where a layer's weight at the path is the other, the row is not
    # its reading.
    if experts != (len(w.shape) == 3):
        return
    j = joined(path.format(l = l))
    if j != None:
        if not j.first:
            return
        w = join([at_path(m, leg) for leg in j.legs], j.name, axis = j.axis)
        per_leg = [leg_names(rows, leg, l, experts) for leg in j.legs]
        names = []
        for leg in per_leg:
            names += leg
    if experts:
        # A bank: each expert's legs, every leg's own names.
        bank(reads, w, [[name.format(l = l, e = e) for name in names] for e in range(w.shape[0])])
    else:
        weight(reads, w, [name.format(l = l) for name in names], quantized = quantized)

def mapped(reads, m, rows, quantized = "refuse"):
    """The layout `m` read from a checkpoint by `rows`, each `(names, path)`:
    the checkpoint's tensor (or tensors, joined along the weight's rows) and
    the layout path of the weight it lands as. `{l}` in a row runs over
    `m.layers`, a run of such rows read a layer at a time; `{e}` over a
    bank's experts, its names each expert's legs, a row read only where the
    weight is a bank and one without `{e}` only where it is not. A path that
    is None, or names no field of a layer, is not read there (a tied head, a
    norm or a bank only some layers have); a row whose path names a field of
    no layer is refused, for it names nothing the layout has."""
    i = 0
    for _ in range(len(rows)):
        if i >= len(rows):
            break
        if "{l}" not in rows[i][1]:
            if not named(m, rows[i][1]):
                fail("the row for `{}` names no weight of this layout".format(rows[i][1]))
            mapped_row(reads, m, rows[i], None, quantized, rows)
            i += 1
            continue
        j = i
        for _ in range(len(rows)):
            if j < len(rows) and "{l}" in rows[j][1]:
                j += 1
        for row in rows[i:j]:
            if not any([named(m, row[1].format(l = l)) for l in range(len(m.layers))]):
                fail("the row for `{}` names no weight of any layer of this layout".format(row[1]))
        for l in range(len(m.layers)):
            for row in rows[i:j]:
                mapped_row(reads, m, row, l, quantized, rows)
        i = j

# The readers a mapping reads its weights through, each a no-op but for
# noting what it reads while the mapping is probed (`b.reads_weights` is
# False then). A weight of a part (`part = "vision"`) is read only where the
# release holds the part: one holding none of its weights serves without it,
# its field `None`, and a `read_*` of the part's weight skips it. One
# holding some of them is refused. A part's weights are read through these,
# never by `b`'s own methods, nor by a helper that asks the release (as
# `squeezed` does).

def plain_decoder(biased = False, normed = False):
    """Whether the checkpoint stores a decoder of one attention and one dense
    MLP a layer under `model.`, its query projection `biased` and the queries
    `normed` or not: names many families share, so nothing that another adds
    to them is stored beside: more norms, routed layers, a tower."""
    first = "model.layers.0."
    others = [
        first + "operator_norm.weight",
        first + "pre_feedforward_layernorm.weight",
        first + "self_attn.dense.weight",
        first + "self_attn.softmax_offset",
        "mlp_AR.linear_1.weight",
        "model.sam_model.neck.0.weight",
        "visual.patch_embed.proj.weight",
    ] + [
        # A mixture's first layers may be dense: one, or three, of them.
        "model.layers.{}.{}.weight".format(l, leaf)
        for l in [0, 1, 3]
        for leaf in ["block_sparse_moe.gate", "mlp.experts.0.down_proj", "mlp.gate", "mlp.router", "mlp.switch_mlp.down_proj"]
    ]
    return (
        has("model.embed_tokens.weight")
        and has(first + "self_attn.q_proj.weight")
        and has(first + "self_attn.q_proj.bias") == biased
        and has(first + "self_attn.q_norm.weight") == normed
        and not any([has(name) for name in others])
    )

def read_weight(b, w, names, rows = None, quantized = "refuse", part = None):
    """The weight `w` from its legs `names` (one name, or several joined
    along its rows): `codec.weight`."""
    if not b.reads_weights:
        b.reads_leaf(w, names)
        if part != None:
            b.reads_part(part, names)
        return
    if w == None and part != None:
        return
    weight(b, w, names, rows = rows, quantized = quantized)

def read_stack(b, w, legs, part = None):
    """The routed bank `w` from each expert's bf16 legs `legs[e]`: `codec.stack`."""
    if not b.reads_weights:
        b.reads_leaf(w, legs)
        if part != None:
            b.reads_part(part, legs)
        return
    if w == None and part != None:
        return
    stack(b, w, legs)

def read_bank(b, w, experts, part = None):
    """The routed bank `w` from each expert's legs `experts[e]`: `codec.bank`."""
    if not b.reads_weights:
        b.reads_leaf(w, experts)
        if part != None:
            b.reads_part(part, experts, prefix = True)
        return
    if w == None and part != None:
        return
    bank(b, w, experts)

def read_stacked_bank(b, w, stem, legs = None, part = None):
    """The routed bank `w` stored stacked under `stem`: `codec.stacked_bank`."""
    if not b.reads_weights:
        b.reads_leaf(w, stem)
        if part != None:
            b.reads_part(part, stem, prefix = True)
        return
    if w == None and part != None:
        return
    stacked_bank(b, w, stem, legs)

def read_tensor(b, w, name, part = None):
    """The weight `w` from the tensor `name` as it is stored: `b.read`."""
    if not b.reads_weights:
        b.reads_leaf(w, name)
        if part != None:
            b.reads_part(part, name)
        return
    if w == None and part != None:
        return
    b.read(w, name)

def read_wb(b, x, stem, quantized = None):
    """The weight `x.w` from `stem.weight` and its bias `x.bias` from
    `stem.bias`, each as stored; `x.w` through `codec.weight` where
    `quantized` says how a quantized leg of it is read."""
    if quantized == None:
        read_tensor(b, x.w, stem + ".weight")
    else:
        read_weight(b, x.w, stem + ".weight", quantized = quantized)
    read_tensor(b, x.bias, stem + ".bias")

def read_expr(b, w, names, expr, part = None):
    """The weight `w` from the tensors `names` (one name, or several), as
    `expr()` reads them: `b.read_expr`. `expr` is called only when weights
    are read, so it may ask the checkpoint (`shape`, `has`) what it holds."""
    if not b.reads_weights:
        b.reads_leaf(w, names)
        if part != None:
            b.reads_part(part, names)
        return
    if w == None and part != None:
        return
    b.read_expr(w, expr())

def read_fused(b, legs, name, axis = 0, rows = None, part = None):
    """The weights `legs` from the one tensor `name` they are stored joined
    in, along `axis` (or that axis's indices `rows`, in the order the legs
    take them): `codec.fused`."""
    if not b.reads_weights:
        for w in legs:
            b.reads_leaf(w, name)
        if part != None:
            b.reads_part(part, name)
        return
    if part != None and [w for w in legs if w == None]:
        return
    fused(b, legs, name, axis = axis, rows = rows)

# How a format reads a stored tensor as the plan's shape: flat under another
# shape, or a depthwise convolution bank with its unit axis squeezed out.

def product(xs):
    out = 1
    for x in xs:
        out *= x
    return out

def flattened(name, want, broadcast = False):
    """The tensor `name` as stored, its elements read as `want`; with
    `broadcast`, a single stored value is read as any shape."""
    held = shape(name)
    if (not broadcast or product(held) > 1) and product(held) != product(want):
        fail("`{}` is stored {} ({} elements) and the plan reads it as {} ({} elements)".format(
            name, held, product(held), want, product(want)))
    if held == want:
        return src(name)
    return src(name).transmute(want, stored(name))

def squeezed(name):
    """A depthwise convolution bank stored `[channels, 1, kernel]` or
    `[channels, kernel, 1]`, read as `[channels, kernel]`."""
    held = shape(name)
    if len(held) == 3 and held[1] == 1:
        channels, kernel = held[0], held[2]
    elif len(held) == 3 and held[2] == 1:
        channels, kernel = held[0], held[1]
    else:
        fail("`{}`: a depthwise convolution bank is stored [channels, 1, kernel] or [channels, kernel, 1] and this one is stored {}".format(name, held))
    return src(name).transmute([channels, kernel], stored(name))

def spelled(names):
    """The first of `names` the release holds, or `None`."""
    for name in names:
        if has(name):
            return name
    return None

def held(names):
    """The first of `names` the release holds; it holds one."""
    name = spelled(names)
    if name == None:
        shape("` or `".join(names))
    return name

def mxfp4_widened(b, name, scale):
    """The MXFP4 codes `name` (e2m1 pairs, a byte each) as bf16: each code
    times two to its block's e8m0 exponent (`scale`, one a 32 of each row)."""
    rows, cols = shape(name)[0], 2 * shape(name)[1]
    e = src(scale)
    if stored(scale) != E8M0:
        e = e.transmute([rows, cols // 32], E8M0)
    b.extend([
        tensor(name + ".e8m0", e, E8M0, internal = True),
        tensor(name + ".exps", out(name + ".e8m0").cast(F32), F32, internal = True),
        tensor(name + ".bf16", src(name).transmute([rows, cols], encoding(dtype.mxfp4)).scale_by(out(name + ".exps")), BF16, internal = True),
    ])
    return out(name + ".bf16")
