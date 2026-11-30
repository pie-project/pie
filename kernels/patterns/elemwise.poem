# Shared algebraic fusion patterns for elementwise and pointwise kernels.

load(
    "//lib/elemwise.poem",
    "add_bias",
    "clamp",
    "clamp_learned",
    "gate_sigmoid_mul",
    "gate_sigmoid_mul_heads",
    "hadamard_plain",
    "hadamard_signed",
    "modulate",
    "ple_gate",
    "snake",
)
load("//lib/mlp.poem", "relu2")
load("//lib/norm.poem", "standardize")

W = 64

# ---------------------------------------------------------------------------
# 1. fused.add_bias
# ---------------------------------------------------------------------------
def _pat_add_bias(p):
    y_out = add_bias(p.weight("bias", [W]), p.rows("out", W))
    p.export("y_out", y_out)

pattern_def(
    symbol = "fused.add_bias",
    patterns = [_pat_add_bias],
    ins = ["bias", "out"],
    outs = ["y_out"],
    priority = 430,
)

# ---------------------------------------------------------------------------
# 2. fused.clamp (fixed = alt 0, learned = alt 1)
# ---------------------------------------------------------------------------
def _pat_clamp_fixed(p):
    x = p.rows("x", W)
    y = clamp(x, p.f32("lo"), p.f32("hi"))
    p.export("y", y)

def _pat_clamp_learned(p):
    x = p.rows("x", W)
    y = clamp_learned(x, p.weight("lo", [W]), p.weight("hi", [W]))
    p.export("y", y)

pattern_def(
    symbol = "fused.clamp",
    patterns = [_pat_clamp_fixed, _pat_clamp_learned],
    ins = ["x", "lo", "hi"],
    outs = ["y"],
    priority = 480,
)

# ---------------------------------------------------------------------------
# 3. fused.standardize
# ---------------------------------------------------------------------------
def _pat_standardize(p):
    x = p.rows("x", W)
    y = standardize(x, p.weight("bias", [W]), p.weight("scale", [W]))
    p.export("y", y)

pattern_def(
    symbol = "fused.standardize",
    patterns = [_pat_standardize],
    ins = ["x", "bias", "scale"],
    outs = ["y"],
    priority = 470,
)

# ---------------------------------------------------------------------------
# 4. fused.snake
# ---------------------------------------------------------------------------
def _pat_snake(p):
    x = p.rows("x", W)
    y = snake(x, p.weight("alpha", [W]), p.weight("beta", [W]))
    p.export("y", y)

pattern_def(
    symbol = "fused.snake",
    patterns = [_pat_snake],
    ins = ["x", "alpha", "beta"],
    outs = ["y"],
    priority = 460,
)

# ---------------------------------------------------------------------------
# 5. fused.ple_gate
# ---------------------------------------------------------------------------
def _pat_ple_gate(p):
    p.free("axis")
    p.free("width")
    p.free("value")
    key = p.rows("key", 4 * W)
    query = p.rows("query", 4 * W)
    value = p.rows("value", W)
    y = ple_gate(key, query, value, 4)
    p.export("y", y)

pattern_def(
    symbol = "fused.ple_gate",
    patterns = [_pat_ple_gate],
    ins = ["key", "query", "value"],
    outs = ["y"],
    priority = 450,
)

# ---------------------------------------------------------------------------
# 6. fused.hadamard (alt order: [64, 128, 256, 512, 1024] x [plain, signed])
# ---------------------------------------------------------------------------
def _pat_hadamard(block, signed):
    def trace(p):
        p.free("width")
        p.free("value")
        x = p.rows("x", block)
        if signed:
            y = hadamard_signed(x, block, p.weight("signs", [1, block]))
        else:
            y = hadamard_plain(x, block)
        p.export("y", y)
    return trace

_HADAMARD_ALTS = []
for _blk in [64, 128, 256, 512, 1024]:
    _HADAMARD_ALTS.append(_pat_hadamard(_blk, False))
    _HADAMARD_ALTS.append(_pat_hadamard(_blk, True))

pattern_def(
    symbol = "fused.hadamard",
    patterns = _HADAMARD_ALTS,
    ins = ["x", "signs"],
    outs = ["y"],
    priority = 80,
)

# ---------------------------------------------------------------------------
# 7. fused.gate_sigmoid_mul (plain = alt 0, heads = alt 1)
# ---------------------------------------------------------------------------
def _pat_gate_sigmoid_plain(p):
    x = p.rows("x", W)
    gate = p.rows("gate", W)
    p.export("y", gate_sigmoid_mul(x, gate))

def _pat_gate_sigmoid_heads(p):
    p.free("value")
    x = p.rows("x", 4 * W)
    gate = p.rows("gate", W)
    p.export("y", gate_sigmoid_mul_heads(x, gate, 4, 1.0))

pattern_def(
    symbol = "fused.gate_sigmoid_mul",
    patterns = [_pat_gate_sigmoid_plain, _pat_gate_sigmoid_heads],
    ins = ["x", "gate"],
    outs = ["y"],
    priority = 90,
)

# ---------------------------------------------------------------------------
# 8. fused.modulate (alt order: [scale_shift, scale, tanh_gate] x [by_lane True, False])
# ---------------------------------------------------------------------------
def _pat_modulate(form, slices, by_lane):
    def trace(p):
        p.free("width")
        x = p.rows("x", W)
        m_width = slices * W
        if by_lane:
            m = p.tensor("m", ["lanes", m_width], dtype.f32)
            lanes = p.indices("lane_of_row")
        else:
            m = p.rows("m", m_width)
            lanes = None
        y = modulate(x, m, lanes, form)
        p.export("y", y)
    return trace

_MOD_ALTS = []
for _form, _slices in [("scale_shift", 2), ("scale", 1), ("tanh_gate", 1)]:
    for _by_lane in [True, False]:
        _MOD_ALTS.append(_pat_modulate(_form, _slices, _by_lane))

pattern_def(
    symbol = "fused.modulate",
    patterns = _MOD_ALTS,
    ins = ["x", "m", "lane_of_row"],
    outs = ["y"],
    priority = 55,
)

# ---------------------------------------------------------------------------
# 9. fused.softcap
# ---------------------------------------------------------------------------
def _pat_softcap(p):
    x = p.rows("x", W)
    scaled = ops.elemwise.mul_scalar(p.f32("inv_cap"), x)
    p.name("scaled", scaled)
    t = ops.elemwise.tanh(scaled)
    p.name("tanh", t)
    y_out = ops.elemwise.mul_scalar(p.f32("cap"), t)
    p.export("y_out", y_out)

pattern_def(
    symbol = "fused.softcap",
    patterns = [_pat_softcap],
    ins = ["x"],
    outs = ["y_out"],
    priority = 530,
)

# ---------------------------------------------------------------------------
# 10. fused.relu2
# ---------------------------------------------------------------------------
def _pat_relu2(p):
    x = p.rows("x", W)
    p.export("y", relu2(x))

pattern_def(
    symbol = "fused.relu2",
    patterns = [_pat_relu2],
    ins = ["x"],
    outs = ["y"],
    priority = 70,
)
