# Shared algebraic fusion patterns for norms and residual streams.
# Evaluated at compile time by `crates/poem-compiler/build.rs` into static Rust
# `PatternSpec` tables (zero `.piepack`, zero runtime Starlark on `wasm32`).

load("//lib/elemwise.poem", "gated_residual_add", "res_blend", "residual_add")
load("//lib/mlp.poem", "gating", "glu")
load(
    "//lib/norm.poem",
    "layernorm",
    "layernorm_no_scale",
    "norm_gate",
    "rmsnorm",
    "rmsnorm_gated",
    "rmsnorm_no_scale",
    "rmsnorm_per_head",
    "rmsnorm_per_head_plus_one",
    "rmsnorm_plus_one",
)

W = 64

def _norm(p, x, wname, plus_one):
    w = p.weight(wname, [W])
    eps = p.any_f32()
    if plus_one:
        return rmsnorm_plus_one(x, w, eps)
    return rmsnorm(x, w, eps)

# ---------------------------------------------------------------------------
# 1. fused.rmsnorm (Row / Per-Head / Grouped, plus_one / scaled / bare)
#    Explicitly traces Row and Head(d) axes so ReduceAxis::Stride(_) never
#    matches — zero `.when(...)` predicate required!
# ---------------------------------------------------------------------------
def _pat_rmsnorm(kind):
    def trace(p):
        x = p.rows("x", W)
        eps = p.f32("eps")
        if kind == "plus_one_row":
            y = rmsnorm_plus_one(x, p.weight("weight", [W]), eps)
        elif kind == "plus_one_head":
            y = rmsnorm_per_head_plus_one(x, p.weight("weight", [W]), p.u32("d"), eps)
        elif kind == "scaled_row":
            y = rmsnorm(x, p.weight("weight", [W]), eps)
        elif kind == "scaled_head":
            y = rmsnorm_per_head(x, p.weight("weight", [W]), p.u32("d"), eps)
        else:
            y = rmsnorm_no_scale(x, p.u32("d"), eps)
        p.export("y", y)
    return trace

def _pat_rmsnorm_bare_row(p):
    x = p.rows("x", W)
    xf = ops.elemwise.cast(x, dtype.f32)
    sq = ops.elemwise.mul(xf, xf)
    ss = ops.elemwise.reduce_sum_row(sq)
    inv_w = ops.elemwise.fill(ss, p.any_f32())
    ms = ops.elemwise.mul(ss, inv_w)
    eps_v = ops.elemwise.fill(ms, p.f32("eps"))
    r = ops.elemwise.rsqrt(ops.elemwise.add(ms, eps_v))
    y = ops.elemwise.cast(ops.elemwise.mul(xf, r), dtype.bf16)
    p.export("y", y)

pattern_def(
    symbol = "fused.rmsnorm",
    patterns = [
        _pat_rmsnorm("plus_one_row"),
        _pat_rmsnorm("plus_one_head"),
        _pat_rmsnorm("scaled_row"),
        _pat_rmsnorm("scaled_head"),
        _pat_rmsnorm("bare_head"),
        _pat_rmsnorm_bare_row,
    ],
    ins = ["x", "weight"],
    outs = ["y"],
    priority = 20,
)

# ---------------------------------------------------------------------------
# 2. fused.rmsnorm_gated
# ---------------------------------------------------------------------------
def _pat_rmsnorm_gated(weighted, act):
    def trace(p):
        p.free("value")
        p.free("axis")
        x = p.rows("x", W)
        gate = p.rows("gate", W)
        w = p.weight("weight", [W], precision = dtype.f32) if weighted else None
        y = rmsnorm_gated(x, gate, w, W, 1e-5, act)
        p.export("y", y)
    return trace

pattern_def(
    symbol = "fused.rmsnorm_gated",
    patterns = [
        _pat_rmsnorm_gated(True, "silu"),
        _pat_rmsnorm_gated(True, "sigmoid"),
        _pat_rmsnorm_gated(False, "silu"),
        _pat_rmsnorm_gated(False, "sigmoid"),
    ],
    ins = ["x", "gate", "weight"],
    outs = ["y"],
    priority = 120,
)

# ---------------------------------------------------------------------------
# 3. fused.layernorm
# ---------------------------------------------------------------------------
def _pat_layernorm(weighted):
    def trace(p):
        p.free("value")
        x = p.rows("x", W)
        if weighted:
            y = layernorm(x, p.weight("weight", [W]), p.weight("bias", [W]), 1e-5)
        else:
            y = layernorm_no_scale(x, 1e-5)
        p.export("y", y)
    return trace

pattern_def(
    symbol = "fused.layernorm",
    patterns = [_pat_layernorm(True), _pat_layernorm(False)],
    ins = ["x", "weight", "bias"],
    outs = ["y"],
    priority = 130,
)

# ---------------------------------------------------------------------------
# 4. fused.norm_gate
# ---------------------------------------------------------------------------
def _pat_norm_gate(scaled, gated, next_plus_one):
    def trace(p):
        p.free("value")
        x = p.rows("x", W)
        scale = p.weight("scale", [W]) if scaled else None
        res = p.rows("res", W) if gated else None
        gate = p.weight("gate", [W], precision = dtype.f32) if gated else None
        if next_plus_one != None:
            next_w = p.weight("next_weight", [W])
            y, z = norm_gate(
                x, scale, res, gate, 1e-5, 1.0, (next_w, 1e-5), next_plus_one = next_plus_one
            )
            p.export("y", y)
            p.export("z", z)
        else:
            y = norm_gate(x, scale, res, gate, 1e-5, 1.0, None)
            p.export("y", y)
    return trace

pattern_def(
    symbol = "fused.norm_gate",
    patterns = [
        _pat_norm_gate(True, True, False),
        _pat_norm_gate(True, True, True),
        _pat_norm_gate(False, True, False),
        _pat_norm_gate(False, True, True),
        _pat_norm_gate(True, True, None),
        _pat_norm_gate(False, True, None),
        _pat_norm_gate(True, False, None),
    ],
    ins = ["x", "scale", "res", "gate", "next_weight"],
    outs = ["y", "z"],
    priority = 110,
)

# ---------------------------------------------------------------------------
# 5. fused.res_blend & fused.res_blend_rmsnorm (0..=12 closed blocks)
# ---------------------------------------------------------------------------
_BLOCK_NAMES = ["b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9", "b10", "b11"]

def _pat_res_blend(k, with_norm):
    def trace(p):
        p.free("value")
        prefix = p.rows("prefix", W)
        blocks = [p.rows(name, W) for name in _BLOCK_NAMES[:k]]
        h = res_blend(prefix, blocks, p.weight("norm", [W]), 1e-5, p.weight("proj", [W]))
        if with_norm:
            p.name("h", h)
            y = rmsnorm(h, p.weight("weight", [W]), 1e-5)
            p.export("y", y)
        else:
            p.export("y", h)
    return trace

pattern_def(
    symbol = "fused.res_blend_rmsnorm",
    patterns = [_pat_res_blend(k, True) for k in range(len(_BLOCK_NAMES) + 1)],
    ins = ["prefix", "norm", "proj", "weight"],
    outs = ["y"],
    priority = 40,
)

pattern_def(
    symbol = "fused.res_blend",
    patterns = [_pat_res_blend(k, False) for k in range(len(_BLOCK_NAMES) + 1)],
    ins = ["prefix", "norm", "proj"],
    outs = ["y"],
    priority = 30,
)

# ---------------------------------------------------------------------------
# 6. fused.residual_add (gated_lane, gated_row, plain)
# ---------------------------------------------------------------------------
def _pat_res_add_gated_lane(p):
    r_in = p.rows("y", W)
    g = p.tensor("g", ["lanes", W], dtype.f32)
    x = p.rows("x", W)
    lanes = p.indices("lane_of_row")
    p.export("y_out", gated_residual_add(r_in, g, x, lanes))

def _pat_res_add_gated_row(p):
    r_in = p.rows("y", W)
    g = p.rows("g", W)
    x = p.rows("x", W)
    p.export("y_out", gated_residual_add(r_in, g, x, None))

def _pat_res_add_plain(p):
    x = p.rows("x", W)
    y = p.rows("y", W)
    p.export("y_out", residual_add(x, y))

pattern_def(
    symbol = "fused.residual_add",
    patterns = [_pat_res_add_gated_lane, _pat_res_add_gated_row, _pat_res_add_plain],
    ins = ["x", "y", "g", "lane_of_row"],
    outs = ["y_out"],
    priority = 370,
)

# ---------------------------------------------------------------------------
# 7. fused.residual_add_rmsnorm
# ---------------------------------------------------------------------------
def _pat_residual_add_rmsnorm(plus_one):
    def trace(p):
        p.free("value")
        y_out = residual_add(p.rows("x", W), p.rows("y", W))
        p.export("y_out", y_out)
        out = _norm(p, y_out, "weight", plus_one)
        p.export("out", out)
    return trace

pattern_def(
    symbol = "fused.residual_add_rmsnorm",
    patterns = [_pat_residual_add_rmsnorm(False), _pat_residual_add_rmsnorm(True)],
    ins = ["x", "y", "weight"],
    outs = ["y_out", "out"],
    priority = 380,
)

# ---------------------------------------------------------------------------
# 8. fused.rmsnorm_residual_add (width <= 8192 via declarative TensorReq)
# ---------------------------------------------------------------------------
def _pat_rmsnorm_residual_add(scaled, post_plus_one):
    def trace(p):
        p.free("value")
        x = p.rows("x", W)
        y = p.rows("y", W)
        t = rmsnorm(x, p.weight("weight", [W]), 1e-5)
        p.export("t", t)
        y_out = residual_add(t, y)
        p.export("y_out", y_out)
        row = y_out
        if scaled:
            row = ops.elemwise.scale(p.weight("s", [W]), row)
            p.export("scaled", row)
        if post_plus_one != None:
            out = _norm(p, row, "post_weight", post_plus_one)
            p.export("out", out)
    return trace

pattern_def(
    symbol = "fused.rmsnorm_residual_add",
    patterns = [
        _pat_rmsnorm_residual_add(True, False),
        _pat_rmsnorm_residual_add(True, True),
        _pat_rmsnorm_residual_add(False, False),
        _pat_rmsnorm_residual_add(False, True),
        _pat_rmsnorm_residual_add(True, None),
        _pat_rmsnorm_residual_add(False, None),
    ],
    ins = ["x", "y", "weight", "s", "post_weight"],
    outs = ["t", "y_out", "scaled", "out"],
    require = {"t": req(max_cols = 8192)},
    priority = 620,
)

# ---------------------------------------------------------------------------
# 9. fused.residual_add_rmsnorm_matmul
# ---------------------------------------------------------------------------
def _pat_residual_add_rmsnorm_matmul(plus_one):
    def trace(p):
        p.free("value")
        y_out = residual_add(p.rows("x", W), p.rows("y", W))
        p.export("y_out", y_out)
        out = _norm(p, y_out, "weight", plus_one)
        p.export("out", out)
        z = ops.linear.matmul(out, p.weight("w", [W, W]))
        p.export("z", z)
    return trace

pattern_def(
    symbol = "fused.residual_add_rmsnorm_matmul",
    patterns = [_pat_residual_add_rmsnorm_matmul(False), _pat_residual_add_rmsnorm_matmul(True)],
    ins = ["x", "y", "weight", "w"],
    outs = ["y_out", "out", "z"],
    priority = 390,
)

# ---------------------------------------------------------------------------
# 10. fused.residual_add_rmsnorm_matmul_swiglu_matmul
# ---------------------------------------------------------------------------
def _pat_residual_add_rmsnorm_mlp(plus_one):
    def trace(p):
        p.free("value")
        p.free("width")
        y_out = residual_add(p.rows("x", W), p.rows("y", W))
        p.export("y_out", y_out)
        out = _norm(p, y_out, "weight", plus_one)
        p.export("out", out)
        packed = ops.linear.matmul(out, p.weight("gate_up", [2 * W, W]))
        p.name("packed", packed)
        h = glu(packed, gating.swiglu(), W, None, None, None)
        p.name("h", h)
        z = ops.linear.matmul(h, p.weight("down", [W, W]))
        p.export("z", z)
    return trace

pattern_def(
    symbol = "fused.residual_add_rmsnorm_matmul_swiglu_matmul",
    patterns = [_pat_residual_add_rmsnorm_mlp(False), _pat_residual_add_rmsnorm_mlp(True)],
    ins = ["x", "y", "weight", "gate_up", "down"],
    outs = ["y_out", "out", "z"],
    priority = 610,
)
