# Shared algebraic fusion patterns for Hyper-Connections (mHC / Engram).

W = 64

# ---------------------------------------------------------------------------
# 1. fused.hc_fold_pre
# ---------------------------------------------------------------------------
def _pat_hc_fold_pre(p):
    p.free("value")
    p.free("width")
    p.free("axis")
    streams = ops.elemwise.hc_fold(
        p.rows("x", W),
        p.rows("residual", 4 * W),
        p.rows("post_in", 4),
        p.rows("comb_in", 16),
    )
    p.export("folded", streams)
    normed = ops.elemwise.hc_rmsnorm_f32(streams, p.f32("mix_eps"))
    p.name("normed", normed)
    mixes = ops.elemwise.hc_project(normed, p.weight("plane", [24, 4 * W]), 4)
    p.name("mixes", mixes)
    x, post, comb = ops.elemwise.hc_gates(
        mixes, streams, p.weight("scale", [3]), p.weight("base", [24]), 4, 1e-6, 2.0, 20
    )
    p.name("pre", x)
    p.export("post", post)
    p.export("comb", comb)
    y = ops.elemwise.rmsnorm(x, p.weight("weight", [W]), 1e-5)
    p.export("y", y)

pattern_def(
    symbol = "fused.hc_fold_pre",
    patterns = [_pat_hc_fold_pre],
    ins = ["x", "residual", "post_in", "comb_in", "plane", "scale", "base", "weight"],
    outs = ["folded", "post", "comb", "y"],
    priority = 240,
)

# ---------------------------------------------------------------------------
# 2. fused.hc_pre
# ---------------------------------------------------------------------------
def _pat_hc_pre(p):
    p.free("value")
    p.free("width")
    p.free("axis")
    streams = p.rows("streams", 4 * W)
    normed = ops.elemwise.hc_rmsnorm_f32(streams, p.f32("mix_eps"))
    p.name("normed", normed)
    mixes = ops.elemwise.hc_project(normed, p.weight("plane", [24, 4 * W]), 4)
    p.name("mixes", mixes)
    x, post, comb = ops.elemwise.hc_gates(
        mixes, streams, p.weight("scale", [3]), p.weight("base", [24]), 4, 1e-6, 2.0, 20
    )
    p.name("x", x)
    p.export("post", post)
    p.export("comb", comb)
    y = ops.elemwise.rmsnorm(x, p.weight("weight", [W]), 1e-5)
    p.export("y", y)

pattern_def(
    symbol = "fused.hc_pre",
    patterns = [_pat_hc_pre],
    ins = ["streams", "plane", "scale", "base", "weight"],
    outs = ["post", "comb", "y"],
    priority = 230,
)

# ---------------------------------------------------------------------------
# 3. fused.hc_gates_norm
# ---------------------------------------------------------------------------
def _pat_hc_gates_norm(p):
    p.free("value")
    p.free("width")
    p.free("axis")
    mixes = p.tensor("mixes", ["tokens", 24], dtype.f32)
    streams = p.rows("streams", 4 * W)
    x, post, comb = ops.elemwise.hc_gates(
        mixes, streams, p.weight("scale", [3]), p.weight("base", [24]), 4, 1e-6, 2.0, 20
    )
    p.name("x", x)
    p.export("post", post)
    p.export("comb", comb)
    y = ops.elemwise.rmsnorm(x, p.weight("weight", [W]), 1e-5)
    p.export("y", y)

pattern_def(
    symbol = "fused.hc_gates_norm",
    patterns = [_pat_hc_gates_norm],
    ins = ["mixes", "streams", "scale", "base", "weight"],
    outs = ["post", "comb", "y"],
    priority = 200,
)

# ---------------------------------------------------------------------------
# 4. fused.hc_gates (combined Sinkhorn or independent)
# ---------------------------------------------------------------------------
def _pat_hc_gates_combined(p):
    p.free("value")
    p.free("width")
    p.free("axis")
    mixes = p.tensor("mixes", ["tokens", 24], dtype.f32)
    streams = p.rows("streams", 4 * W)
    x, post, comb = ops.elemwise.hc_gates(
        mixes, streams, p.weight("scale", [3]), p.weight("base", [24]), 4, 1e-6, 2.0, 20
    )
    p.export("x", x)
    p.export("post", post)
    p.export("comb", comb)

def _pat_hc_gates_independent(p):
    p.free("value")
    p.free("width")
    p.free("axis")
    mixes = p.tensor("mixes", ["tokens", 8], dtype.f32)
    streams = p.rows("streams", 4 * W)
    x, post, comb = ops.elemwise.hc_gates_independent(
        mixes, streams, p.weight("scale", [2]), p.weight("base", [8]), 4, 1e-6, 2.0
    )
    p.export("x", x)
    p.export("post", post)
    p.export("comb", comb)

pattern_def(
    symbol = "fused.hc_gates",
    patterns = [_pat_hc_gates_combined, _pat_hc_gates_independent],
    ins = ["mixes", "streams", "scale", "base"],
    outs = ["x", "post", "comb"],
    priority = 190,
)

# ---------------------------------------------------------------------------
# 5. fused.hc_norm_project (ROCm) & fused.hc_prenorm_project (CUDA)
# ---------------------------------------------------------------------------
def _pat_hc_norm_project(p):
    p.free("value")
    normed = ops.elemwise.hc_rmsnorm_f32(p.rows("streams", W), p.f32("eps"))
    mixes = ops.elemwise.hc_project(normed, p.weight("weight", [24, W]), 4)
    p.export("mixes", mixes)

pattern_def(
    symbol = "fused.hc_norm_project",
    patterns = [_pat_hc_norm_project],
    ins = ["streams", "weight"],
    outs = ["mixes"],
    priority = 350,
)

def _pat_hc_prenorm_project(p):
    p.free("value")
    normed = ops.elemwise.hc_rmsnorm_f32(p.rows("streams", W), p.f32("eps"))
    p.name("normed", normed)
    mixes = ops.elemwise.hc_project(normed, p.weight("weight", [24, W]), 4)
    p.export("mixes", mixes)

pattern_def(
    symbol = "fused.hc_prenorm_project",
    patterns = [_pat_hc_prenorm_project],
    ins = ["streams", "weight"],
    outs = ["mixes"],
    priority = 210,
)

# ---------------------------------------------------------------------------
# 6. fused.hc_rmsnorm_f32
# ---------------------------------------------------------------------------
def _pat_hc_rmsnorm_f32(p):
    p.free("value")
    y = ops.elemwise.hc_rmsnorm_f32(p.rows("streams", W), p.f32("eps"))
    p.export("y", y)

pattern_def(
    symbol = "fused.hc_rmsnorm_f32",
    patterns = [_pat_hc_rmsnorm_f32],
    ins = ["streams"],
    outs = ["y"],
    priority = 180,
)

# ---------------------------------------------------------------------------
# 7. fused.hc_collapse
# ---------------------------------------------------------------------------
def _pat_hc_collapse(p):
    p.free("axis")
    p.free("value")
    mixes = p.tensor("mixes", ["tokens", 4], dtype.f32)
    streams = p.rows("streams", 4 * W)
    y = ops.elemwise.hc_collapse(
        mixes, streams, p.weight("scale", [1]), p.weight("base", [4]), 4, p.f32("hc_eps")
    )
    p.export("y", y)

pattern_def(
    symbol = "fused.hc_collapse",
    patterns = [_pat_hc_collapse],
    ins = ["mixes", "streams", "scale", "base"],
    outs = ["y"],
    priority = 170,
)

# ---------------------------------------------------------------------------
# 8. fused.hc_fold
# ---------------------------------------------------------------------------
def _pat_hc_fold(p):
    p.free("value")
    p.free("width")
    y = ops.elemwise.hc_fold(
        p.rows("x", W),
        p.rows("streams", 4 * W),
        p.rows("post_mix", 4),
        p.rows("comb_mix", 16),
    )
    p.export("y", y)

pattern_def(
    symbol = "fused.hc_fold",
    patterns = [_pat_hc_fold],
    ins = ["x", "streams", "post_mix", "comb_mix"],
    outs = ["y"],
    priority = 160,
)

# ---------------------------------------------------------------------------
# 9. fused.hc_mix
# ---------------------------------------------------------------------------
def _pat_hc_mix(p):
    p.free("axis")
    p.free("value")
    gates = p.rows("gates", 4 * W)
    normed = p.rows("normed", 4 * W)
    y = ops.elemwise.hc_mix(gates, normed, 4)
    p.export("y", y)

pattern_def(
    symbol = "fused.hc_mix",
    patterns = [_pat_hc_mix],
    ins = ["gates", "normed"],
    outs = ["y"],
    priority = 500,
)

# ---------------------------------------------------------------------------
# 10. fused.hc_inject
# ---------------------------------------------------------------------------
def _pat_hc_inject(p):
    p.free("width")
    p.free("value")
    o = p.rows("o", W)
    gates = p.rows("gates", 4)
    hyper = p.rows("hyper", 4 * W)
    y = ops.elemwise.hc_inject(o, gates, 4, hyper)
    p.export("y", y)

pattern_def(
    symbol = "fused.hc_inject",
    patterns = [_pat_hc_inject],
    ins = ["o", "gates", "hyper"],
    outs = ["y"],
    priority = 490,
)
