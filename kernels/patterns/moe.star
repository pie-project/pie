# Shared algebraic fusion patterns for Mixture-of-Experts (MoE) MLPs.

W = 64

def _moe_select(p, x, bank_name, bias_name, routes, kind):
    if kind == 0:
        return ops.linear.moe_matmul_select(x, p.weight(bank_name, [W, W, W]), routes, W, None)
    elif kind == 1:
        return ops.linear.moe_matmul_select(
            x, p.weight(bank_name, [W, W, W]), routes, W, p.weight(bias_name, [W, W])
        )
    elif kind == 2:
        return ops.linear.moe_matmul_select(
            x, p.weight(bank_name, [W, W, W], precision = dtype.u4g64), routes, W, None
        )
    elif kind == 3:
        return ops.linear.moe_matmul_select(
            x, p.weight(bank_name, [W, W, W], precision = dtype.nvfp4a4), routes, W, None
        )
    else:
        return ops.linear.moe_matmul_select(
            x, p.weight(bank_name, [W, W, W], precision = dtype.mxfp4a8), routes, W, None
        )

def _moe_glu(packed, glu_kind):
    half = W // 2
    if glu_kind == 0:
        return ops.linear.glu(packed, gating.swiglu(), half, None, None, None)
    elif glu_kind == 1:
        return ops.linear.glu(packed, gating.swiglu(), half, None, None, 7.0)
    elif glu_kind == 3:
        return ops.linear.glu(packed, gating.geglu_tanh(), half, None, None, None)
    elif glu_kind == 4:
        return ops.linear.glu(packed, gating.situ(2.0, up_cap = None), half, None, None, None)
    elif glu_kind == 6:
        return ops.linear.glu(packed, gating.situ(2.0, up_cap = 10.0), half, None, None, None)
    elif glu_kind == 5:
        return ops.linear.relu2(packed)
    else:
        return ops.linear.glu(packed, gating.swiglu_alpha(1.702), half, None, None, 7.0)

# ---------------------------------------------------------------------------
# 1. fused.moe_mega
# ---------------------------------------------------------------------------
def _pat_moe_mega(w4a8, first, clamped, gated):
    def trace(p):
        p.free("width")
        p.free("value")
        p.free("top_k")
        x = p.rows("x", W)
        routes = p.tensor("routes", ["tokens", W], dtype.i32)
        weights = p.tensor("weights", ["tokens", W], dtype.f32)
        kind = 4 if w4a8 else 0
        packed = _moe_select(p, x, "bank", "bias", routes, kind)
        p.name("packed", packed)
        hidden = ops.linear.glu(
            packed,
            gating.swiglu(),
            W // 2,
            None,
            weights if first else None,
            7.0 if clamped else None,
        )
        p.name("hidden", hidden)
        routed = _moe_select(p, hidden, "down", "down_bias", routes, kind)
        p.name("routed", routed)
        if first:
            p.export("y", ops.linear.moe_sum_add(routed, p.rows("shared", W)))
            return
        summed = ops.linear.moe_weighted_sum(routed, weights)
        if gated:
            p.name("summed", summed)
            y = ops.linear.moe_sigmoid_gate_add(summed, p.rows("shared", W), p.rows("gate", W))
            p.export("y", y)
        else:
            p.export("y", summed)
    return trace

_MOE_MEGA_FORMS = [
    (True, True, True, False),
    (False, False, False, True),
    (False, False, False, False),
    (False, False, True, True),
    (False, False, True, False),
    (False, True, True, False),
]

pattern_def(
    symbol = "fused.moe_mega",
    patterns = [_pat_moe_mega(a, b, c, d) for (a, b, c, d) in _MOE_MEGA_FORMS],
    ins = ["x", "bank", "down", "routes", "weights", "shared", "gate"],
    outs = ["y"],
    priority = 580,
)

# ---------------------------------------------------------------------------
# 2. fused.moe_experts
# ---------------------------------------------------------------------------
def _pat_moe_experts(sel_kind, down_kind, glu_kind, gated, normed):
    def trace(p):
        p.free("width")
        p.free("value")
        p.free("top_k")
        x = p.rows("x", W)
        routes = p.tensor("routes", ["tokens", W], dtype.i32)
        packed = _moe_select(p, x, "bank", "bias", routes, sel_kind)
        p.name("packed", packed)
        hidden = _moe_glu(packed, glu_kind)
        p.name("hidden", hidden)
        routed = _moe_select(p, hidden, "down", "down_bias", routes, down_kind)
        p.name("routed", routed)
        if normed:
            scale = p.weight("route_scale", [W])
            routed = ops.elemwise.norm_gate(routed, scale, None, None, 1e-5, 1.0, None)
            p.name("normed", routed)
        weights = p.tensor("weights", ["tokens", W], dtype.f32)
        summed = ops.linear.moe_weighted_sum(routed, weights)
        if gated:
            p.name("summed", summed)
            y = ops.linear.moe_sigmoid_gate_add(summed, p.rows("shared", W), p.rows("gate", W))
            p.export("y", y)
        else:
            p.export("y", summed)
    return trace

def _pat_moe_experts_dsv4(p):
    p.free("width")
    p.free("value")
    p.free("top_k")
    x = p.rows("x", W)
    routes = p.tensor("routes", ["tokens", W], dtype.i32)
    packed = _moe_select(p, x, "bank", "bias", routes, 4)
    p.name("packed", packed)
    weights = p.tensor("weights", ["tokens", W], dtype.f32)
    hidden = ops.linear.glu(packed, gating.swiglu(), W // 2, None, weights, 7.0)
    p.name("hidden", hidden)
    routed = _moe_select(p, hidden, "down", "down_bias", routes, 4)
    p.name("routed", routed)
    p.export("y", ops.linear.moe_sum_add(routed, p.rows("shared", W)))

_MOE_EXPERT_LEGS = [(s, d) for s in range(3) for d in range(3)] + [(3, 3), (4, 4)]
_MOE_EXPERT_ALTS = []
for _s, _d in _MOE_EXPERT_LEGS:
    for _g in range(7):
        for _gated, _normed in [(True, False), (False, False), (False, True)]:
            _MOE_EXPERT_ALTS.append(_pat_moe_experts(_s, _d, _g, _gated, _normed))
_MOE_EXPERT_ALTS.append(_pat_moe_experts_dsv4)

pattern_def(
    symbol = "fused.moe_experts",
    patterns = _MOE_EXPERT_ALTS,
    ins = ["x", "bank", "bias", "down", "down_bias", "routes", "weights", "shared", "gate", "route_scale"],
    outs = ["y"],
    priority = 570,
)

# ---------------------------------------------------------------------------
# 3. fused.moe_select_glu
# ---------------------------------------------------------------------------
def _pat_moe_select_glu(sel_kind, glu_kind):
    def trace(p):
        p.free("width")
        p.free("value")
        p.free("top_k")
        x = p.rows("x", W)
        routes = p.tensor("routes", ["tokens", W], dtype.i32)
        packed = _moe_select(p, x, "bank", "bias", routes, sel_kind)
        p.name("packed", packed)
        if glu_kind == 4:
            y = ops.linear.relu2(packed)
        else:
            y = _moe_glu(packed, glu_kind)
        p.export("y", y)
    return trace

_MOE_SEL_ALTS = []
for _s in range(3):
    for _g in range(5):
        _MOE_SEL_ALTS.append(_pat_moe_select_glu(_s, _g))

pattern_def(
    symbol = "fused.moe_select_glu",
    patterns = _MOE_SEL_ALTS,
    ins = ["x", "bank", "bias", "routes"],
    outs = ["y"],
    priority = 560,
)

# ---------------------------------------------------------------------------
# 4. fused.moe_sigmoid_gate_add
# ---------------------------------------------------------------------------
def _pat_moe_sigmoid_gate_add(gate_w):
    def trace(p):
        y = ops.linear.moe_sigmoid_gate_add(
            p.rows("routed", W), p.rows("shared", W), p.rows("gate", gate_w)
        )
        p.export("y", y)
    return trace

pattern_def(
    symbol = "fused.moe_sigmoid_gate_add",
    patterns = [_pat_moe_sigmoid_gate_add(1), _pat_moe_sigmoid_gate_add(W)],
    ins = ["routed", "shared", "gate"],
    outs = ["y"],
    priority = 65,
)

# ---------------------------------------------------------------------------
# 5. fused.moe_bias_sum
# ---------------------------------------------------------------------------
def _pat_moe_bias_sum(p):
    p.free("vocab")
    x = p.rows("x", W)
    bias = p.weight("bias", [W, W])
    routes = p.tensor("routes", ["tokens", W], dtype.i32)
    weights = p.tensor("weights", ["tokens", W], dtype.f32)
    p.export("y", ops.linear.moe_bias_sum(x, bias, routes, weights))

pattern_def(
    symbol = "fused.moe_bias_sum",
    patterns = [_pat_moe_bias_sum],
    ins = ["x", "bias", "routes", "weights"],
    outs = ["y"],
    priority = 50,
)
