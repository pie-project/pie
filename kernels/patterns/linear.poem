# Shared algebraic fusion patterns for dense linear projections and GLUs.

load("//lib/elemwise.poem", "add_bias")
load("//lib/mlp.poem", "gating", "glu")

W = 64

# ---------------------------------------------------------------------------
# 1. fused.matmul_swiglu_matmul
# ---------------------------------------------------------------------------
def _pat_matmul_swiglu_matmul(p):
    p.free("width")
    packed = ops.linear.matmul(p.rows("act", W), p.weight("gate_up", [2 * W, W]))
    p.name("packed", packed)
    h = glu(packed, gating.swiglu(), W, None, None, None)
    p.name("h", h)
    y = ops.linear.matmul(h, p.weight("down", [W, W]))
    p.export("y", y)

pattern_def(
    symbol = "fused.matmul_swiglu_matmul",
    patterns = [_pat_matmul_swiglu_matmul],
    ins = ["act", "gate_up", "down"],
    outs = ["y"],
    priority = 600,
)

# ---------------------------------------------------------------------------
# 2. fused.matmul_glu (default form: geglu_tanh + swiglu; form "geglu_tanh")
# ---------------------------------------------------------------------------
def _pat_matmul_glu(act):
    def trace(p):
        p.free("width")
        p.free("value")
        packed = ops.linear.matmul(p.rows("act", W), p.weight("w", [2 * W, W]))
        p.name("packed", packed)
        y = glu(packed, act, W, None, None, None)
        p.export("y", y)
    return trace

pattern_def(
    symbol = "fused.matmul_glu",
    patterns = [_pat_matmul_glu(gating.geglu_tanh()), _pat_matmul_glu(gating.swiglu())],
    ins = ["act", "w"],
    outs = ["y"],
    priority = 590,
)

pattern_def(
    symbol = "fused.matmul_glu",
    form = "geglu_tanh",
    patterns = [_pat_matmul_glu(gating.geglu_tanh())],
    ins = ["act", "w"],
    outs = ["y"],
    priority = 590,
)

# ---------------------------------------------------------------------------
# 3. fused.glu (all 4 activations, packed or separate, optional limit/weights)
# ---------------------------------------------------------------------------
def _pat_glu(act, act_kind, packed, weighted, limit):
    def trace(p):
        p.free("width")
        p.free("value")
        if packed:
            if weighted:
                x = p.tensor("packed", ["tokens2", 2 * W], dtype.bf16)
            else:
                x = p.rows("packed", 2 * W)
            up = None
            inter = W
        else:
            x = p.rows("gate", W)
            up = p.rows("up", W)
            inter = None
        w = p.tensor("weights", ["tokens", 2], dtype.f32) if weighted else None
        y = glu(x, act, inter, up, w, limit)
        p.export("y", y)
    return trace

_GLU_ACTS = [
    ("swiglu", gating.swiglu()),
    ("swiglu_alpha", gating.swiglu_alpha(1.702)),
    ("geglu_tanh", gating.geglu_tanh()),
    ("situ_cap", gating.situ(2.0, up_cap = 10.0)),
    ("situ", gating.situ(2.0, up_cap = None)),
]

_GLU_ALTS = []
for _weighted in [True, False]:
    for _packed in [True, False]:
        for _limit in [7.0, None]:
            for _kind, _act in _GLU_ACTS:
                if _limit != None and _kind not in ["swiglu", "swiglu_alpha"]:
                    continue
                if _weighted and not _packed:
                    continue
                _GLU_ALTS.append(_pat_glu(_act, _kind, _packed, _weighted, _limit))

pattern_def(
    symbol = "fused.glu",
    patterns = _GLU_ALTS,
    ins = ["packed", "gate", "up", "weights"],
    outs = ["y"],
    priority = 550,
)

# ---------------------------------------------------------------------------
# 4. fused.matmul_softcap
# ---------------------------------------------------------------------------
def _pat_matmul_softcap(p):
    y = ops.linear.lm_head(p.rows("act", W), p.weight("w", [W, W]))
    p.name("y", y)
    scaled = ops.elemwise.mul_scalar(p.f32("inv_cap"), y)
    p.name("scaled", scaled)
    t = ops.elemwise.tanh(scaled)
    p.name("tanh", t)
    y_out = ops.elemwise.mul_scalar(p.f32("cap"), t)
    p.export("y_out", y_out)

pattern_def(
    symbol = "fused.matmul_softcap",
    patterns = [_pat_matmul_softcap],
    ins = ["act", "w"],
    outs = ["y_out"],
    priority = 540,
)

# ---------------------------------------------------------------------------
# 5. fused.matmul_bias
# ---------------------------------------------------------------------------
def _pat_matmul_bias(p):
    y = ops.linear.matmul(p.rows("act", W), p.weight("w", [W, W]))
    p.name("y", y)
    y_out = add_bias(p.weight("bias", [W]), y)
    p.export("y_out", y_out)

pattern_def(
    symbol = "fused.matmul_bias",
    patterns = [_pat_matmul_bias],
    ins = ["act", "w", "bias"],
    outs = ["y_out"],
    priority = 440,
)

# ---------------------------------------------------------------------------
# 6. fused.matmul_moe_route
#    Explicitly traces Softmax, Sigmoid (renormalize True/False), and
#    SqrtSoftplus (renormalize True/False) — zero `.when(...)` closure!
# ---------------------------------------------------------------------------
def _pat_matmul_moe_route(score):
    def trace(p):
        logits = ops.linear.matmul(p.rows("act", W), p.weight("w", [W, W]))
        p.name("logits", logits)
        for field in ["experts", "top_k", "bias", "scale", "hint", "scaling", "renormalize"]:
            p.free(field)
        routes, weights = ops.linear.moe_route(
            logits, W, 8, score, None, None, None, None, None
        )
        p.export("routes", routes)
        p.export("weights", weights)
    return trace

pattern_def(
    symbol = "fused.matmul_moe_route",
    patterns = [
        _pat_matmul_moe_route(routing.softmax()),
        _pat_matmul_moe_route(routing.sigmoid(renormalize = False, scaling = 1.0)),
        _pat_matmul_moe_route(routing.sqrt_softplus(renormalize = False, scaling = 1.0)),
    ],
    ins = ["act", "w"],
    outs = ["routes", "weights"],
    priority = 410,
)

# ---------------------------------------------------------------------------
# 7. fused.matmul_split_rows
# ---------------------------------------------------------------------------
def _pat_matmul_split_rows(p):
    y = ops.linear.matmul(p.rows("act", W), p.weight("w", [2 * W, W]))
    p.name("y", y)
    left, right = ops.gather.split_rows(y, W // 2)
    p.free("width")
    p.export("left", left)
    p.export("right", right)

pattern_def(
    symbol = "fused.matmul_split_rows",
    patterns = [_pat_matmul_split_rows],
    ins = ["act", "w"],
    outs = ["left", "right"],
    priority = 400,
)
