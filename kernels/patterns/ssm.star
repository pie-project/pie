# Shared algebraic fusion patterns for State-Space Models (GDN / Mamba).

load("//lib/ssm.poem", "gdn_gates")

W = 64

# ---------------------------------------------------------------------------
# 1. fused.gdn_gates
# ---------------------------------------------------------------------------
def _pat_gdn_gates(p):
    p.free("width")
    gates = gdn_gates(
        p.rows("ba", 2 * W), p.weight("dt_bias", [W]), p.weight("a_log", [W])
    )
    p.export("gates", gates)

pattern_def(
    symbol = "fused.gdn_gates",
    patterns = [_pat_gdn_gates],
    ins = ["ba", "dt_bias", "a_log"],
    outs = ["gates"],
    priority = 420,
)

# ---------------------------------------------------------------------------
# 2. fused.gdn_step
# ---------------------------------------------------------------------------
def _pat_gdn_step(p):
    p.free("width")
    qkvz = p.rows("qkvz", 4 * W)
    qkv, z = ops.gather.split_rows(qkvz, W)
    p.export("qkv", qkv)
    p.export("z", z)
    conv = ops.ssm.causal_conv1d_dilated(
        qkv,
        p.weight("conv_weight", [W, W]),
        p.cache("conv_state"),
        p.u32("conv_width"),
        p.u32("dilation"),
    )
    p.name("conv", conv)
    gates = gdn_gates(
        p.rows("ba", 2 * W), p.weight("dt_bias", [W]), p.weight("a_log", [W])
    )
    p.name("gates", gates)
    y = ops.ssm.gated_delta(
        conv,
        z,
        gates,
        p.cache("state"),
        p.u32("k_heads"),
        p.u32("v_heads"),
        p.u32("k_dim"),
        p.u32("v_dim"),
    )
    p.export("y", y)

pattern_def(
    symbol = "fused.gdn_step",
    patterns = [_pat_gdn_step],
    ins = ["qkvz", "conv_weight", "conv_state", "ba", "dt_bias", "a_log", "state"],
    outs = ["qkv", "z", "y"],
    priority = 340,
)
