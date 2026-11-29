# ROCm backend optimization manifest (`kernels/rocm/optim.star`).

TARGET = "rocm"

# Multi-op fusions (stage = "pre").
for sym, form, uncond, no_alias, inplace in [
    ("fused.qkv_fused_qknorm_rope_vnorm_write", "", False, False, None),
    ("fused.rmsnorm_residual_add", "", True, False, {"y_out": "y"}),
    ("fused.residual_add_rmsnorm_matmul", "", False, True, None),
    ("fused.residual_add_rmsnorm_matmul_swiglu_matmul", "", False, True, None),
    ("fused.residual_add_rmsnorm", "", True, False, {"y_out": "y"}),
    ("fused.matmul_glu", "geglu_tanh", False, False, None),
    ("fused.matmul_softcap", "", False, False, None),
    ("fused.mla_latents_rope", "", False, False, None),
    ("fused.mla_latents", "", False, False, None),
    ("fused.merge_lse", "", False, False, None),
    ("fused.index_layernorm_rope", "", False, False, None),
    ("fused.index_rope", "", False, False, None),
    ("fused.gdn_gates", "", True, False, None),
    ("fused.matmul_bias", "", False, False, None),
    ("fused.matmul_swiglu_matmul", "", False, False, None),
    ("fused.moe_experts", "", False, False, None),
    ("fused.norm_rope", "first", False, False, None),
    ("fused.hc_norm_project", "", False, False, None),
    ("fused.gdn_step", "", False, False, None),
    ("fused.q_gate_norm_rope_append", "written", False, False, None),
]:
    optim(
        symbol = sym,
        target = TARGET,
        form = form,
        stage = "pre",
        unconditional = uncond,
        forbids_aliasing = no_alias,
        inplace = inplace,
    )

# Leaf algebraic fallbacks (stage = "post_chain").
for sym, inplace in [
    ("fused.residual_add", {"y_out": "y"}),
    ("fused.softcap", None),
    ("fused.hc_mix", None),
    ("fused.hc_inject", None),
    ("fused.clamp", None),
    ("fused.standardize", None),
    ("fused.ple_gate", None),
    ("fused.hc_rmsnorm_f32", None),
    ("fused.hc_gates", None),
    ("fused.hc_collapse", None),
    ("fused.hc_fold", None),
    ("fused.gate_sigmoid_mul", None),
    ("fused.relu2", None),
    ("fused.moe_sigmoid_gate_add", None),
    ("fused.modulate", None),
    ("fused.moe_bias_sum", None),
    ("fused.add_bias", None),
    ("fused.glu", None),
    ("fused.layernorm", None),
    ("fused.rmsnorm_gated", None),
    ("fused.norm_gate", None),
    ("fused.res_blend", None),
    ("fused.rmsnorm", None),
]:
    optim(
        symbol = sym,
        target = TARGET,
        stage = "post_chain",
        unconditional = True,
        inplace = inplace,
    )
