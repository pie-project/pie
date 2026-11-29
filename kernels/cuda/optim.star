# CUDA backend optimization manifest (`kernels/cuda/optim.star`).
# Compiled at `cargo build` time by `crates/poem-compiler/build.rs` into static
# Rust `KernelSpec` tables (`OUT_DIR/builtin_kernels.rs`) — zero `.piepack`.

TARGET = "cuda"

# Stage "pre": multi-op macro fusions run before `poem-loop` anchored contractions.
for sym, form, uncond, no_alias in [
    ("fused.qkv_fused_qknorm_rope_vnorm_write", "padded", False, False),
    ("fused.moe_mega", "", False, False),
    ("fused.moe_experts", "", False, False),
    ("fused.moe_select_glu", "", False, False),
    ("fused.matmul_moe_route", "", False, False),
    ("fused.norm_rope_last_append", "rows", False, False),
    ("fused.lse_sink", "", False, True),
    ("fused.pool_attention", "", False, False),
    ("fused.pool_compress", "", False, False),
    ("fused.mla_prefill_expanded", "", False, False),
    ("fused.norm_rope_pair", "", False, False),
    ("fused.index_topk_rope", "", False, False),
    ("fused.hc_prenorm_project", "", False, False),
    ("fused.hc_gates_norm", "", False, False),
    ("fused.res_blend_rmsnorm", "", False, False),
    ("fused.hc_fold_pre", "", False, False),
    ("fused.hc_pre", "", False, False),
    ("fused.hc_gates", "", True, False),
    ("fused.hc_collapse", "", True, False),
    ("fused.hc_fold", "", True, False),
    ("fused.hc_rmsnorm_f32", "", True, False),
    ("fused.hc_mix", "", True, False),
    ("fused.hc_inject", "", True, False),
    ("fused.gate_sigmoid_mul", "", True, False),
    ("fused.modulate", "", True, False),
    ("fused.moe_bias_sum", "", True, False),
    ("fused.mla_latents_rope", "", False, False),
    ("fused.mla_latents", "", False, False),
    ("fused.merge_lse", "", False, False),
    ("fused.index_layernorm_rope", "", False, False),
    ("fused.index_rope", "", False, False),
    ("fused.gdn_gates", "", True, False),
]:
    optim(
        symbol = sym,
        target = TARGET,
        form = form,
        stage = "pre",
        unconditional = uncond,
        forbids_aliasing = no_alias,
    )

# Stage "post_anchor": runs after `annotate_anchors` and before `annotate_chains`.
# `unconditional = False` because `residual_rmsnorm` declines when `!rows_vec`
# or `width <= 256`, descending to its unconditional `PostChain` children
# (`fused.residual_add` + `fused.rmsnorm`).
optim(
    symbol = "fused.residual_add_rmsnorm",
    target = TARGET,
    stage = "post_anchor",
    unconditional = False,
    inplace = {"y_out": "y"},
)

# Standalone unpacked GLU runs after `annotate_anchors` (so packed `[gate|up]`
# matmuls still fuse into contraction epilogues) and before `annotate_chains`
# (so unpacked SwiGLU/GeGLU uses the vectorized hand kernel rather than a
# synthesized `expf` region, matching `main` where `Linear::Glu` was not in
# `chain::lowers`). Under `--no-kernels`, `poem-loop` still synthesizes it.
optim(
    symbol = "fused.glu",
    target = TARGET,
    stage = "post_anchor",
    unconditional = True,
)

# Stage "post_chain": leaf algebraic fallbacks + non-GLU `matmul_split_rows`.
# Runs after `annotate_anchors` and `annotate_chains` so synthesized contraction
# epilogues and row chains claim fused regions first while standalone ops get
# unconditional fast kernels (and `fused.glu` beats `matmul_split_rows` via
# maximal-munch on quantized packed GLUs).
optim(
    symbol = "fused.matmul_split_rows",
    target = TARGET,
    stage = "post_chain",
    unconditional = False,
)

for sym, inplace in [
    ("fused.residual_add", {"y_out": "y"}),
    ("fused.softcap", None),
    ("fused.clamp", None),
    ("fused.standardize", None),
    ("fused.snake", None),
    ("fused.ple_gate", None),
    ("fused.relu2", None),
    ("fused.moe_sigmoid_gate_add", None),
    ("fused.add_bias", None),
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
