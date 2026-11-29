# Portable GPU backend optimization manifest (`kernels/gpu/optim.star`),
# shared by `engine-vulkan` and `engine-wgpu` (including `wasm32` browser builds
# linked with zero Starlark runtime).

TARGET = "gpu"

for sym, inplace in [
    ("fused.gdn_gates", None),
    ("fused.add_bias", None),
    ("fused.residual_add", {"y_out": "y"}),
    ("fused.glu", None),
    ("fused.layernorm", None),
    ("fused.rmsnorm_gated", None),
    ("fused.res_blend", None),
    ("fused.rmsnorm", None),
]:
    optim(
        symbol = sym,
        target = TARGET,
        stage = "pre",
        unconditional = True,
        inplace = inplace,
    )
