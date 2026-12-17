# Routed experts as Gemma 4's trunk and DiffusionGemma's store them: a
# router normed by `hidden^-0.5` and scaled per expert, the experts' GeGLU
# banks in modelopt's, Transformers' or MLX's spelling.

load("./codec.star", "read_bank", "read_fused", "read_tensor")

def read_routed(b, x, n, hidden):
    """Routed experts: modelopt's NVFP4 export expert by expert,
    Transformers' fused banks (plain or quantized), or MLX's `switch_glu`."""
    read = lambda w, name: read_tensor(b, w, name)
    count = x.gate.shape[0]
    b.read_expr(x.router_norm.w, src(n("router.scale")).scale(powf32(hidden, -0.5)))
    read(x.router, n("router.proj.weight"))
    read(x.per_expert_scale, n("router.per_expert_scale"))
    read(x.pre_ffw_norm_2.w, n("pre_feedforward_layernorm_2.weight"))
    read(x.post_ffw_norm_1.w, n("post_feedforward_layernorm_1.weight"))
    read(x.post_ffw_norm_2.w, n("post_feedforward_layernorm_2.weight"))
    fused = n("experts.gate_up_proj")
    fused_quantized = n("experts.gate_up_proj.weight")
    modelopt = has(n("experts.0.gate_proj.weight_scale"))
    # While probed, every spelling: the checkpoint holds one.
    probing = not b.reads_weights
    if probing or modelopt:
        e = lambda i, leg: n("experts.{}.{}_proj.weight".format(i, leg))
        for w, leg in [(x.gate, "gate"), (x.up, "up"), (x.down, "down")]:
            read_bank(b, w, [[e(i, leg)] for i in range(count)])
    if probing or (not modelopt and has(fused)):
        read_fused(b, [x.gate, x.up], fused, axis = 1)
        read(x.down, n("experts.down_proj"))
    if probing or (not modelopt and not has(fused) and has(fused_quantized)):
        read_fused(b, [x.gate, x.up], fused_quantized, axis = 1)
        read(x.down, n("experts.down_proj.weight"))
    if probing or (not modelopt and not has(fused) and not has(fused_quantized)):
        read(x.gate, n("experts.switch_glu.gate_proj.weight"))
        read(x.up, n("experts.switch_glu.up_proj.weight"))
        read(x.down, n("experts.switch_glu.down_proj.weight"))
