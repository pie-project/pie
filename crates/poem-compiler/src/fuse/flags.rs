//! One profile flag per fused op a rule forms: `fuse.<name>` holds where the
//! chip runs the fused kernel rather than its primitives. A backend registers
//! flags only for the rules it holds, so a profile can turn one off but never
//! on a fusion the backend lacks.

use poem_ir::KernelSpec;
use profile::{Profile, Registry};

use super::select::CompiledCatalog;

macro_rules! flags {
    ($($ty:ident = $id:literal => $kernel:literal,)*) => {
        $(
            #[derive(Clone, Copy, Debug, PartialEq, Eq, profile::Decision)]
            #[decision(id = $id, flag, tune = engine)]
            #[doc = concat!("Whether `", $kernel, "` replaces its primitives.")]
            pub struct $ty;
        )*

        /// Every flag as `(profile id, fused kernel)`.
        pub const ALL: &[(&str, &str)] = &[$(($id, $kernel)),*];

        /// Register a flag, on by default, for each built-in fused op `specs` hold.
        pub fn register(registry: &mut Registry, specs: &[KernelSpec]) {
            for spec in specs {
                if spec.symbol.starts_with("fused.") {
                    assert!(
                        ALL.iter().any(|(_, k)| *k == spec.symbol.as_str()),
                        "`{}` has no `fuse.*` flag",
                        spec.symbol
                    );
                }
            }
            $(
                if specs.iter().any(|spec| spec.symbol == $kernel) {
                    registry.add_defaulting::<$ty>("true");
                }
            )*
        }
    };
}

flags! {
    QkvFusedQknormRopeVnormWrite = "fuse.qkv_fused_qknorm_rope_vnorm_write" => "fused.qkv_fused_qknorm_rope_vnorm_write",
    RmsnormResidualAdd = "fuse.rmsnorm_residual_add" => "fused.rmsnorm_residual_add",
    ResidualAddRmsnorm = "fuse.residual_add_rmsnorm" => "fused.residual_add_rmsnorm",
    ResidualAdd = "fuse.residual_add" => "fused.residual_add",
    LayerScaleAdd = "fuse.layer_scale_add" => "fused.layer_scale_add",
    ResidualAddRmsnormMatmul = "fuse.residual_add_rmsnorm_matmul" => "fused.residual_add_rmsnorm_matmul",
    ResidualAddRmsnormMatmulSwigluMatmul = "fuse.residual_add_rmsnorm_matmul_swiglu_matmul" => "fused.residual_add_rmsnorm_matmul_swiglu_matmul",
    RmsnormResidualAddRmsnormMatmulGluMatmul = "fuse.rmsnorm_residual_add_rmsnorm_matmul_glu_matmul" => "fused.rmsnorm_residual_add_rmsnorm_matmul_glu_matmul",
    MatmulSwigluMatmul = "fuse.matmul_swiglu_matmul" => "fused.matmul_swiglu_matmul",
    MatmulGlu = "fuse.matmul_glu" => "fused.matmul_glu",
    Glu = "fuse.glu" => "fused.glu",
    MoeMega = "fuse.moe_mega" => "fused.moe_mega",
    MoeExperts = "fuse.moe_experts" => "fused.moe_experts",
    MoeSelectGlu = "fuse.moe_select_glu" => "fused.moe_select_glu",
    LoraShrinkExpand = "fuse.lora_shrink_expand" => "fused.lora_shrink_expand",
    MatmulSoftcap = "fuse.matmul_softcap" => "fused.matmul_softcap",
    Softcap = "fuse.softcap" => "fused.softcap",
    MlaLatentsRope = "fuse.mla_latents_rope" => "fused.mla_latents_rope",
    MlaLatents = "fuse.mla_latents" => "fused.mla_latents",
    HcMix = "fuse.hc_mix" => "fused.hc_mix",
    HcInject = "fuse.hc_inject" => "fused.hc_inject",
    Clamp = "fuse.clamp" => "fused.clamp",
    L2Clip = "fuse.l2_clip" => "fused.l2_clip",
    MessageMix = "fuse.message_mix" => "fused.message_mix",
    Standardize = "fuse.standardize" => "fused.standardize",
    Snake = "fuse.snake" => "fused.snake",
    PleGate = "fuse.ple_gate" => "fused.ple_gate",
    MatmulBias = "fuse.matmul_bias" => "fused.matmul_bias",
    AddBias = "fuse.add_bias" => "fused.add_bias",
    GdnGates = "fuse.gdn_gates" => "fused.gdn_gates",
    MatmulMoeRoute = "fuse.matmul_moe_route" => "fused.matmul_moe_route",
    MatmulSplitRows = "fuse.matmul_split_rows" => "fused.matmul_split_rows",
    NormRope = "fuse.norm_rope" => "fused.norm_rope",
    HcNormProject = "fuse.hc_norm_project" => "fused.hc_norm_project",
    SsmGdnStep = "fuse.gdn_step" => "fused.gdn_step",
    QGateKNormRopeAppend = "fuse.q_gate_norm_rope_append" => "fused.q_gate_norm_rope_append",
    NormRopeLastAppend = "fuse.norm_rope_last_append" => "fused.norm_rope_last_append",
    PoolCompress = "fuse.pool_compress" => "fused.pool_compress",
    NormRopePair = "fuse.norm_rope_pair" => "fused.norm_rope_pair",
    IndexTopkRope = "fuse.index_topk_rope" => "fused.index_topk_rope",
    LseSink = "fuse.lse_sink" => "fused.lse_sink",
    Sink = "fuse.sink" => "fused.sink",
    SinkRows = "fuse.sink_rows" => "fused.sink_rows",
    PoolAttention = "fuse.pool_attention" => "fused.pool_attention",
    PoolAttentionFloored = "fuse.pool_attention_floored" => "fused.pool_attention_floored",
    MlaPrefillExpanded = "fuse.mla_prefill_expanded" => "fused.mla_prefill_expanded",
    HcPrenormProject = "fuse.hc_prenorm_project" => "fused.hc_prenorm_project",
    HcGatesNorm = "fuse.hc_gates_norm" => "fused.hc_gates_norm",
    HcGates = "fuse.hc_gates" => "fused.hc_gates",
    HcRmsnormF32 = "fuse.hc_rmsnorm_f32" => "fused.hc_rmsnorm_f32",
    HcCollapse = "fuse.hc_collapse" => "fused.hc_collapse",
    GateSigmoidMul = "fuse.gate_sigmoid_mul" => "fused.gate_sigmoid_mul",
    Hadamard = "fuse.hadamard" => "fused.hadamard",
    Relu2 = "fuse.relu2" => "fused.relu2",
    MulScalar = "fuse.mul_scalar" => "fused.mul_scalar",
    MulRounded = "fuse.mul_rounded" => "fused.mul_rounded",
    ScaleRounded = "fuse.scale_rounded" => "fused.scale_rounded",
    AddScaledRounded = "fuse.add_scaled_rounded" => "fused.add_scaled_rounded",
    SiluScaled = "fuse.silu_scaled" => "fused.silu_scaled",
    MoeSigmoidGateAdd = "fuse.moe_sigmoid_gate_add" => "fused.moe_sigmoid_gate_add",
    Modulate = "fuse.modulate" => "fused.modulate",
    MoeBiasSum = "fuse.moe_bias_sum" => "fused.moe_bias_sum",
    HcFold = "fuse.hc_fold" => "fused.hc_fold",
    MergeLse = "fuse.merge_lse" => "fused.merge_lse",
    IndexLayernormRope = "fuse.index_layernorm_rope" => "fused.index_layernorm_rope",
    IndexRope = "fuse.index_rope" => "fused.index_rope",
    ResBlendRmsnorm = "fuse.res_blend_rmsnorm" => "fused.res_blend_rmsnorm",
    ResBlend = "fuse.res_blend" => "fused.res_blend",
    NormGate = "fuse.norm_gate" => "fused.norm_gate",
    Layernorm = "fuse.layernorm" => "fused.layernorm",
    RmsnormGated = "fuse.rmsnorm_gated" => "fused.rmsnorm_gated",
    Rmsnorm = "fuse.rmsnorm" => "fused.rmsnorm",
    HcFoldPre = "fuse.hc_fold_pre" => "fused.hc_fold_pre",
    HcPre = "fuse.hc_pre" => "fused.hc_pre",
    HcFoldPreShifted = "fuse.hc_fold_pre_shifted" => "fused.hc_fold_pre_shifted",
    HcPreShifted = "fuse.hc_pre_shifted" => "fused.hc_pre_shifted",
}

/// Filters `catalog` to specs whose `fuse.*` flag is enabled in `profile`
/// (user drop-in symbols outside [`ALL`] stay enabled by default).
#[must_use]
pub fn on(profile: &Profile, catalog: &CompiledCatalog) -> CompiledCatalog {
    catalog.filtered(|spec| is_enabled(profile, &spec.symbol))
}

/// Returns `true` when `symbol` is enabled under `profile`.
#[must_use]
pub fn is_enabled(profile: &Profile, symbol: &str) -> bool {
    match ALL.iter().find(|(_, kernel)| *kernel == symbol) {
        Some((id, _)) => profile.flag(id) == Some(true),
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pattern_has_a_flag_and_every_flag_a_pattern() {
        let all_pats = crate::kernels::all_builtin_patterns();
        let pats: Vec<&str> = all_pats.iter().map(|p| p.symbol.as_str()).collect();
        let flagged: Vec<&str> = ALL.iter().map(|(_, k)| *k).collect();
        for k in &pats {
            assert!(flagged.contains(k), "pattern `{k}` has no `fuse.*` flag");
        }
        for k in &flagged {
            assert!(pats.contains(k), "flag for `{k}` names no built-in pattern");
        }
        for (id, kernel) in ALL {
            assert_eq!(id.strip_prefix("fuse."), kernel.rsplit('.').next());
            assert!(
                kernel.starts_with("fused."),
                "`{kernel}` does not start with `fused.`"
            );
        }
    }

    #[test]
    fn a_backend_registers_what_it_ships_and_a_profile_may_turn_it_off() {
        let cat = crate::kernels::catalog_for_symbols(&[
            "fused.residual_add_rmsnorm",
            "fused.matmul_swiglu_matmul",
        ]);
        let mut r = Registry::new("toy", &[], &["rows"]);
        register(&mut r, &cat.specs);
        let labels = |p: &Profile| {
            on(p, &cat)
                .specs
                .into_iter()
                .map(|s| s.symbol)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            labels(&r.defaults()),
            ["fused.residual_add_rmsnorm", "fused.matmul_swiglu_matmul"]
        );
        let p = r
            .load_user("api = 1\nfuse = [\"residual_add_rmsnorm\"]\n", "chip.toml")
            .expect("reads");
        assert_eq!(labels(&p), ["fused.residual_add_rmsnorm"]);
        let refused = r.load_user("api = 1\nfuse = [\"matmul_bias\"]\n", "chip.toml");
        assert!(
            refused.is_err(),
            "a chip cannot turn on a kernel its backend does not ship"
        );
    }
}
