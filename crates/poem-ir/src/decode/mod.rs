//! Pure-math composite span decoders (`models/lib/*.poem` expansions).
//!
//! Separated from [`crate::ops`] so IR op definitions stay pure and compact.

pub mod attn;
pub mod elemwise;
pub mod linear;
pub mod ssm;

pub use attn::{SinkMatch, decode_sink, decode_sink_prefix};
pub use elemwise::{
    GatedResidualAddMatch, LayernormMatch, NormGateMatch, NormGateNext, ResBlendMatch,
    RmsnormGatedMatch, RmsnormMatch, SinusoidMatch, decode_add_bias, decode_gated_residual_add,
    decode_layernorm, decode_layernorm_prefix, decode_norm_gate, decode_norm_gate_prefix,
    decode_res_blend, decode_res_blend_prefix, decode_residual_add, decode_rmsnorm,
    decode_rmsnorm_gated, decode_rmsnorm_gated_prefix, decode_rmsnorm_ops_prefix,
    decode_rmsnorm_prefix, decode_sinusoid, decode_sinusoid_prefix,
};
pub use linear::{GluMatch, decode_glu, decode_glu_prefix};
pub use ssm::{GdnGatesMatch, gdn_gates_of, gdn_gates_of_slices};
