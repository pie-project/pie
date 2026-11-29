//! Declarative kernel pattern & backend optimization specifications (N6.0).
//!
//! Replaces `.piepack` binary serialization with static Rust `PatternSpec` and
//! `KernelSpec` tables generated at compile time by `build.rs` from
//! `kernels/patterns/*.star` and `kernels/<backend>/optim.star`, overlaid at
//! startup with user drop-ins under `$PIE_HOME/kernels/`.
//!
//! Zero Starlark runtime dependency in `poem-ir` (100% `wasm32`-clean).

use serde::{Deserialize, Serialize};

use crate::cover::{BindingAbi, BoundAttr, LayoutReq};
use crate::trace::Trace;
use crate::value::{Dtype, ValueId};

/// Declarative physical tensor constraints for one canonical slot in a
/// [`KernelSpec`], replacing ad-hoc `.when(...)` closures without a custom VM.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorReq {
    /// Required element dtype (e.g. `Dtype::Bf16`).
    pub dtype: Option<Dtype>,
    /// Whether the input row tensor must have contiguous unit-stride layout
    /// (verified against `ViewLayout` before `CoverSelect`).
    pub contiguous: bool,
    /// Required column-width alignment (`width % align_cols == 0`).
    pub align_cols: Option<u32>,
    /// Maximum supported column width (`width <= max_cols`).
    pub max_cols: Option<u32>,
    /// Required equality between this slot's column width and a bound `u32` attr.
    pub cols_eq_attr: Option<String>,
    /// Required divisibility of this slot's column width by a bound `u32` attr.
    pub cols_mod_attr: Option<String>,
    /// Required backing dtype when the slot binds a `Def::Cache` row.
    pub cache_dtype: Option<Dtype>,
}

/// One traced algebraic pattern alternative inside a [`PatternSpec`].
///
/// Built by tracing real `.poem` functions over typed pattern holes (`p.rows`,
/// `p.weight`, `p.cache`, `p.f32`, `p.u32`, `p.export`, `p.const_*`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatternAlt {
    /// Small mathematical trace over pattern holes and sentinel attributes.
    pub trace: Trace,
    /// Named values (`(hole_or_export_name, template_value_id)`).
    pub names: Vec<(String, ValueId)>,
    /// Exported output `ValueId`s (may be read outside the matched span).
    pub exports: Vec<ValueId>,
    /// Sentinel attributes: `(name, is_f32, sentinel_bits)`.
    pub attrs: Vec<(String, bool, u32)>,
    /// Compile-time constants stamped on this alternative (`p.const_*`).
    pub consts: Vec<(String, BoundAttr)>,
    /// Struct field names matched as wildcards (only where unconstrained).
    pub free: Vec<String>,
    /// Per-alternative declarative physical tensor constraints.
    #[serde(default)]
    pub require: Vec<(String, TensorReq)>,
    /// Pairs of bound `u32` attrs `(half, full)` requiring `half * 2 == full`
    /// (e.g. `("span", "d")` on non-scaled partial RoPE in `qkv_fused`).
    #[serde(default)]
    pub half_attrs: Vec<(String, String)>,
}

/// Compilation pipeline stage at which a backend [`KernelSpec`] runs.
///
/// Replaces hardcoded engine-side symbol partition lists (`multi_kernels`,
/// `residual_rules`, `leaf_kernels`) so engines stay 100% blind to
/// optimization names.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KernelStage {
    /// Multi-op macro fusions run before `poem-loop` anchored contractions.
    #[default]
    Pre,
    /// Mid-pipeline fusions run after `annotate_anchors` and before
    /// `annotate_chains` (e.g. `fused.residual_add_rmsnorm` on CUDA).
    PostAnchor,
    /// Standalone algebraic / leaf fusions run after `annotate_chains` so
    /// larger synthesized regions claim chains first while standalone ops get
    /// fast unconditional kernels.
    PostChain,
}

/// Shared algebraic pattern catalog entry (`kernels/patterns/*.star`).
///
/// Written ONCE across all backends; defines canonical `BoundCall` slot order
/// (`ins`, `outs`, `attrs`) and one or more traced [`PatternAlt`]s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatternSpec {
    pub symbol: String,
    pub form: String,
    /// Tie-break priority when two patterns cover identical node counts
    /// (higher wins; default derived from catalog order).
    pub priority: u32,
    pub ins: Vec<String>,
    pub outs: Vec<String>,
    pub attrs: Vec<String>,
    /// Pattern-wide declarative physical tensor constraints.
    #[serde(default)]
    pub require: Vec<(String, TensorReq)>,
    pub alts: Vec<PatternAlt>,
}

/// Per-backend kernel realization specification (`kernels/<backend>/optim.star`).
///
/// Pairs a shared [`PatternSpec`] `(symbol, form)` with backend ABI, aliasing,
/// layout requirements, physical [`TensorReq`]s, and latency estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelSpec {
    pub symbol: String,
    pub form: String,
    pub target: String,
    pub priority: u32,
    #[serde(default)]
    pub stage: KernelStage,
    pub abi: BindingAbi,
    pub cost_us: f32,
    pub unconditional: bool,
    pub forbids_aliasing: bool,
    /// Slot-named in-place alias pairs `(out_slot, in_slot)`.
    pub inplace: Vec<(String, String)>,
    /// Slot-named physical layout requirements `(in_slot, LayoutReq)`.
    pub layout_reqs: Vec<(String, LayoutReq)>,
    /// Slot-named physical tensor constraints `(slot_name, TensorReq)`.
    pub require: Vec<(String, TensorReq)>,
    /// BLAKE3 hash of the implementation recipe / binary (for TP/EP consensus).
    pub impl_hash: [u8; 32],
}

impl KernelSpec {
    /// Default built-in realization spec for a symbol on `target`.
    #[must_use]
    pub fn builtin(target: impl Into<String>, symbol: impl Into<String>, form: impl Into<String>) -> Self {
        let symbol = symbol.into();
        let form = form.into();
        let target = target.into();
        let impl_hash = *blake3::hash(format!("{target}:{symbol}:{form}").as_bytes()).as_bytes();
        Self {
            symbol,
            form,
            target,
            priority: 0,
            stage: KernelStage::Pre,
            abi: BindingAbi::capture_safe(),
            cost_us: 20.0,
            unconditional: false,
            forbids_aliasing: false,
            inplace: Vec::new(),
            layout_reqs: Vec::new(),
            require: Vec::new(),
            impl_hash,
        }
    }
}

/// 32-byte BLAKE3 consensus digest of a post-`CoverSelect` execution plan
/// (`[(cover.span, symbol, call.digest, spec.impl_hash)]`).
///
/// Replaces `.piepack` `PackDigest`: homogeneous TP/EP ranks compare
/// `PlanDigest` so disk drift OR driver/SM capability filtering mismatches are
/// detected before launching collectives, while heterogeneous PP stages remain
/// independent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PlanDigest(pub [u8; 32]);

impl PlanDigest {
    /// Hex-encoded digest string (64 lowercase hex characters).
    #[must_use]
    pub fn to_hex(self) -> String {
        let mut s = String::with_capacity(64);
        for b in self.0 {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }
}

impl std::fmt::Display for PlanDigest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Post-`CoverSelect` TP/EP execution-plan consensus digest (`BLAKE3`).
///
/// Hashes `[(cover.span, symbol, call.digest, impl_hash)]` across the selected
/// covers of a trace so homogeneous TP/EP ranks detect disk drift or
/// SM/capability filtering divergence before launching collectives.
#[must_use]
pub fn plan_consensus_digest(trace: &Trace, specs: &[KernelSpec]) -> PlanDigest {
    let mut h = blake3::Hasher::new();
    h.update(&(trace.covers.len() as u32).to_le_bytes());
    for cover in &trace.covers {
        h.update(&cover.span.start.to_le_bytes());
        h.update(&cover.span.end.to_le_bytes());
        h.update(&(cover.candidates.len() as u32).to_le_bytes());
        for cand in &cover.candidates {
            match cand.binding {
                crate::cover::Binding::Pack(_) => {
                    h.update(&[1]);
                    if let Some(call) = &cand.call {
                        h.update(&(call.symbol.len() as u32).to_le_bytes());
                        h.update(call.symbol.as_bytes());
                        h.update(&call.digest().to_le_bytes());
                        if let Some(spec) = specs.iter().find(|s| s.symbol == call.symbol) {
                            h.update(&spec.impl_hash);
                        }
                    }
                }
                crate::cover::Binding::SynthRegion(key) => {
                    h.update(&[2]);
                    h.update(&key.to_le_bytes());
                }
                crate::cover::Binding::SynthAnchored(key) => {
                    h.update(&[3]);
                    h.update(&key.to_le_bytes());
                }
                crate::cover::Binding::SynthEpilogue(key) => {
                    h.update(&[4]);
                    h.update(&key.to_le_bytes());
                }
            }
        }
    }
    PlanDigest(*h.finalize().as_bytes())
}
