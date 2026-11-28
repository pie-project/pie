//! Step-boundary `.piepack` hot-swap validator (`ReloadPiepack`) enforcing
//! Poem 3.0 Phase 4 invariants:
//!
//! 1. **Identical weight `LayoutReq`**: No mid-flight weight repacking or
//!    device/host residency migration across a live reload.
//! 2. **Bounded Arena growth**: Re-carved `new_arena_bytes <= current_arena_bytes`
//!    so no live VRAM reservation reallocates mid-flight.
//! 3. **Selective Graph bucket re-arming**: Only CUDA Graph buckets whose
//!    active `Cover` bindings changed need recapture.
//! 4. **`NumericsClass` cache invalidation**: Returns the bumped
//!    `cover_fingerprint` (`PackDigest::to_hex()`) so strict-deterministic
//!    prefix caches invalidate cleanly without blocking disaggregated KV wire
//!    transfers.

use std::collections::BTreeMap;
use std::fmt;

use poem_ir::{Def, LayoutReq, PackDigest, Piepack, Trace};

/// Snapshot of a currently loaded shard's `.piepack` state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedPackState {
    pub digest: PackDigest,
    pub arena_bytes: u64,
    /// Per-parameter weight layout requirements active on the loaded shard.
    pub param_layouts: BTreeMap<u32, LayoutReq>,
    /// Active Graph buckets currently armed on the shard.
    pub armed_buckets: Vec<u32>,
}

/// Proposed reload plan evaluated at a step boundary before committing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReloadPlan {
    pub new_digest: PackDigest,
    pub new_arena_bytes: u64,
    /// Buckets that must be recaptured (empty if digest unchanged).
    pub buckets_to_rearm: Vec<u32>,
    /// New `NumericsClass.cover_fingerprint` to install on the shard.
    pub cover_fingerprint: String,
}

/// Why a step-boundary `ReloadPiepack` was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReloadError {
    LayoutReqChanged {
        param: u32,
        current: LayoutReq,
        proposed: LayoutReq,
    },
    ArenaExceeded {
        current_bytes: u64,
        proposed_bytes: u64,
    },
    PackEncode(String),
}

impl fmt::Display for ReloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReloadError::LayoutReqChanged {
                param,
                current,
                proposed,
            } => write!(
                f,
                "ReloadPiepack refused: param {param} layout changed from {current:?} to {proposed:?} \
                 (mid-flight weight repacking is forbidden)"
            ),
            ReloadError::ArenaExceeded {
                current_bytes,
                proposed_bytes,
            } => write!(
                f,
                "ReloadPiepack refused: re-carved arena ({proposed_bytes} B) exceeds current \
                 allocation ({current_bytes} B)"
            ),
            ReloadError::PackEncode(why) => write!(f, "ReloadPiepack pack error: {why}"),
        }
    }
}

impl std::error::Error for ReloadError {}

/// Extracts the effective per-param [`LayoutReq`] map from `trace.covers`.
#[must_use]
pub fn param_layouts_of(trace: &Trace) -> BTreeMap<u32, LayoutReq> {
    let mut out = BTreeMap::new();
    for cover in &trace.covers {
        for cand in &cover.candidates {
            for &(idx, req) in &cand.layout_reqs {
                if let Some(&v) = cover.ins.get(usize::from(idx))
                    && let Some(Def::Weight(param)) =
                        trace.values.get(v.0 as usize).map(|d| &d.def)
                {
                    out.insert(*param, req);
                }
            }
        }
    }
    out
}

/// Validates a step-boundary `ReloadPiepack` transition from `current` to
/// `(proposed_trace, proposed_pack, proposed_arena_bytes)`.
pub fn validate_reload(
    current: &LoadedPackState,
    proposed_trace: &Trace,
    proposed_pack: &Piepack,
    proposed_arena_bytes: u64,
) -> Result<ReloadPlan, ReloadError> {
    let new_digest = proposed_pack
        .digest()
        .map_err(|e| ReloadError::PackEncode(e.to_string()))?;

    // Invariant 1: Identical weight LayoutReq across all params.
    let proposed_layouts = param_layouts_of(proposed_trace);
    for (&param, &cur_req) in &current.param_layouts {
        let next_req = proposed_layouts
            .get(&param)
            .copied()
            .unwrap_or(LayoutReq::Natural);
        if cur_req != next_req {
            return Err(ReloadError::LayoutReqChanged {
                param,
                current: cur_req,
                proposed: next_req,
            });
        }
    }
    for (&param, &next_req) in &proposed_layouts {
        let cur_req = current
            .param_layouts
            .get(&param)
            .copied()
            .unwrap_or(LayoutReq::Natural);
        if cur_req != next_req {
            return Err(ReloadError::LayoutReqChanged {
                param,
                current: cur_req,
                proposed: next_req,
            });
        }
    }

    // Invariant 2: Bounded Arena footprint.
    if proposed_arena_bytes > current.arena_bytes {
        return Err(ReloadError::ArenaExceeded {
            current_bytes: current.arena_bytes,
            proposed_bytes: proposed_arena_bytes,
        });
    }

    // Invariant 3: Selective Graph bucket re-arming.
    let buckets_to_rearm = if new_digest == current.digest {
        Vec::new()
    } else {
        current.armed_buckets.clone()
    };

    // Invariant 4: Deterministic NumericsClass.cover_fingerprint bump.
    Ok(ReloadPlan {
        new_digest,
        new_arena_bytes: proposed_arena_bytes,
        buckets_to_rearm,
        cover_fingerprint: new_digest.to_hex(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::{
        Binding, BindingId, Cover, Def, Dim, Dtype, ExecCapability, Node, Platform, Realization,
        RealizeGuard, RuntimeInput, Ty, ValueDecl, ValueId,
    };

    fn trace_with_layout(req: Option<LayoutReq>) -> Trace {
        let ty = Ty::Tensor {
            shape: vec![Dim::Tokens, Dim::Const(64)],
            dtype: Dtype::Bf16,
        };
        let mut covers = Vec::new();
        if let Some(r) = req {
            covers.push(Cover {
                span: 0..1,
                children: vec![],
                ins: vec![ValueId(0), ValueId(1)],
                outs: vec![ValueId(2)],
                candidates: vec![Realization {
                    guard: RealizeGuard::Unconditional,
                    mode: ExecCapability::CaptureSafe,
                    binding: Binding::Pack(BindingId(0)),
                    aliases: vec![],
                    layout_reqs: vec![(1, r)],
                    synth: None,
                    cost_us: 1.0,
                }],
            });
        }
        Trace {
            name: "reload_test".into(),
            platform: Platform::Cuda,
            params: vec![],
            caches: vec![],
            values: vec![
                ValueDecl {
                    def: Def::Input(RuntimeInput::Tokens),
                    ty: ty.clone(),
                },
                ValueDecl {
                    def: Def::Weight(0),
                    ty: ty.clone(),
                },
                ValueDecl {
                    def: Def::Op(0),
                    ty,
                },
            ],
            nodes: vec![Node {
                op: poem_ir::Elemwise::Act {
                    s: None,
                    x: ValueId(0),
                    act: poem_ir::ActFn::Silu,
                    scale: None,
                    x_out: ValueId(2),
                }
                .into(),
                guard: poem_ir::Guard::Always,
                layer: None,
            }],
            outputs: vec![],
            drafter: None,
            facts: Default::default(),
            inputs: vec![],
            covers,
        }
    }

    #[test]
    fn reload_enforces_layout_arena_and_fingerprint_invariants() {
        let mut pack_v1 = Piepack::new("cuda-sm89");
        pack_v1.push_binding(
            "fused.v1",
            ExecCapability::CaptureSafe,
            2.0,
            vec![(1, LayoutReq::DeviceResident)],
            vec![],
            false,
        );
        let d1 = pack_v1.digest().unwrap();

        let current = LoadedPackState {
            digest: d1,
            arena_bytes: 4096,
            param_layouts: [(0, LayoutReq::DeviceResident)].into_iter().collect(),
            armed_buckets: vec![1, 4, 16],
        };

        let mut pack_v2 = Piepack::new("cuda-sm89");
        pack_v2.push_binding(
            "fused.v2_faster",
            ExecCapability::CaptureSafe,
            1.2,
            vec![(1, LayoutReq::DeviceResident)],
            vec![],
            false,
        );

        // 1. Valid hot-swap (same LayoutReq, arena <= 4096).
        let t_ok = trace_with_layout(Some(LayoutReq::DeviceResident));
        let plan = validate_reload(&current, &t_ok, &pack_v2, 3072).expect("valid reload");
        assert_ne!(plan.new_digest, d1);
        assert_eq!(plan.buckets_to_rearm, vec![1, 4, 16]);
        assert_eq!(plan.cover_fingerprint, plan.new_digest.to_hex());

        // 2. Arena growth rejected.
        let err = validate_reload(&current, &t_ok, &pack_v2, 8192).expect_err("arena exceeded");
        assert!(matches!(err, ReloadError::ArenaExceeded { .. }));

        // 3. LayoutReq change rejected (mid-flight weight repack forbidden).
        let t_bad_layout = trace_with_layout(Some(LayoutReq::U4g64Tiled));
        let err = validate_reload(&current, &t_bad_layout, &pack_v2, 3072)
            .expect_err("layout change refused");
        assert!(matches!(err, ReloadError::LayoutReqChanged { param: 0, .. }));
    }
}
