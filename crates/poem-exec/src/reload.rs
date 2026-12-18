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
use std::hash::{Hash, Hasher};

use poem_compiler::arena::{ArenaMap, Placement};
use poem_ir::{
    Binding, Def, Guard, KernelSpec, LayoutReq, PlanDigest, RealizeGuard, Trace,
    plan_consensus_digest,
};

/// Snapshot of a currently loaded shard's execution plan + schedule state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedPackState {
    pub digest: PlanDigest,
    /// Deterministic digest of `(plan_digest, trace.covers, arena, arena_forked, regions_fingerprint)`.
    pub schedule_hash: u64,
    pub arena_bytes: u64,
    /// Per-parameter weight layout requirements active on the loaded shard.
    pub param_layouts: BTreeMap<u32, LayoutReq>,
    /// Active Graph buckets currently armed on the shard.
    pub armed_buckets: Vec<u32>,
}

/// Proposed reload plan evaluated at a step boundary before committing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReloadPlan {
    pub new_digest: PlanDigest,
    pub new_schedule_hash: u64,
    pub new_arena_bytes: u64,
    /// Buckets that must be recaptured (empty iff plan, covers, regions, and arena layout are all unchanged).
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
                    && let Some(Def::Weight(param)) = trace.values.get(v.0 as usize).map(|d| &d.def)
                {
                    out.insert(*param, req);
                }
            }
        }
    }
    out
}

struct Fnv64(u64);

impl Fnv64 {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }
}

impl Hasher for Fnv64 {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        self.write_bytes(bytes);
    }
}

fn hash_guard(h: &mut Fnv64, g: &Guard) {
    match g {
        Guard::Always => h.write_u8(0),
        Guard::Fact(f) => {
            h.write_u8(1);
            h.write_u8(*f);
        }
        Guard::Not(inner) => {
            h.write_u8(2);
            hash_guard(h, inner);
        }
        Guard::And(a, b) => {
            h.write_u8(3);
            hash_guard(h, a);
            hash_guard(h, b);
        }
        Guard::Or(a, b) => {
            h.write_u8(4);
            hash_guard(h, a);
            hash_guard(h, b);
        }
    }
}

fn hash_arena(h: &mut Fnv64, arena: &ArenaMap) {
    h.write_u64(arena.bytes);
    h.write_u64(arena.placements.len() as u64);
    for p in &arena.placements {
        match p {
            Placement::Runtime(r) => {
                h.write_u8(1);
                r.hash(h);
            }
            Placement::Param(id) => {
                h.write_u8(2);
                h.write_u32(*id);
            }
            Placement::Bank(id) => {
                h.write_u8(9);
                h.write_u32(*id);
            }
            Placement::Cache(id) => {
                h.write_u8(3);
                h.write_u32(*id);
            }
            Placement::Arena {
                offset,
                bytes,
                width,
                dtype,
                ..
            } => {
                h.write_u8(4);
                h.write_u64(*offset);
                h.write_u64(*bytes);
                h.write_u64(*width);
                h.write_u8(*dtype as u8);
            }
            Placement::Alias(root) => {
                h.write_u8(5);
                h.write_u32(root.0);
            }
            Placement::Struct(kind) => {
                h.write_u8(6);
                h.write_u8(*kind as u8);
            }
            Placement::Capture { dtype, .. } => {
                h.write_u8(7);
                h.write_u8(*dtype as u8);
            }
            Placement::Elided => {
                h.write_u8(8);
            }
        }
    }
}

/// Deterministic digest covering the full executable schedule of a shard:
/// `.piepack` digest, every laminar [`poem_ir::Cover`] and its realizations,
/// the carved [`ArenaMap`] placements (including `arena_forked`), and the
/// loaded synthesized `Regions` fingerprint.
///
/// Any change to covers (e.g., adding `Binding::SynthRegion` covers without
/// altering `.piepack`), arena offsets, or loaded region kernels bumps this
/// digest so armed CUDA Graphs re-arm and `cover_fingerprint` invalidates.
#[must_use]
pub fn schedule_hash(
    plan_digest: PlanDigest,
    trace: &Trace,
    arena: &ArenaMap,
    arena_forked: Option<&ArenaMap>,
    regions_fingerprint: u64,
) -> u64 {
    let mut h = Fnv64::new();
    h.write_bytes(&plan_digest.0);
    h.write_u64(regions_fingerprint);
    h.write_u64(trace.covers.len() as u64);
    for cover in &trace.covers {
        h.write_u32(cover.span.start);
        h.write_u32(cover.span.end);
        h.write_u64(cover.children.len() as u64);
        for c in &cover.children {
            h.write_u32(c.0);
        }
        h.write_u64(cover.ins.len() as u64);
        for v in &cover.ins {
            h.write_u32(v.0);
        }
        h.write_u64(cover.outs.len() as u64);
        for v in &cover.outs {
            h.write_u32(v.0);
        }
        h.write_u64(cover.candidates.len() as u64);
        for cand in &cover.candidates {
            match &cand.guard {
                RealizeGuard::Unconditional => h.write_u8(0),
                RealizeGuard::StaticFact(g) => {
                    h.write_u8(1);
                    hash_guard(&mut h, g);
                }
                RealizeGuard::Dynamic { batch_dep } => {
                    h.write_u8(2);
                    h.write_u8(u8::from(*batch_dep));
                }
                RealizeGuard::BucketRange { min_rows, max_rows } => {
                    h.write_u8(3);
                    h.write_u32(*min_rows);
                    h.write_u32(max_rows.unwrap_or(u32::MAX));
                }
            }
            h.write_u8(u8::from(cand.may_decline));
            h.write_u64(cand.scratch.ephemeral_bytes);
            h.write_u64(cand.scratch.ephemeral_per_row_bytes);
            h.write_u64(cand.scratch.zeroed_bytes);
            h.write_u8(cand.mode as u8);
            match cand.binding {
                Binding::Pack(id) => {
                    h.write_u8(0);
                    h.write_u32(id.0);
                }
                Binding::SynthRegion(k) => {
                    h.write_u8(1);
                    h.write_u64(k);
                }
                Binding::SynthAnchored(k) => {
                    h.write_u8(2);
                    h.write_u64(k);
                }
                Binding::SynthEpilogue(k) => {
                    h.write_u8(3);
                    h.write_u64(k);
                }
            }
            h.write_u64(cand.aliases.len() as u64);
            for &(a, b) in &cand.aliases {
                h.write_u32(a.0);
                h.write_u32(b.0);
            }
            h.write_u64(cand.layout_reqs.len() as u64);
            for &(idx, req) in &cand.layout_reqs {
                h.write_u8(idx);
                h.write_u8(req as u8);
            }
            if let Some(synth) = &cand.synth {
                h.write_u8(1);
                h.write_u32(synth.width);
                h.write_u8(u8::from(synth.cache.is_some()));
                if let Some(c) = synth.cache {
                    h.write_u32(c.0);
                }
                h.write_u64(synth.reads.len() as u64);
                for r in &synth.reads {
                    h.write_u8(u8::from(r.by.is_some()));
                    if let Some(by) = r.by {
                        h.write_u32(by);
                    }
                    h.write_u32(r.from);
                }
            } else {
                h.write_u8(0);
            }
            h.write_u32(cand.cost_us.to_bits());
        }
    }
    hash_arena(&mut h, arena);
    if let Some(forked) = arena_forked {
        h.write_u8(1);
        hash_arena(&mut h, forked);
    } else {
        h.write_u8(0);
    }
    h.0
}

/// Validates a step-boundary schedule reload transition from `current` to
/// `(proposed_trace, proposed_specs, proposed_arena, proposed_arena_forked, proposed_regions_fingerprint)`.
pub fn validate_reload(
    current: &LoadedPackState,
    proposed_trace: &Trace,
    proposed_specs: &[KernelSpec],
    proposed_arena: &ArenaMap,
    proposed_arena_forked: Option<&ArenaMap>,
    proposed_regions_fingerprint: u64,
) -> Result<ReloadPlan, ReloadError> {
    let new_digest = plan_consensus_digest(proposed_trace, proposed_specs);

    // Invariant 1: Identical weight LayoutReq across all params (checking every
    // cover candidate so a later cover on the same param cannot shadow an
    // incompatible LayoutReq from an earlier cover).
    for cover in &proposed_trace.covers {
        for cand in &cover.candidates {
            for &(idx, next_req) in &cand.layout_reqs {
                if let Some(&v) = cover.ins.get(usize::from(idx))
                    && let Some(Def::Weight(param)) =
                        proposed_trace.values.get(v.0 as usize).map(|d| &d.def)
                {
                    let cur_req = current
                        .param_layouts
                        .get(param)
                        .copied()
                        .unwrap_or(LayoutReq::Natural);
                    if cur_req != next_req {
                        return Err(ReloadError::LayoutReqChanged {
                            param: *param,
                            current: cur_req,
                            proposed: next_req,
                        });
                    }
                }
            }
        }
    }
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

    // Invariant 2: Bounded Arena footprint.
    let proposed_arena_bytes = proposed_arena
        .bytes
        .max(proposed_arena_forked.map_or(0, |f| f.bytes));
    if proposed_arena_bytes > current.arena_bytes {
        return Err(ReloadError::ArenaExceeded {
            current_bytes: current.arena_bytes,
            proposed_bytes: proposed_arena_bytes,
        });
    }

    // Invariant 3: Re-arm whenever `.piepack`, `trace.covers`, synthesized
    // `Regions`, or `ArenaMap` offsets changed.
    let new_schedule_hash = schedule_hash(
        new_digest,
        proposed_trace,
        proposed_arena,
        proposed_arena_forked,
        proposed_regions_fingerprint,
    );
    let buckets_to_rearm =
        if new_digest == current.digest && new_schedule_hash == current.schedule_hash {
            Vec::new()
        } else {
            current.armed_buckets.clone()
        };

    // Invariant 4: Deterministic NumericsClass.cover_fingerprint bump combining
    // `.piepack` digest and full schedule digest.
    let cover_fingerprint = format!("{}:{new_schedule_hash:016x}", new_digest.to_hex());
    Ok(ReloadPlan {
        new_digest,
        new_schedule_hash,
        new_arena_bytes: proposed_arena_bytes,
        buckets_to_rearm,
        cover_fingerprint,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::{
        Binding, BindingId, Cover, Def, Dim, Dtype, ExecCapability, Node, Platform, Realization,
        RealizeGuard, RuntimeInput, Ty, ValueDecl, ValueId,
    };

    fn trace_with_layout(req: Option<LayoutReq>, sym: &str) -> Trace {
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
                    may_decline: false,
                    scratch: Default::default(),
                    aliases: vec![],
                    layout_reqs: vec![(1, r)],
                    synth: None,
                    call: Some(poem_ir::BoundCall {
                        symbol: sym.to_string(),
                        alt: 0,
                        ins: Box::new([Some(ValueId(0)), Some(ValueId(1))]),
                        outs: Box::new([Some(ValueId(2))]),
                        attrs: Box::new([]),
                    }),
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
                op: poem_ir::Elemwise::Unary {
                    x: ValueId(0),
                    op: poem_ir::UnaryOp::Silu,
                    y: ValueId(2),
                }
                .into(),
                guard: poem_ir::Guard::Always,
            }],
            outputs: vec![],
            drafter: None,
            facts: Default::default(),
            inputs: vec![],
            covers,
            cover_hints: vec![],
            banks: vec![],
            drafting: Default::default(),
            ragged_axes: vec![],
        }
    }

    fn dummy_arena(bytes: u64, offset: u64) -> ArenaMap {
        ArenaMap {
            placements: vec![Placement::Arena {
                offset,
                bytes,
                rows: poem_compiler::arena::RowExpr::of(Dim::Tokens),
                width: 64,
                dtype: Dtype::Bf16,
            }],
            spans: vec![None],
            live_in: vec![],
            cover_scratch: vec![],
            bytes,
            classes: None,
        }
    }

    #[test]
    fn reload_enforces_layout_arena_and_fingerprint_invariants() {
        let specs_v1 = vec![KernelSpec::builtin("cuda", "fused.v1", "")];
        let t_ok_v1 = trace_with_layout(Some(LayoutReq::DeviceResident), "fused.v1");
        let d1 = plan_consensus_digest(&t_ok_v1, &specs_v1);
        let arena_v1 = dummy_arena(4096, 0);
        let sched_v1 = schedule_hash(d1, &t_ok_v1, &arena_v1, None, 0);

        let current = LoadedPackState {
            digest: d1,
            schedule_hash: sched_v1,
            arena_bytes: 4096,
            param_layouts: [(0, LayoutReq::DeviceResident)].into_iter().collect(),
            armed_buckets: vec![1, 4, 16],
        };

        let specs_v2 = vec![KernelSpec::builtin("cuda", "fused.v2_faster", "")];
        let t_ok_v2 = trace_with_layout(Some(LayoutReq::DeviceResident), "fused.v2_faster");

        // 1. Valid hot-swap (same LayoutReq, arena <= 4096).
        let arena_v2 = dummy_arena(3072, 0);
        let plan = validate_reload(&current, &t_ok_v2, &specs_v2, &arena_v2, None, 0)
            .expect("valid reload");
        assert_ne!(plan.new_digest, d1);
        assert_ne!(plan.new_schedule_hash, sched_v1);
        assert_eq!(plan.buckets_to_rearm, vec![1, 4, 16]);
        assert!(
            plan.cover_fingerprint
                .starts_with(&plan.new_digest.to_hex())
        );

        // 2. Arena growth rejected.
        let arena_big = dummy_arena(8192, 0);
        let err = validate_reload(&current, &t_ok_v2, &specs_v2, &arena_big, None, 0)
            .expect_err("arena exceeded");
        assert!(matches!(err, ReloadError::ArenaExceeded { .. }));

        // 3. LayoutReq change rejected (mid-flight weight repack forbidden).
        let t_bad_layout = trace_with_layout(Some(LayoutReq::U4g64Tiled), "fused.v2_faster");
        let err = validate_reload(&current, &t_bad_layout, &specs_v2, &arena_v2, None, 0)
            .expect_err("layout change refused");
        assert!(matches!(
            err,
            ReloadError::LayoutReqChanged { param: 0, .. }
        ));
    }

    #[test]
    fn reload_rearms_when_covers_regions_or_arena_change_with_same_specs() {
        let specs = vec![KernelSpec::builtin("cuda", "fused.v1", "")];
        let t_base = trace_with_layout(Some(LayoutReq::DeviceResident), "fused.v1");
        let d = plan_consensus_digest(&t_base, &specs);
        let arena_base = dummy_arena(4096, 0);
        let sched_base = schedule_hash(d, &t_base, &arena_base, None, 0);

        let current = LoadedPackState {
            digest: d,
            schedule_hash: sched_base,
            arena_bytes: 4096,
            param_layouts: [(0, LayoutReq::DeviceResident)].into_iter().collect(),
            armed_buckets: vec![1, 8],
        };

        // No-op reload (same specs, same covers, same arena, same regions): zero re-arms.
        let noop = validate_reload(&current, &t_base, &specs, &arena_base, None, 0).unwrap();
        assert!(noop.buckets_to_rearm.is_empty());

        // Same specs, but a SynthRegion candidate was added to `trace.covers`: MUST re-arm & bump fp.
        let mut t_synth = t_base.clone();
        t_synth.covers[0].candidates.push(Realization {
            guard: RealizeGuard::Unconditional,
            mode: ExecCapability::CaptureSafe,
            binding: Binding::SynthRegion(0xdead_beef),
            may_decline: false,
            scratch: Default::default(),
            aliases: vec![],
            layout_reqs: vec![],
            synth: None,
            call: None,
            cost_us: 0.5,
        });
        let synth_plan = validate_reload(&current, &t_synth, &specs, &arena_base, None, 0).unwrap();
        assert_eq!(synth_plan.buckets_to_rearm, vec![1, 8]);
        assert_ne!(synth_plan.cover_fingerprint, noop.cover_fingerprint);

        // Same specs + same covers, but Arena placement offset changed: MUST re-arm & bump fp.
        let arena_shifted = dummy_arena(4096, 256);
        let shifted_plan =
            validate_reload(&current, &t_base, &specs, &arena_shifted, None, 0).unwrap();
        assert_eq!(shifted_plan.new_digest, d);
        assert_eq!(shifted_plan.buckets_to_rearm, vec![1, 8]);
        assert_ne!(shifted_plan.cover_fingerprint, noop.cover_fingerprint);

        // Same specs + same covers + same arena, but synthesized Regions changed: MUST re-arm & bump fp.
        let reg_plan = validate_reload(&current, &t_base, &specs, &arena_base, None, 42).unwrap();
        assert_eq!(reg_plan.new_digest, d);
        assert_eq!(reg_plan.buckets_to_rearm, vec![1, 8]);
        assert_ne!(reg_plan.cover_fingerprint, noop.cover_fingerprint);
    }
}
