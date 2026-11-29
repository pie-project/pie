//! Flat, digest-verified `.piepack` binary ABI (Poem 3.0 Axiom 4.3).
//!
//! A `.piepack` is produced AOT from backend kernel declarations (`.star` or
//! synthesized kernel families) and loaded in ~100 LoC on Linux GPU shards and
//! `wasm32` with zero Starlark runtime. Homogeneous ranks in `comm_tp`/`comm_ep`
//! compare [`PackDigest`] to verify identical active bindings without coupling
//! heterogeneous `comm_pp` stages.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::cover::{BindingAbi, BindingId, ExecCapability, LayoutReq};

/// Binary header magic for `.piepack` v1 files.
pub const MAGIC: &[u8; 8] = b"PIEPACK\x01";

/// Current `.piepack` schema version.
pub const SCHEMA_VERSION: u32 = 1;

/// 32-byte BLAKE3 content digest of a [`Piepack`] payload.
///
/// > **C10 stub note (out of scope here):** Distributed `PackDigest` agreement
/// > across homogeneous `comm_tp` / `comm_ep` groups requires `crates/comm`
/// > collective handshake support and is tracked separately; heterogeneous
/// > `comm_pp` stages intentionally permit distinct per-stage digests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PackDigest(pub [u8; 32]);

impl PackDigest {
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

impl fmt::Display for PackDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// How a custom `.piepack` kernel extracts a Tier 2 `SpecScalar` (Axiom 3.2)
/// from the matched primitive IR nodes at load time.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SpecExtract {
    /// Fixed floating-point literal scalar.
    ConstF32(f32),
    /// Extract `eps` from node `node_index` inside the matched span (`Rmsnorm`/`Layernorm`).
    NodeEps(u32),
    /// Extract `scale` from node `node_index` inside the matched span (`Act`/`Softcap`).
    NodeScale(u32),
    /// Extract `1.0` if node `node_index` is `Rmsnorm` with `NormWeight::PlusOne`, else `0.0`.
    NodePlusOne(u32),
}

/// Optional executable kernel payload carried by a `.piepack` binding so an
/// external `.star`-compiled pack can ship a brand-new fused kernel with zero
/// lines of Rust rebuilt (Axiom 4.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PackPayload {
    /// Custom CUDA C++ row-skeleton `struct Body` source conforming to
    /// `elemwise/skeleton.cuh`, JIT-compiled via NVRTC on arrival with Tier 1
    /// `ShapeStem` caching and Tier 2 `SpecScalar` extraction.
    CudaRowBody {
        source: String,
        passes: u32,
        shares: bool,
        stem: String,
        specs: Vec<SpecExtract>,
        /// Optional required boundary `(ins, outs)` arity for safe matching.
        arity: Option<(u32, u32)>,
    },
    /// Dispatches through an existing built-in engine kernel symbol.
    BuiltinSymbol(String),
}

/// One kernel binding entry inside a [`Piepack`], addressed by [`BindingId`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackBinding {
    pub id: BindingId,
    /// Stable kernel family / symbol identifier (e.g., `"fused.moe_mega"` or a
    /// synthesized kernel symbol name).
    pub symbol: String,
    /// Capability inferred from kernel ABI (`CaptureSafe` vs `EagerOnly`).
    pub mode: ExecCapability,
    /// Typed parameter row-source ABI from which `mode` is inferred (Axiom 4.1).
    #[serde(default)]
    pub abi: BindingAbi,
    /// Expected launch latency in microseconds (used by `lowering::region_us`).
    pub cost_us: f32,
    /// Orthogonal physical memory / weight layout requirements per boundary input.
    pub layout_reqs: Vec<(u8, LayoutReq)>,
    /// Ordered primitive op names matched by this binding's convex pattern.
    pub op_signature: Vec<String>,
    /// Whether this binding forbids in-place input/output aliasing (e.g.
    /// `ResidualAddRmsnormMatmul`, `Fused::Region`).
    pub forbids_aliasing: bool,
    /// Whether this binding is guaranteed to execute unconditionally at runtime
    /// (allowing Arena elision of strictly internal intermediates).
    pub unconditional: bool,
    /// Optional external kernel payload compiled AOT from a `.star` manifest.
    pub payload: Option<PackPayload>,
}

/// Pass-entry regime predicate for a `.piepack` [`RegimeSplit`] arm.
///
/// Expresses strictly pass-entry query geometry (`lane.tokens`) and request
/// flags (`Builtin`). `lane.kv_len` is intentionally excluded so mixed-`kv_len`
/// decode batches never trigger `sealed_declines` CUDA Graph misses.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegimePred {
    /// Whole-batch / unconditional regime (matches all rows).
    All,
    /// `lane.tokens == n` (e.g., `TokensEq(1)` for single-token decode).
    TokensEq(u32),
    /// `lane.tokens > n` (e.g., `TokensGt(1)` for multi-token prefill/chunked).
    TokensGt(u32),
    /// `lane.tokens <= n`.
    TokensLe(u32),
    /// Built-in pass-entry request flag (`Scores`, `Drafts`, `Fresh`, `Media`, `Adapted`, `Masked`).
    Has(crate::Builtin),
    /// Logical negation of a predicate.
    Not(Box<RegimePred>),
    /// Logical conjunction of predicates.
    And(Vec<RegimePred>),
}

impl RegimePred {
    /// Collects all `lane.tokens` scalar cutpoints referenced by this predicate.
    pub fn collect_token_cutpoints(&self, out: &mut Vec<u32>) {
        match self {
            RegimePred::TokensEq(n) => {
                if *n > 1 {
                    out.push(*n - 1);
                }
                out.push(*n);
            }
            RegimePred::TokensGt(n) | RegimePred::TokensLe(n) => out.push(*n),
            RegimePred::Not(inner) => inner.collect_token_cutpoints(out),
            RegimePred::And(terms) => {
                for t in terms {
                    t.collect_token_cutpoints(out);
                }
            }
            RegimePred::All | RegimePred::Has(_) => {}
        }
    }
}

/// Host/prepare kernel kind hoisted into `Phase::Prepare` by a [`RegimeArm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrepareKind {
    AttnPlanDecode,
    AttnPlanPrefill,
    Custom,
}

/// Declarative `Phase::Prepare` specification attached to a [`RegimeArm`],
/// hoisted and deduplicated into `ScheduleSeat`s.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrepareSpec {
    pub symbol: String,
    pub kind: PrepareKind,
}

/// One guarded specialization arm inside a `.piepack` [`RegimeSplit`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RegimeArm {
    pub pred: RegimePred,
    pub binding: BindingId,
    pub prepare: Option<PrepareSpec>,
}

/// Declarative `.piepack` regime split for a canonical op (`ops.scan.gated_delta`,
/// `ops.attn.paged`, etc.), desugared before `classes`/seriation into
/// `Guard + Def::Merge` arms with a mandatory whole-batch fallback.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RegimeSplit {
    pub op_name: String,
    pub arms: Vec<RegimeArm>,
    /// Mandatory regime-free whole-batch realization executed if the PQ-Tree
    /// withdraws the split on a heterogeneous batch.
    pub whole_batch_fallback: BindingId,
}

/// A compiled target-specific `.piepack` binding table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Piepack {
    pub schema_version: u32,
    /// Target identifier (e.g., `"cuda-sm89"`, `"rocm-gfx942"`, `"metal-m4"`).
    pub target: String,
    /// Dense table indexed by `BindingId::0`.
    pub bindings: Vec<PackBinding>,
    /// Pre-analysis regime splits desugared to `Guard + Def::Merge` (Poem v3.5 §2).
    #[serde(default)]
    pub regime_splits: Vec<RegimeSplit>,
}

/// Errors decoding or verifying a `.piepack` byte buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u32),
    DigestMismatch {
        expected: PackDigest,
        actual: PackDigest,
    },
    Decode(String),
    NonDenseBindingIds,
    CapabilityMismatch {
        binding: BindingId,
        declared: ExecCapability,
        inferred: ExecCapability,
    },
    InvalidRegimeSplit(String),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PackError::TooShort => f.write_str("piepack buffer is truncated"),
            PackError::BadMagic => f.write_str("piepack magic header mismatch"),
            PackError::UnsupportedVersion(v) => write!(f, "unsupported piepack schema version {v}"),
            PackError::DigestMismatch { expected, actual } => write!(
                f,
                "piepack digest mismatch: header {expected}, payload {actual}"
            ),
            PackError::Decode(why) => write!(f, "piepack postcard decode failed: {why}"),
            PackError::NonDenseBindingIds => {
                f.write_str("piepack binding ids must be densely indexed 0..bindings.len()")
            }
            PackError::CapabilityMismatch {
                binding,
                declared,
                inferred,
            } => write!(
                f,
                "piepack binding {} declared capability {declared:?} but its ABI infers {inferred:?}",
                binding.0
            ),
            PackError::InvalidRegimeSplit(why) => write!(f, "invalid piepack regime split: {why}"),
        }
    }
}

impl std::error::Error for PackError {}

impl Piepack {
    /// Creates an empty `.piepack` targeting `target`.
    #[must_use]
    pub fn new(target: impl Into<String>) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            target: target.into(),
            bindings: Vec::new(),
            regime_splits: Vec::new(),
        }
    }

    /// Validates all [`RegimeSplit`] entries:
    /// 1. Every `whole_batch_fallback` and every arm `binding` must exist in `self.bindings`.
    /// 2. Every split must have at least one arm.
    /// 3. Distinct `lane.tokens` intervals across all splits must not exceed
    ///    [`crate::MAX_SCALAR_INTERVALS`] (`4`).
    pub fn validate_regime_splits(&self) -> Result<(), PackError> {
        let mut cutpoints = Vec::new();
        for split in &self.regime_splits {
            if split.arms.is_empty() {
                return Err(PackError::InvalidRegimeSplit(format!(
                    "regime split for `{}` has no arms",
                    split.op_name
                )));
            }
            if self.get(split.whole_batch_fallback).is_none() {
                return Err(PackError::InvalidRegimeSplit(format!(
                    "regime split for `{}` references unknown whole_batch_fallback binding {}",
                    split.op_name, split.whole_batch_fallback.0
                )));
            }
            for (i, arm) in split.arms.iter().enumerate() {
                if self.get(arm.binding).is_none() {
                    return Err(PackError::InvalidRegimeSplit(format!(
                        "regime split for `{}` arm {i} references unknown binding {}",
                        split.op_name, arm.binding.0
                    )));
                }
                arm.pred.collect_token_cutpoints(&mut cutpoints);
            }
        }
        cutpoints.sort_unstable();
        cutpoints.dedup();
        let intervals = if cutpoints.is_empty() {
            0
        } else {
            cutpoints.len() + 1
        };
        if intervals > crate::MAX_SCALAR_INTERVALS {
            return Err(PackError::InvalidRegimeSplit(format!(
                "active regime splits require {intervals} token intervals (cutpoints {cutpoints:?}), \
                 exceeding MAX_SCALAR_INTERVALS = {}",
                crate::MAX_SCALAR_INTERVALS
            )));
        }
        Ok(())
    }

    /// Appends a binding with an explicit typed [`BindingAbi`], automatically
    /// inferring [`ExecCapability`] from its row-source tokens (Axiom 4.1).
    pub fn push_binding_with_abi(
        &mut self,
        symbol: impl Into<String>,
        abi: BindingAbi,
        cost_us: f32,
        layout_reqs: Vec<(u8, LayoutReq)>,
        op_signature: Vec<String>,
        forbids_aliasing: bool,
    ) -> BindingId {
        self.push_binding_with_payload(
            symbol,
            abi,
            cost_us,
            layout_reqs,
            op_signature,
            forbids_aliasing,
            false,
            None,
        )
    }

    /// Appends a binding with explicit typed [`BindingAbi`] and optional
    /// external [`PackPayload`] (compiled AOT from a `.star` manifest).
    #[allow(clippy::too_many_arguments)]
    pub fn push_binding_with_payload(
        &mut self,
        symbol: impl Into<String>,
        abi: BindingAbi,
        cost_us: f32,
        layout_reqs: Vec<(u8, LayoutReq)>,
        op_signature: Vec<String>,
        forbids_aliasing: bool,
        unconditional: bool,
        payload: Option<PackPayload>,
    ) -> BindingId {
        let mode = abi.infer_capability();
        let id = BindingId(self.bindings.len() as u32);
        self.bindings.push(PackBinding {
            id,
            symbol: symbol.into(),
            mode,
            abi,
            cost_us,
            layout_reqs,
            op_signature,
            forbids_aliasing,
            unconditional,
            payload,
        });
        id
    }

    /// Builds a combined [`Piepack`] with all bindings from `self` prepended
    /// ahead of `base` (reassigning dense [`BindingId`]s and skipping duplicate
    /// symbols from `base`), so external `.star`-compiled bindings take
    /// priority over the default Rust-rule pack.
    #[must_use]
    pub fn merge_prepend(&self, base: &Piepack) -> Piepack {
        let mut merged = Piepack::new(if self.target.is_empty() {
            base.target.clone()
        } else {
            self.target.clone()
        });
        let mut seen = std::collections::BTreeSet::new();
        for b in self.bindings.iter().chain(base.bindings.iter()) {
            if !seen.insert(b.symbol.clone()) {
                continue;
            }
            let _ = merged.push_binding_with_payload(
                b.symbol.clone(),
                b.abi.clone(),
                b.cost_us,
                b.layout_reqs.clone(),
                b.op_signature.clone(),
                b.forbids_aliasing,
                b.unconditional,
                b.payload.clone(),
            );
        }
        merged
    }

    /// Appends a binding and returns its assigned dense [`BindingId`],
    /// deriving the canonical [`BindingAbi`] for `mode`.
    pub fn push_binding(
        &mut self,
        symbol: impl Into<String>,
        mode: ExecCapability,
        cost_us: f32,
        layout_reqs: Vec<(u8, LayoutReq)>,
        op_signature: Vec<String>,
        forbids_aliasing: bool,
    ) -> BindingId {
        let abi = match mode {
            ExecCapability::CaptureSafe => BindingAbi::capture_safe(),
            ExecCapability::EagerOnly => BindingAbi::eager_host_live(),
        };
        self.push_binding_with_abi(
            symbol,
            abi,
            cost_us,
            layout_reqs,
            op_signature,
            forbids_aliasing,
        )
    }

    /// Marks `id` as unconditional (never declines at runtime).
    pub fn mark_unconditional(&mut self, id: BindingId) {
        if let Some(b) = self.bindings.get_mut(id.0 as usize) {
            b.unconditional = true;
        }
    }

    /// Looks up a binding by [`BindingId`].
    #[must_use]
    pub fn get(&self, id: BindingId) -> Option<&PackBinding> {
        self.bindings.get(id.0 as usize)
    }

    /// Looks up a binding by symbol name.
    #[must_use]
    pub fn by_symbol(&self, symbol: &str) -> Option<&PackBinding> {
        self.bindings.iter().find(|b| b.symbol == symbol)
    }

    /// Encodes `self` into the flat `.piepack` wire format:
    /// `[MAGIC: 8B][DIGEST: 32B][POSTCARD_PAYLOAD: ...]`.
    pub fn encode(&self) -> Result<(Vec<u8>, PackDigest), PackError> {
        for (i, b) in self.bindings.iter().enumerate() {
            if b.id.0 as usize != i {
                return Err(PackError::NonDenseBindingIds);
            }
            let inferred = b.abi.infer_capability();
            if b.mode != inferred {
                return Err(PackError::CapabilityMismatch {
                    binding: b.id,
                    declared: b.mode,
                    inferred,
                });
            }
        }
        self.validate_regime_splits()?;
        let payload = postcard::to_allocvec(self).map_err(|e| PackError::Decode(e.to_string()))?;
        let digest = PackDigest(*blake3::hash(&payload).as_bytes());
        let mut out = Vec::with_capacity(MAGIC.len() + 32 + payload.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&digest.0);
        out.extend_from_slice(&payload);
        Ok((out, digest))
    }

    /// Computes the deterministic [`PackDigest`] of `self`.
    pub fn digest(&self) -> Result<PackDigest, PackError> {
        self.encode().map(|(_, d)| d)
    }

    /// Decodes and integrity-verifies a `.piepack` buffer (zero Starlark).
    pub fn decode(bytes: &[u8]) -> Result<(Self, PackDigest), PackError> {
        let header_len = MAGIC.len() + 32;
        if bytes.len() < header_len {
            return Err(PackError::TooShort);
        }
        if &bytes[..MAGIC.len()] != MAGIC {
            return Err(PackError::BadMagic);
        }
        let mut expected_bytes = [0u8; 32];
        expected_bytes.copy_from_slice(&bytes[MAGIC.len()..header_len]);
        let expected = PackDigest(expected_bytes);
        let payload = &bytes[header_len..];
        let actual = PackDigest(*blake3::hash(payload).as_bytes());
        if expected != actual {
            return Err(PackError::DigestMismatch { expected, actual });
        }
        let pack: Piepack =
            postcard::from_bytes(payload).map_err(|e| PackError::Decode(e.to_string()))?;
        if pack.schema_version != SCHEMA_VERSION {
            return Err(PackError::UnsupportedVersion(pack.schema_version));
        }
        for (i, b) in pack.bindings.iter().enumerate() {
            if b.id.0 as usize != i {
                return Err(PackError::NonDenseBindingIds);
            }
            let inferred = b.abi.infer_capability();
            if b.mode != inferred {
                return Err(PackError::CapabilityMismatch {
                    binding: b.id,
                    declared: b.mode,
                    inferred,
                });
            }
        }
        pack.validate_regime_splits()?;
        Ok((pack, actual))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn piepack_roundtrip_digest_and_corruption_rejection() {
        let mut pack = Piepack::new("cuda-sm89");
        let b0 = pack.push_binding(
            "fused.residual_add_rmsnorm",
            ExecCapability::CaptureSafe,
            1.4,
            vec![],
            vec!["elemwise.residual_add".into(), "elemwise.rmsnorm".into()],
            false,
        );
        let b1 = pack.push_binding(
            "fused.moe_mega",
            ExecCapability::CaptureSafe,
            12.0,
            vec![(1, LayoutReq::DeviceResident)],
            vec![
                "linear.moe_select".into(),
                "linear.glu".into(),
                "linear.moe_select".into(),
                "linear.moe_combine".into(),
            ],
            true,
        );
        assert_eq!(b0, BindingId(0));
        assert_eq!(b1, BindingId(1));

        let (mut bytes, digest) = pack.encode().expect("encodes");
        let (decoded, decoded_digest) = Piepack::decode(&bytes).expect("decodes");
        assert_eq!(decoded, pack);
        assert_eq!(decoded_digest, digest);

        // Capability inference from typed BindingAbi row tokens (Axiom 4.1).
        let mut abi_pack = Piepack::new("cuda-sm89");
        let cap_id = abi_pack.push_binding_with_abi(
            "custom.capture_safe",
            BindingAbi::from_params([
                crate::cover::RowSource::TensorOrScalar,
                crate::cover::RowSource::BucketRows,
                crate::cover::RowSource::DeviceWindowPtr,
            ]),
            1.0,
            vec![],
            vec!["elemwise.act".into()],
            false,
        );
        let eager_id = abi_pack.push_binding_with_abi(
            "custom.host_live",
            BindingAbi::from_params([
                crate::cover::RowSource::TensorOrScalar,
                crate::cover::RowSource::HostLiveRows,
            ]),
            0.8,
            vec![],
            vec!["elemwise.act".into()],
            false,
        );
        assert_eq!(
            abi_pack.get(cap_id).unwrap().mode,
            ExecCapability::CaptureSafe
        );
        assert_eq!(
            abi_pack.get(eager_id).unwrap().mode,
            ExecCapability::EagerOnly
        );
        let (abi_bytes, _) = abi_pack.encode().expect("valid typed pack encodes");
        let (abi_dec, _) = Piepack::decode(&abi_bytes).expect("valid typed pack decodes");
        assert_eq!(abi_dec.get(eager_id).unwrap().mode, ExecCapability::EagerOnly);

        // Tampering mode to CaptureSafe on a HostLiveRows ABI is rejected.
        abi_pack.bindings[eager_id.0 as usize].mode = ExecCapability::CaptureSafe;
        let err = abi_pack
            .encode()
            .expect_err("tampered capability must be rejected");
        assert!(matches!(
            err,
            PackError::CapabilityMismatch {
                binding,
                declared: ExecCapability::CaptureSafe,
                inferred: ExecCapability::EagerOnly,
            } if binding == eager_id
        ));
        assert_eq!(decoded.get(b1).unwrap().symbol, "fused.moe_mega");

        // Flip a payload byte -> digest mismatch rejected cleanly.
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        assert!(matches!(
            Piepack::decode(&bytes),
            Err(PackError::DigestMismatch { .. })
        ));
    }
}
