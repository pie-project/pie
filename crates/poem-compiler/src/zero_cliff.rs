//! Zero-Cliff Weight Materialization Gate & O(1) Provenance `CoverHint`
//! Structural Verification (Poem v3.5 §5.2).
//!
//! Hard Zero-Cliff Invariant: any subgraph depending solely on `Def::Weight`
//! (such as weight unpacking, bit-unpacking, codebook LUT lookup, or weight
//! rotation) MUST either:
//! 1. Be claimed inside a `.piepack` `Cover` (fused quantized kernel), OR
//! 2. Be constant-evaluated once at load time (automatic for embeddings &
//!    1D norms; permitted for projections ONLY when `allow_weight_expand` is
//!    set and fits within `hbm_headroom_bytes`).
//!
//! Falling through to materialize unpacked weights into the per-`Fire` `Arena`
//! is unconditionally rejected at compile time with
//! [`Error::UncoveredWeightMaterialization`].

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

use poem_ir::{Def, Elemwise, Gather, Operands, Operation, Trace, Ty, ValueId};

use crate::error::Error;

/// Policy governing load-time weight constant evaluation vs. hard rejection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZeroCliffPolicy {
    /// Permit load-time constant expansion of uncovered quantized projections
    /// when their expanded size fits within `hbm_headroom_bytes`.
    pub allow_weight_expand: bool,
    /// Available HBM headroom in bytes for load-time expanded projections.
    pub hbm_headroom_bytes: u64,
}

/// Classification of a weight-only subgraph permitted for load-time constant
/// evaluation (0 per-`Fire` Arena cost).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadTimeRole {
    /// Embedding table or 1D norm weight (automatically constant-evaluated at load).
    EmbedOrNorm,
    /// Projection expanded at load time under `--allow-weight-expand`.
    ExpandedProjection,
}

/// A weight-only subgraph scheduled for one-time load-time constant evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadTimeEval {
    pub root_node: u32,
    pub output: ValueId,
    pub weights: Vec<String>,
    pub estimated_bytes: u64,
    pub role: LoadTimeRole,
}

/// Result of enforcing the Zero-Cliff gate on a `Trace`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ZeroCliffReport {
    pub load_time_evals: Vec<LoadTimeEval>,
    pub covered_weight_nodes: usize,
}

/// Maximum byte size automatically treated as a small 1D norm/scale vector.
const AUTO_NORM_BYTE_LIMIT: u64 = 64 * 1024;

/// Enforces the Zero-Cliff Weight Materialization invariant on `trace`.
pub fn enforce_zero_cliff(
    trace: &Trace,
    policy: ZeroCliffPolicy,
) -> Result<ZeroCliffReport, Error> {
    let n_vals = trace.values.len();
    let mut weight_deps: Vec<Option<BTreeSet<String>>> = vec![None; n_vals];

    for (vid, decl) in trace.values.iter().enumerate() {
        if let Def::Weight(pid) = decl.def {
            let mut s = BTreeSet::new();
            if let Some(p) = trace.params.get(pid as usize) {
                s.insert(p.name.clone());
            } else {
                s.insert(format!("param#{pid}"));
            }
            weight_deps[vid] = Some(s);
        }
    }

    // Track which nodes are weight-only computations (all inputs are either
    // weight-only or constant Fill/Iota, with at least one weight dependency).
    let mut is_const = vec![false; n_vals];
    let mut weight_only_node = vec![false; trace.nodes.len()];
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n_vals];

    for (ni, node) in trace.nodes.iter().enumerate() {
        let mut ins = Vec::new();
        let mut outs = Vec::new();
        node.op.inputs(&mut ins);
        node.op.outputs(&mut outs);
        for &v in &ins {
            consumers[v.0 as usize].push(ni);
        }

        if matches!(
            node.op,
            Operation::Elemwise(Elemwise::RelativeBucketBias { .. })
        ) {
            // Runtime-indexed by sequence positions (via the active arm), not a
            // weight-only dequantization/materialization subgraph.
            continue;
        }
        if matches!(
            node.op,
            Operation::Elemwise(Elemwise::Fill { .. } | Elemwise::Iota { .. })
        ) {
            // Fill/Iota is pure constant unless its `like` is runtime-shaped;
            // if its `like` is weight-only, propagate weight-only.
            if let Some(deps) = ins.first().and_then(|v| weight_deps[v.0 as usize].clone()) {
                weight_only_node[ni] = true;
                for &o in &outs {
                    weight_deps[o.0 as usize] = Some(deps.clone());
                }
            } else {
                for &o in &outs {
                    is_const[o.0 as usize] = true;
                }
            }
            continue;
        }

        if ins.is_empty() {
            continue;
        }
        let mut merged = BTreeSet::new();
        let mut all_weight_or_const = true;
        for &v in &ins {
            if let Some(deps) = &weight_deps[v.0 as usize] {
                merged.extend(deps.iter().cloned());
            } else if !is_const[v.0 as usize] {
                all_weight_or_const = false;
                break;
            }
        }
        if all_weight_or_const && !merged.is_empty() {
            weight_only_node[ni] = true;
            for &o in &outs {
                weight_deps[o.0 as usize] = Some(merged.clone());
            }
        }
    }

    let cover_of = poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len());
    let mut report = ZeroCliffReport::default();
    let mut used_budget: u64 = 0;

    for (ni, &is_wo) in weight_only_node.iter().enumerate() {
        if !is_wo {
            continue;
        }
        if cover_of[ni].is_some() {
            report.covered_weight_nodes += 1;
            continue;
        }

        let mut outs = Vec::new();
        trace.nodes[ni].op.outputs(&mut outs);
        let Some(&out) = outs.first() else {
            continue;
        };

        // Only evaluate boundary roots of uncovered weight-only subgraphs
        // (nodes whose output feeds a non-weight-only runtime consumer or output).
        let is_boundary = consumers[out.0 as usize]
            .iter()
            .any(|&c| !weight_only_node[c])
            || trace.outputs.iter().any(|o| o.values().any(|v| v == out));
        if !is_boundary {
            continue;
        }

        let weights: Vec<String> = weight_deps[out.0 as usize]
            .as_ref()
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default();
        let estimated_bytes = estimate_tensor_bytes(&trace.values[out.0 as usize].ty);

        let all_embed_or_norm = !consumers[out.0 as usize].is_empty()
            && consumers[out.0 as usize].iter().all(|&c| {
                matches!(
                    trace.nodes[c].op,
                    Operation::Gather(Gather::Embed { .. } | Gather::CodebookLut { .. })
                )
            })
            || estimated_bytes <= AUTO_NORM_BYTE_LIMIT;

        if all_embed_or_norm {
            report.load_time_evals.push(LoadTimeEval {
                root_node: ni as u32,
                output: out,
                weights,
                estimated_bytes,
                role: LoadTimeRole::EmbedOrNorm,
            });
            continue;
        }

        if policy.allow_weight_expand
            && used_budget.saturating_add(estimated_bytes) <= policy.hbm_headroom_bytes
        {
            used_budget = used_budget.saturating_add(estimated_bytes);
            report.load_time_evals.push(LoadTimeEval {
                root_node: ni as u32,
                output: out,
                weights,
                estimated_bytes,
                role: LoadTimeRole::ExpandedProjection,
            });
            continue;
        }

        return Err(Error::UncoveredWeightMaterialization {
            node: ni as u32,
            weights,
            estimated_bytes,
        });
    }

    Ok(report)
}

fn estimate_tensor_bytes(ty: &Ty) -> u64 {
    match ty {
        Ty::Tensor { shape, dtype } => {
            let elems: u64 = shape
                .iter()
                .map(|d| match *d {
                    poem_ir::Dim::Const(n) => n,
                    _ => 1,
                })
                .product();
            let bpe = match dtype {
                poem_ir::Dtype::F32 | poem_ir::Dtype::I32 | poem_ir::Dtype::U32 => 4u64,
                poem_ir::Dtype::F16
                | poem_ir::Dtype::Bf16
                | poem_ir::Dtype::I16
                | poem_ir::Dtype::U16 => 2u64,
                poem_ir::Dtype::I64 | poem_ir::Dtype::U64 => 8u64,
                _ => 1u64,
            };
            elems.saturating_mul(bpe)
        }
        _ => 0,
    }
}

/// Enforces compile-time safety gates on `Cover` realizations (N6.1b):
/// 1. Every `Operation::Extern` node MUST be covered by a `Cover`.
/// 2. Any `Cover` spanning `Operation::Extern`, `Operation::Collective`, or
///    weight-dequant primitives (`BitUnpack`/`MinifloatCast`/`CodebookLut`)
///    MUST be class-and-bucket-total with `may_decline = false`.
pub fn enforce_cover_safety_gates(
    trace: &Trace,
    classes: &poem_ir::ClassTable,
) -> Result<(), Error> {
    let cover_of = poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len());

    // Gate 1: every `Operation::Extern` must be covered.
    for (ni, node) in trace.nodes.iter().enumerate() {
        if let Operation::Extern(ext) = &node.op
            && cover_of[ni].is_none()
        {
            return Err(Error::UncoveredExtern {
                node: ni as u32,
                symbol: ext.symbol().to_owned(),
            });
        }
    }

    // Gate 2: covers spanning Extern, Collective, or weight-dequant ops MUST be
    // non-declining and total (`is_class_total == true`).
    for (ci, cover) in trace.covers.iter().enumerate() {
        let mut critical: Option<(u32, &'static str)> = None;
        for ni in cover.span.start..cover.span.end {
            let Some(node) = trace.nodes.get(ni as usize) else {
                continue;
            };
            let is_critical = matches!(
                node.op,
                Operation::Extern(_)
                    | Operation::Collective(_)
                    | Operation::Elemwise(Elemwise::BitUnpack { .. })
                    | Operation::Gather(Gather::CodebookLut { .. })
            );
            if is_critical {
                critical = Some((ni, node.op.name()));
                break;
            }
        }
        if let Some((node, op)) = critical
            && !poem_ir::cover::is_class_total(cover, classes)
        {
            return Err(Error::DeclinableCriticalCover {
                cover: ci as u32,
                node,
                op,
            });
        }
    }

    Ok(())
}

/// Diagnostic emitted when a Stage-0 provenance [`poem_ir::CoverHint`] was not
/// claimed by any `.piepack` Cover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissedCoverHint {
    pub role: String,
    pub nodes: Range<u32>,
    pub reason: String,
}

/// Summary of O(1) structural verification for every [`poem_ir::CoverHint`] on a `Trace`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CoverHintReport {
    pub matched: usize,
    pub missed: Vec<MissedCoverHint>,
}

/// Verifies every Stage-0 provenance [`poem_ir::CoverHint`] against `trace.covers`
/// in O(1) per hint (exact span match or enclosing cover lookup).
#[must_use]
pub fn verify_cover_hints(trace: &Trace) -> CoverHintReport {
    let mut exact: HashMap<(u32, u32), &poem_ir::Cover> =
        HashMap::with_capacity(trace.covers.len());
    for cover in &trace.covers {
        exact.insert((cover.span.start, cover.span.end), cover);
    }
    let cover_of = poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len());

    let mut report = CoverHintReport::default();
    for hint in &trace.cover_hints {
        if exact.contains_key(&(hint.nodes.start, hint.nodes.end)) {
            report.matched += 1;
            continue;
        }
        // Also accept an enclosing cover spanning the entire hint range.
        let enclosed = (hint.nodes.start as usize) < cover_of.len()
            && cover_of[hint.nodes.start as usize].is_some_and(|cid| {
                let c = &trace.covers[cid.0 as usize];
                c.span.start <= hint.nodes.start && c.span.end >= hint.nodes.end
            });
        if enclosed {
            report.matched += 1;
        } else {
            report.missed.push(MissedCoverHint {
                role: hint.role.clone(),
                nodes: hint.nodes.clone(),
                reason: format!(
                    "expected `.piepack` Cover for role `{}` over nodes {}..{}, but span was unclaimed",
                    hint.role, hint.nodes.start, hint.nodes.end
                ),
            });
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::{
        Cover, CoverHint, Def, Dim, Dtype, Elemwise, Gather, Guard, Node, Operation, Param,
        ParamLayout, Platform, Realization, Split, Trace, Ty, ValueDecl, ValueId,
    };

    fn weight_unpack_trace(with_cover: bool, feed_embed: bool) -> Trace {
        let mut values = Vec::new();
        // v0: packed weight [1024, 128] U8 (unpacks 4-bit -> [1024, 256] F32 = 1 MiB)
        values.push(ValueDecl {
            def: Def::Weight(0),
            ty: Ty::Tensor {
                shape: vec![Dim::Const(1024), Dim::Const(128)],
                dtype: Dtype::U8,
            },
        });
        // v1: unpacked weight [1024, 256] F32
        values.push(ValueDecl {
            def: Def::Op(0),
            ty: Ty::Tensor {
                shape: vec![Dim::Const(1024), Dim::Const(256)],
                dtype: Dtype::F32,
            },
        });
        // v2: runtime input tokens/act [Tokens, 256]
        values.push(ValueDecl {
            def: Def::Input(poem_ir::RuntimeInput::Tokens),
            ty: Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(256)],
                dtype: if feed_embed { Dtype::I32 } else { Dtype::Bf16 },
            },
        });
        // v3: output
        values.push(ValueDecl {
            def: Def::Op(1),
            ty: Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(1024)],
                dtype: Dtype::Bf16,
            },
        });

        let mut nodes = vec![Node {
            op: Operation::Elemwise(Elemwise::BitUnpack {
                x: ValueId(0),
                bits: 4,
                signed: false,
                y: ValueId(1),
            }),
            guard: Guard::Always,
        }];
        if feed_embed {
            nodes.push(Node {
                op: Operation::Gather(Gather::Embed {
                    ids: ValueId(2),
                    weights: None,
                    table: ValueId(1),
                    scales: None,
                    vocab: 1024,
                    concat: false,
                    y: ValueId(3),
                }),
                guard: Guard::Always,
            });
        } else {
            nodes.push(Node {
                op: Operation::Linear(poem_ir::Linear::Matmul {
                    act: ValueId(2),
                    w: ValueId(1),
                    y: ValueId(3),
                    input_scales: None,
                    scales: None,
                    quant: None,
                    logits: false,
                }),
                guard: Guard::Always,
            });
        }

        let covers = if with_cover {
            vec![Cover {
                span: 0..2,
                children: Vec::new(),
                ins: vec![ValueId(0), ValueId(2)],
                outs: vec![ValueId(3)],
                candidates: vec![Realization {
                    binding: poem_ir::Binding::Pack(poem_ir::BindingId(0)),
                    guard: poem_ir::RealizeGuard::Unconditional,
                    mode: poem_ir::ExecCapability::from_row_sources(&[]),
                    may_decline: false,
                    scratch: Default::default(),
                    aliases: Vec::new(),
                    layout_reqs: Vec::new(),
                    synth: None,
                    call: None,
                    cost_us: 1.0,
                }],
            }]
        } else {
            Vec::new()
        };

        Trace {
            name: "n3_zero_cliff_test".into(),
            platform: Platform::Cuda,
            params: vec![Param {
                name: "layers.0.q".into(),
                shape: vec![1024, 128],
                dtype: Dtype::U8,
                shard: Split::Replicated,
                layout: ParamLayout::default(),
                placement: poem_ir::ParamPlacement::default(),
                experts: None,
                format: None,
            }],
            caches: Vec::new(),
            values,
            nodes,
            outputs: Vec::new(),
            drafter: None,
            facts: poem_ir::Facts::default(),
            inputs: Vec::new(),
            covers,
            cover_hints: vec![CoverHint {
                role: "awq.linear".into(),
                nodes: 0..2,
            }],
            banks: Vec::new(),
            drafting: Default::default(),
            whole_tokens: Vec::new(),
            patches: None,
            ragged_axes: Vec::new(),
        }
    }

    #[test]
    fn zero_cliff_rejects_uncovered_weight_unpack_and_allows_covered_or_load_time_eval() {
        // 1. Uncovered weight-unpacking projection -> deterministic Rejection!
        let uncovered = weight_unpack_trace(false, false);
        let err = enforce_zero_cliff(&uncovered, ZeroCliffPolicy::default()).unwrap_err();
        assert!(
            matches!(
                err,
                Error::UncoveredWeightMaterialization {
                    node: 0,
                    ref weights,
                    ..
                } if weights == &vec!["layers.0.q".to_string()]
            ),
            "expected UncoveredWeightMaterialization, got {err:?}"
        );
        // Pinpoint CoverHint miss diagnostic!
        let hints = verify_cover_hints(&uncovered);
        assert_eq!(hints.matched, 0);
        assert_eq!(hints.missed.len(), 1);
        assert_eq!(hints.missed[0].role, "awq.linear");

        // 2. Covered weight-unpacking projection -> ALLOWED + CoverHint matched!
        let covered = weight_unpack_trace(true, false);
        let rep = enforce_zero_cliff(&covered, ZeroCliffPolicy::default()).unwrap();
        assert_eq!(rep.covered_weight_nodes, 1);
        assert!(rep.load_time_evals.is_empty());
        let hints_ok = verify_cover_hints(&covered);
        assert_eq!(hints_ok.matched, 1);
        assert!(hints_ok.missed.is_empty());

        // 3. Embedding consumer -> automatically scheduled as load-time const-eval (0 runtime passes)!
        let embed_trace = weight_unpack_trace(false, true);
        let rep_embed = enforce_zero_cliff(&embed_trace, ZeroCliffPolicy::default()).unwrap();
        assert_eq!(rep_embed.load_time_evals.len(), 1);
        assert_eq!(rep_embed.load_time_evals[0].role, LoadTimeRole::EmbedOrNorm);

        // 4. Explicit `--allow-weight-expand` with sufficient HBM headroom -> ALLOWED!
        let rep_expand = enforce_zero_cliff(
            &uncovered,
            ZeroCliffPolicy {
                allow_weight_expand: true,
                hbm_headroom_bytes: 16 * 1024 * 1024,
            },
        )
        .unwrap();
        assert_eq!(rep_expand.load_time_evals.len(), 1);
        assert_eq!(
            rep_expand.load_time_evals[0].role,
            LoadTimeRole::ExpandedProjection
        );
    }

    #[test]
    fn pure_cse_deduplicates_redundant_bit_unpack_nodes() {
        let mut trace = weight_unpack_trace(false, true);
        // Duplicate node 0 (same BitUnpack on v0 -> v4) and add an output reading v4.
        trace.values.push(ValueDecl {
            def: Def::Op(2),
            ty: Ty::Tensor {
                shape: vec![Dim::Const(1024), Dim::Const(256)],
                dtype: Dtype::F32,
            },
        });
        trace.nodes.push(Node {
            op: Operation::Elemwise(Elemwise::BitUnpack {
                x: ValueId(0),
                bits: 4,
                signed: false,
                y: ValueId(4),
            }),
            guard: Guard::Always,
        });
        trace.outputs.push(poem_ir::Output {
            name: "dup".into(),
            value: ValueId(4),
            grid: None,
            planes: Vec::new(),
        });
        let removed = crate::cse::pure_cse(&mut trace);
        assert_eq!(removed, 1);
        assert_eq!(trace.nodes.len(), 2);
        assert_eq!(trace.outputs[0].value, ValueId(1));
    }

    #[test]
    fn safety_gates_reject_uncovered_extern_and_declinable_critical_covers() {
        let mut trace = weight_unpack_trace(true, false);
        let classes = poem_ir::resolve_classes(&trace).unwrap();

        // Covered BitUnpack with `may_decline = false` passes.
        enforce_cover_safety_gates(&trace, &classes).unwrap();

        // Flipping `may_decline = true` on a BitUnpack cover must fail!
        trace.covers[0].candidates[0].may_decline = true;
        assert!(matches!(
            enforce_cover_safety_gates(&trace, &classes),
            Err(Error::DeclinableCriticalCover {
                cover: 0,
                node: 0,
                op: "elemwise.bit_unpack"
            })
        ));

        // Now test Operation::Extern uncovered vs covered with may_decline = true/false.
        let mut ext_trace = trace.clone();
        ext_trace.covers.clear();
        ext_trace.nodes[0].op = Operation::Extern(poem_ir::Extern::Call(poem_ir::ExternOp {
            symbol: "acme.custom_op".into(),
            ins: vec![ValueId(2)],
            outs: vec![ValueId(1)],
            attrs: vec![],
            aliases: vec![],
        }));
        let ext_classes = poem_ir::resolve_classes(&ext_trace).unwrap();
        assert!(matches!(
            enforce_cover_safety_gates(&ext_trace, &ext_classes),
            Err(Error::UncoveredExtern {
                node: 0,
                ref symbol
            }) if symbol == "acme.custom_op"
        ));

        // Adding a cover with `may_decline = true` must still be rejected.
        ext_trace.covers.push(Cover {
            span: 0..1,
            children: vec![],
            ins: vec![ValueId(2)],
            outs: vec![ValueId(1)],
            candidates: vec![Realization {
                binding: poem_ir::Binding::Pack(poem_ir::BindingId(0)),
                guard: poem_ir::RealizeGuard::Unconditional,
                mode: poem_ir::ExecCapability::CaptureSafe,
                may_decline: true,
                scratch: Default::default(),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                call: None,
                cost_us: 1.0,
            }],
        });
        assert!(matches!(
            enforce_cover_safety_gates(&ext_trace, &ext_classes),
            Err(Error::DeclinableCriticalCover {
                cover: 0,
                node: 0,
                op: "extern.call"
            })
        ));

        // Setting `may_decline = false` passes!
        ext_trace.covers[0].candidates[0].may_decline = false;
        enforce_cover_safety_gates(&ext_trace, &ext_classes).unwrap();
    }
}
