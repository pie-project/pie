use std::collections::BTreeMap;

use poem::ops::{elemwise, gather, linear, ssm};
use poem::pattern::{Pattern, template};
use poem_ir::{Dim, Dtype, GluAct, Operands, Trace};

struct Covered {
    trace: Trace,
}

/// `trace` with every built-in pattern, in every form, that forms one of `kernels` annotated.
fn fuse(trace: Trace, kernels: &[&str]) -> Covered {
    let catalog = poem_compiler::kernels::catalog_for_symbols(kernels);
    let trace = poem_compiler::fuse::select::annotate_specs(trace, &catalog, &BTreeMap::new());
    Covered { trace }
}

fn trace(build: impl FnOnce(&Pattern)) -> Trace {
    template(build).trace
}

fn ops(covered: &Covered) -> Vec<String> {
    let trace = &covered.trace;
    let mut out = Vec::new();
    let mut at = 0u32;
    let len = trace.nodes.len() as u32;
    while at < len {
        if let Some(cover) = trace.covers.iter().find(|c| {
            c.span.start == at
                && !trace.covers.iter().any(|o| {
                    o.span != c.span && o.span.start <= c.span.start && c.span.end <= o.span.end
                })
        }) {
            let sym = cover
                .candidates
                .first()
                .and_then(|cand| cand.call.as_ref().map(|b| b.symbol.clone()))
                .unwrap_or_default();
            out.push(sym);
            at = cover.span.end;
        } else {
            out.push(trace.nodes[at as usize].op.name().to_string());
            at += 1;
        }
    }
    out
}

fn biased(p: &Pattern) -> poem::Value {
    linear::matmul(&p.rows("act", 64), &p.weight("w", [64, 64]))
}

#[test]
fn a_matmul_and_its_bias_fold_into_one_epilogue() {
    let t = trace(|p| {
        elemwise::add_bias(&p.weight("bias", [64]), &biased(p));
    });
    assert_eq!(ops(&fuse(t, &["fused.matmul_bias"])), ["fused.matmul_bias"]);
}

#[test]
fn a_value_read_past_the_match_keeps_the_pair_apart() {
    let t = trace(|p| {
        let y = biased(p);
        elemwise::add_bias(&p.weight("bias", [64]), &y);
        elemwise::silu(&y);
    });
    assert_eq!(
        ops(&fuse(t, &["fused.matmul_bias"])),
        [
            "linear.matmul",
            "elemwise.cast",
            "elemwise.binary",
            "elemwise.cast",
            "elemwise.unary",
        ]
    );
}

#[test]
fn an_op_between_the_pair_stays_ahead_of_the_fused_one() {
    let t = trace(|p| {
        let y = biased(p);
        elemwise::silu(&p.rows("other", 64));
        elemwise::add_bias(&p.weight("bias", [64]), &y);
    });
    assert_eq!(
        ops(&fuse(t, &["fused.matmul_bias"])),
        ["elemwise.unary", "fused.matmul_bias"]
    );
}

#[test]
fn an_op_that_overwrites_what_the_match_reads_keeps_it_in_place() {
    let t = trace(|p| {
        let act = p.rows("act", 64);
        let y = linear::matmul(&act, &p.weight("w", [64, 64]));
        elemwise::rope(
            &act,
            &p.indices("pos"),
            64,
            10_000.0,
            poem_ir::Turn::Full { interleaved: false },
            None,
            None,
        );
        elemwise::add_bias(&p.weight("bias", [64]), &y);
    });
    assert_eq!(
        ops(&fuse(t, &["fused.matmul_bias"])),
        [
            "linear.matmul",
            "elemwise.rope",
            "elemwise.cast",
            "elemwise.binary",
            "elemwise.cast",
        ]
    );
}

fn dense_mlp(p: &Pattern) -> (poem::Value, poem::Value) {
    let packed = linear::matmul(&p.rows("x", 64), &p.weight("gate_up", [128, 64]));
    let h = linear::glu(&packed, GluAct::Swiglu, Some(64), None, None, None);
    let y = linear::matmul(&h, &p.weight("down", [64, 64]));
    (h, y)
}

#[test]
fn a_dense_mlp_whose_intermediate_is_read_elsewhere_stays_apart() {
    // Bonsai rotates the swiglu output before `down`: `h` has another
    // reader, so the chain is not one kernel's.
    let fused = fuse(
        trace(|p| {
            let (h, _) = dense_mlp(p);
            elemwise::silu(&h);
        }),
        &["fused.matmul_swiglu_matmul"],
    );
    assert_eq!(
        ops(&fused),
        [
            "linear.matmul",
            "gather.split_cols",
            "elemwise.cast",
            "elemwise.cast",
            "elemwise.unary",
            "elemwise.binary",
            "elemwise.cast",
            "linear.matmul",
            "elemwise.unary"
        ]
    );
}

#[test]
#[should_panic(expected = "the split is past the row")]
fn a_split_past_its_row_is_refused() {
    trace(|p| drop(gather::split_rows(&p.rows("x", 64), 96)));
}

fn mhc_mixes(p: &Pattern) -> (poem::Value, poem::Value) {
    let normed = elemwise::hc_rmsnorm_f32(&p.rows("streams", 256), 1e-6);
    let mixes = elemwise::hc_project(&normed, &p.weight("dynamic", [24, 256]), 4);
    (normed, mixes)
}

#[test]
fn an_mhc_norm_read_elsewhere_stays_written() {
    let fused = fuse(
        trace(|p| {
            let (normed, _) = mhc_mixes(p);
            elemwise::silu(&normed);
        }),
        &["fused.hc_prenorm_project"],
    );
    assert!(
        !ops(&fused).iter().any(|s| s == "fused.hc_prenorm_project"),
        "normed read elsewhere must not fuse: {:?}",
        ops(&fused)
    );
    assert_eq!(
        ops(&fused).last().map(String::as_str),
        Some("elemwise.unary")
    );
}

/// One gated-delta decode step (one key head, two value heads of 128), the
/// conv's output handed to `read` as well when it is given.
fn gdn_step(p: &Pattern, read_conv: bool) -> poem::Value {
    let qkvz = p.rows("qkvz", 6 * 128);
    let (qkv, _) = gather::split_rows(&qkvz, 4 * 128);
    let conv = ssm::causal_conv1d(
        &qkv,
        &p.weight("conv", [4 * 128, 4]),
        None,
        p.cache("conv_state"),
        4,
    );
    let gates = ssm::gdn_gates(
        &p.rows("ba", 4),
        &p.weight("dt_bias", [2]),
        &p.weight("a_log", [2]),
    );
    let y = ssm::gated_delta(&conv, &gates, p.cache("state"), 1, 2, 128, 128);
    if read_conv {
        elemwise::silu(&conv);
    }
    y
}

#[test]
fn a_gated_delta_step_whose_conv_is_read_elsewhere_stays_apart() {
    let fused = fuse(
        trace(|p| drop(gdn_step(p, true))),
        &["fused.gdn_step", "fused.gdn_gates"],
    );
    assert_eq!(
        ops(&fused),
        [
            "gather.split_cols",
            "ssm.causal_conv1d",
            "fused.gdn_gates",
            "ssm.gated_delta",
            "elemwise.unary"
        ]
    );
}

const NORM_PRODUCT: &[&str] = &[
    "fused.residual_add_rmsnorm_matmul",
    "fused.residual_add_rmsnorm",
    "fused.matmul_swiglu_matmul",
];

/// Normed rows another op reads too (an adapter's correction beside the
/// projection, a second product) fold with one product and land for the
/// rest.
#[test]
fn a_residual_norm_read_elsewhere_too_folds_into_its_first_product() {
    let fused = fuse(
        trace(|p| {
            let y_out = elemwise::residual_add(&p.rows("x", 64), &p.rows("y", 64));
            let normed = elemwise::rmsnorm(&y_out, &p.weight("norm", [64]), 1e-6);
            elemwise::silu(&linear::matmul(&normed, &p.weight("a", [256, 64])));
            elemwise::silu(&linear::matmul(&normed, &p.weight("b", [256, 64])));
        }),
        NORM_PRODUCT,
    );
    let ops = ops(&fused);
    assert_eq!(
        ops.iter()
            .filter(|op| op.as_str() == "fused.residual_add_rmsnorm_matmul")
            .count(),
        1,
        "{ops:?}"
    );
    assert_eq!(
        ops.iter()
            .filter(|op| op.as_str() == "linear.matmul")
            .count(),
        1,
        "{ops:?}"
    );
    assert!(
        !ops.iter().any(|op| op == "fused.residual_add_rmsnorm"),
        "{ops:?}"
    );
}

/// A residual norm feeding a dense MLP folds with the whole MLP where the
/// norm-and-MLP rule runs.
#[test]
fn a_residual_norm_before_a_dense_mlp_folds_with_it() {
    let rules = [
        "fused.residual_add_rmsnorm_matmul_swiglu_matmul",
        "fused.residual_add_rmsnorm_matmul",
        "fused.residual_add_rmsnorm",
        "fused.matmul_swiglu_matmul",
    ];
    let fused = fuse(
        trace(|p| {
            let y_out = elemwise::residual_add(&p.rows("x", 64), &p.rows("y", 64));
            let normed = elemwise::rmsnorm(&y_out, &p.weight("norm", [64]), 1e-6);
            let packed = linear::matmul(&normed, &p.weight("gate_up", [128, 64]));
            let h = linear::glu(&packed, GluAct::Swiglu, Some(64), None, None, None);
            elemwise::silu(&linear::matmul(&h, &p.weight("down", [64, 64])));
            elemwise::silu(&y_out);
        }),
        &rules,
    );
    assert_eq!(
        ops(&fused),
        [
            "fused.residual_add_rmsnorm_matmul_swiglu_matmul",
            "elemwise.unary",
            "elemwise.unary"
        ]
    );
}

#[test]
fn a_bound_held_once_is_no_per_channel_clamp() {
    let clamped = |width: u64| {
        trace(|p| {
            let x = elemwise::cast(&p.rows("x", 768), poem_ir::Dtype::F32);
            let lo = elemwise::weight_val(&x, &p.weight("lo", [width]));
            let hi = elemwise::weight_val(&x, &p.weight("hi", [width]));
            elemwise::cast(
                &elemwise::min(&elemwise::max(&x, &lo), &hi),
                poem_ir::Dtype::Bf16,
            );
        })
    };
    assert_eq!(ops(&fuse(clamped(768), &["fused.clamp"])), ["fused.clamp"]);
    assert!(!ops(&fuse(clamped(1), &["fused.clamp"])).contains(&"fused.clamp".to_string()));
}

/// A kernel written for two rows reads each at its own row, so a vector
/// every row shares (a layer scale) stays with the ops that broadcast it.
#[test]
fn a_shared_vector_is_not_matched_as_rows() {
    let product = |b: Vec<Dim>| {
        let t = trace(|p| {
            let a = elemwise::cast(&p.rows("a", 64), Dtype::F32);
            let b = elemwise::cast(&p.tensor("b", b, Dtype::Bf16), Dtype::F32);
            elemwise::cast(&elemwise::mul(&a, &b), Dtype::Bf16);
        });
        ops(&fuse(t, &["fused.mul_rounded"]))
    };
    let fused = ["fused.mul_rounded"];
    assert_eq!(product(vec![Dim::Tokens, Dim::Const(64)]), fused);
    assert_ne!(product(vec![Dim::Const(64)]), fused);
}
