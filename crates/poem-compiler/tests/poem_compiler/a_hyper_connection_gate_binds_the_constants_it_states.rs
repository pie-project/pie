//! A hyper-connection gate binds the form and constants its nodes state,
//! from the lib helper's node order and from the Rust builder's: Hunyuan
//! 4's independent gates were bound as the combined form at the default
//! constants, and refused on XLA ("the mix row is [2M + M²]"). A fold
//! before the gates (`fused.hc_fold_pre`) states its own column iota, of
//! its streams' whole width: the gates' streams are the width of the iota
//! their logits gather by, not of the first iota in the span.

use std::collections::BTreeMap;

use poem::ops::elemwise;
use poem::pattern::template;
use poem_compiler::fuse::select::annotate_specs;
use poem_compiler::kernels;
use poem_ir::{BoundAttr, Dim, Dtype, Trace};

const HYPER: [(&str, &str); 2] = [
    (
        "//lib/hyper.poem",
        include_str!("../../../../models/lib/hyper.poem"),
    ),
    (
        "//lib/norm.poem",
        include_str!("../../../../models/lib/norm.poem"),
    ),
];

/// Every `fused.hc_gates` call's attrs in `trace`, once covered. (The
/// combined pattern is traced at 20 Sinkhorn rounds, and a gate matches it
/// only at as many.)
fn bound(trace: Trace) -> Vec<Vec<BoundAttr>> {
    bound_as(trace, "fused.hc_gates")
}

/// Every `symbol` call's attrs in `trace`, once covered.
fn bound_as(trace: Trace, symbol: &str) -> Vec<Vec<BoundAttr>> {
    let catalog = kernels::catalog_for_symbols(&[symbol]);
    let covered = annotate_specs(trace, &catalog, &BTreeMap::new());
    covered
        .covers
        .iter()
        .flat_map(|c| &c.candidates)
        .filter_map(|cand| cand.call.as_ref())
        .filter(|call| call.symbol == symbol)
        .map(|call| call.attrs.to_vec())
        .collect()
}

/// `[independent, streams, gate_eps, alpha, sinkhorn]`.
fn attrs(independent: bool, streams: u32, eps: f32, alpha: f32, sinkhorn: u32) -> Vec<BoundAttr> {
    vec![
        BoundAttr::Bool(independent),
        BoundAttr::U32(streams),
        BoundAttr::F32(eps),
        BoundAttr::F32(alpha),
        BoundAttr::U32(sinkhorn),
    ]
}

#[test]
fn a_hyper_connection_gate_binds_the_constants_it_states() {
    let snippet = r#"
load("//lib/hyper.poem", "hc_fold", "hc_gates", "hc_gates_independent", "hc_project", "hc_rmsnorm_f32")
load("//lib/norm.poem", "rmsnorm")

def _case(name, build):
    pattern_def(
        symbol = name + "::fused.hc_gates",
        patterns = [build],
        ins = [],
        outs = ["out"],
        attrs = [],
        priority = 1,
    )

_case("independent", lambda p: p.export("out", hc_gates_independent(p.tensor("m", ["tokens", 8], dtype.f32), p.rows("s", 512), p.weight("sc", [2]), p.weight("ba", [8]), 4, 0.003, 1.75)[0]))
def _fold_pre(p):
    streams = hc_fold(p.rows("x", 64), p.rows("r", 256), p.tensor("pi", ["tokens", 4], dtype.f32), p.tensor("ci", ["tokens", 16], dtype.f32))
    p.export("folded", streams)
    mixes = hc_project(hc_rmsnorm_f32(streams, 0.0004), p.weight("pl", [24, 256]), 4)
    x, post, comb = hc_gates(mixes, streams, p.weight("sc", [3]), p.weight("ba", [24]), 4, 0.003, 1.75, 20)
    p.export("post", post)
    p.export("comb", comb)
    p.export("y", rmsnorm(x, p.weight("w", [64]), 0.0002))

pattern_def(symbol = "fold_pre::fused.hc_fold_pre", patterns = [_fold_pre], ins = [], outs = ["y"], attrs = [], priority = 1)

_case("combined", lambda p: p.export("out", hc_gates(p.tensor("m", ["tokens", 24], dtype.f32), p.rows("s", 512), p.weight("sc", [3]), p.weight("ba", [24]), 4, 0.002, 1.5, 20)[0]))
"#;
    let cases = poem::star::pattern::eval_pattern_source("hc_cases.poem", snippet, &HYPER)
        .expect("the gates trace");
    let want = [
        ("independent", attrs(true, 4, 0.003, 1.75, 0)),
        ("combined", attrs(false, 4, 0.002, 1.5, 20)),
    ];
    for (case, want) in want {
        let spec = cases
            .iter()
            .find(|s| s.symbol.starts_with(&format!("{case}::")))
            .expect("the case is traced");
        assert_eq!(
            bound(spec.alts[0].trace.clone()),
            [want],
            "the lib helper's {case} gates"
        );
    }

    // `[mix_eps, streams, gate_eps, alpha, sinkhorn, norm_eps]`, its fold's
    // iota 256 wide (4 streams of 64).
    let spec = cases
        .iter()
        .find(|s| s.symbol.starts_with("fold_pre::"))
        .expect("the fold and gates trace");
    assert_eq!(
        bound_as(spec.alts[0].trace.clone(), "fused.hc_fold_pre"),
        [vec![
            BoundAttr::F32(0.0004),
            BoundAttr::U32(4),
            BoundAttr::F32(0.003),
            BoundAttr::F32(1.75),
            BoundAttr::U32(20),
            BoundAttr::F32(0.0002),
        ]],
        "the lib helpers' fold and gates"
    );

    let built = template(|p| {
        let mixes = p.tensor("m", vec![Dim::Tokens, Dim::Const(24)], Dtype::F32);
        let (x, _, _) = elemwise::hc_gates(
            &mixes,
            &p.rows("s", 512),
            &p.weight("sc", [3]),
            &p.weight("ba", [24]),
            4,
            0.002,
            1.5,
            20,
        );
        p.export("out", &x);
    })
    .trace;
    assert_eq!(
        bound(built),
        [attrs(false, 4, 0.002, 1.5, 20)],
        "the Rust builder's gates"
    );
}
