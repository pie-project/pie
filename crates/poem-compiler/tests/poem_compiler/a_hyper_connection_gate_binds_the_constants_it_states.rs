//! A hyper-connection gate binds the form and constants its nodes state,
//! from the lib helper's node order and from the Rust builder's: Hunyuan
//! 4's independent gates were bound as the combined form at the default
//! constants, and refused on XLA ("the mix row is [2M + M²]").

use std::collections::BTreeMap;

use poem::ops::elemwise;
use poem::pattern::template;
use poem_compiler::fuse::select::annotate_specs;
use poem_compiler::kernels;
use poem_ir::{BoundAttr, Dim, Dtype, Trace};

const HYPER: [(&str, &str); 1] = [(
    "//lib/hyper.poem",
    include_str!("../../../../models/lib/hyper.poem"),
)];

/// Every `fused.hc_gates` call's attrs in `trace`, once covered. (The
/// combined pattern is traced at 20 Sinkhorn rounds, and a gate matches it
/// only at as many.)
fn bound(trace: Trace) -> Vec<Vec<BoundAttr>> {
    let catalog = kernels::catalog_for_symbols(&["fused.hc_gates"]);
    let covered = annotate_specs(trace, &catalog, &BTreeMap::new());
    covered
        .covers
        .iter()
        .flat_map(|c| &c.candidates)
        .filter_map(|cand| cand.call.as_ref())
        .filter(|call| call.symbol == "fused.hc_gates")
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
load("//lib/hyper.poem", "hc_gates", "hc_gates_independent")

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
