//! `poem_ir::canon` names a trace's values by what defines them, so a forward
//! that records the same ops in another order is the same trace, and one that
//! computes something else is not.

use poem_ir::{Platform, Trace, canon};

use crate::equivalence::family::edited_files;

const ENTRY: &str = "llama31_8b.poem";
const DEPLOYMENT: &str = "llama31_8b-bf16-kv-bf16";

/// Llama 3.1 8B's trace, its family's forward edited by `edits`
/// (`(was, is)` in `lib/llama3.poem`), under the deployment's knobs.
fn traced(edits: &[(&str, &str)]) -> Trace {
    let d = poem_compiler::testing::deployment(DEPLOYMENT);
    let knobs = &d.program().expect("a program serves it").knobs;
    let edits: Vec<_> = edits
        .iter()
        .map(|&(was, is)| ("lib/llama3.poem", was, is))
        .collect();
    edited_files(ENTRY, &edits)
        .unwrap_or_else(|why| panic!("{why}"))
        .trace(&d.name, Platform::Cuda, knobs)
        .unwrap_or_else(|why| panic!("{why:#}"))
}

/// The forward's token table read before its positions and their scaling,
/// rather than after.
const EMBEDDED_FIRST: (&str, &str) = (
    "        positions = inputs.positions()\n",
    "        y = s.embed(inputs.tokens())\n        positions = inputs.positions()\n",
);
const EMBEDDED_LATER: (&str, &str) = (
    "        d = getattr(s, \"mtp\", None)\n        y = s.embed(inputs.tokens())\n",
    "        d = getattr(s, \"mtp\", None)\n",
);

#[test]
fn a_trace_is_the_same_whatever_order_it_was_recorded_in() {
    let stock = poem_compiler::testing::deployment(DEPLOYMENT)
        .recorded(Platform::Cuda)
        .unwrap_or_else(|why| panic!("{}", why.0));
    assert_eq!(canon::difference(&stock, &stock), None, "a trace is itself");
    assert_eq!(
        canon::difference(&stock, &traced(&[])),
        None,
        "the entry opened beside its library is the deployment's"
    );

    let earlier = traced(&[EMBEDDED_LATER, EMBEDDED_FIRST]);
    assert_ne!(stock.nodes, earlier.nodes, "the table was read elsewhere");
    assert_eq!(
        canon::difference(&stock, &earlier),
        None,
        "and it is the same trace"
    );

    // The final norm at another epsilon is another computation.
    let unlike = traced(&[
        EMBEDDED_LATER,
        EMBEDDED_FIRST,
        (
            "final_norm = rmsnorm(c.hidden, eps = c.eps)",
            "final_norm = rmsnorm(c.hidden, eps = c.eps * 2.0)",
        ),
    ]);
    let why = canon::difference(&stock, &unlike).expect("a changed op is a changed trace");
    assert!(
        why.contains("nodes"),
        "named by the node that differs: {why}"
    );
}
