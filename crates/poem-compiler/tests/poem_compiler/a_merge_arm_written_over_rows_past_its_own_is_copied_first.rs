//! A merge lands every arm in its column in place. An arm whose column a
//! node writes over rows past the arm's, once another arm holds its rows (the
//! arm computed over every row and restricted only as it joins, or turned in
//! place over such a value), is copied over its own rows before it joins;
//! the carve refuses a merge where it is not, rather than let one arm
//! overwrite another's rows.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_compiler::{Budget, DeviceProfile, Error};
use poem_ir::{Def, Elemwise, Operation, Trace, ValueId};

/// `y` the last merge, of `kept` and `zeroed` rows: `kept`'s arm as `arm`
/// writes it, over a value both read out (one only `kept` rows read is
/// computed over them alone).
fn trace(arm: &str) -> Trace {
    let entry = format!(
        r#"
def forward(s, inputs):
    switch("side", ["kept", "zeroed"])
    kept = fact.switch("side", "kept")
    x = s.embed(inputs.tokens())
    zeroed = ops.elemwise.scale(0.0, x.on(~kept))
    doubled = ops.elemwise.scale(2.0, x)
    output("doubled", ops.linear.lm_head(doubled.read(), s.head))
    at = inputs.input("at", "row", 1, dtype.f32)
{arm}
    y = merge([turned, zeroed])
    output("logits", ops.linear.lm_head(y.read(), s.head))

def model():
    return program(struct(
    embed = embed(64, 128),
    head = linear(128, 64),
), forward)
"#
    );
    Program::open(
        &Source::files([("merge.poem", entry)]).unwrap(),
        "merge.poem",
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
    .trace("merge-arms", Platform::Cuda, &Knobs::default())
    .unwrap_or_else(|e| panic!("{e:#}"))
}

/// Two classes each land their own rows in place over one value both read,
/// as two towers do in one embedding, and join their arms apart: the second's
/// rows are none of the first merge's, so nothing there is overwritten.
#[test]
fn a_class_lands_its_rows_in_a_column_another_class_s_merge_holds() {
    let entry = r#"
def forward(s, inputs):
    switch("side", ["one", "two"])
    x = s.embed(inputs.tokens())
    arms = []
    for name in ["one", "two"]:
        own = x.on(fact.switch("side", name))
        apart = own.on(~fact.media) + own.on(~fact.media)
        turned = ops.elemwise.rope_axes(own.on(fact.media), inputs.input("at", "row", 1, dtype.f32).on(fact.switch("side", name)).on(fact.media), [64, 0, 0, 0], [1e4] * 4, "neox", 64, 64)
        arms.append(merge([turned, apart]))
    y = merge(arms)
    output("logits", ops.linear.lm_head(y.read(), s.head))

def model():
    return program(struct(
    embed = embed(64, 128),
    head = linear(128, 64),
), forward)
"#;
    let trace = Program::open(
        &Source::files([("merge.poem", entry.to_string())]).unwrap(),
        "merge.poem",
    )
    .and_then(|program| program.trace("merge-arms", Platform::Cuda, &Knobs::default()))
    .unwrap_or_else(|e| panic!("{e:#}"));
    carve(&trace).unwrap_or_else(|e| panic!("both land in the one column: {e}"));
}

/// The arm computed over every row, restricted only as it joins.
const WIDE: &str = "    turned = doubled.on(kept)";
/// The arm turned in place over a value computed over every row.
const IN_PLACE: &str = "    turned = ops.elemwise.rope_axes(doubled.on(kept), at.on(kept), [64, 0, 0, 0], [1e4] * 4, \"neox\", 64, 64)";

fn carve(trace: &Trace) -> Result<(), Error> {
    poem_compiler::compile(trace, &Budget::new(2, 64), &DeviceProfile::default()).map(|_| ())
}

/// The last merge's arms.
fn last_merge(trace: &Trace) -> (ValueId, Vec<ValueId>) {
    let (at, arms) = (trace.values.iter().enumerate())
        .rev()
        .find_map(|(at, decl)| match &decl.def {
            Def::Merge(arms) => Some((at, arms.iter().map(|(arm, _)| *arm).collect())),
            _ => None,
        })
        .expect("a merge");
    (ValueId(at as u32), arms)
}

/// The value `copy` copies, where a cast to its own dtype writes it.
fn copied(trace: &Trace, copy: ValueId) -> Option<ValueId> {
    let Def::Op(node) = trace.values[copy.0 as usize].def else {
        return None;
    };
    match &trace.nodes[node as usize].op {
        Operation::Elemwise(Elemwise::Cast { x, .. }) => Some(*x),
        _ => None,
    }
}

#[test]
fn a_merge_arm_written_over_rows_past_its_own_is_copied_first() {
    for (what, arm) in [
        ("computed over every row", WIDE),
        ("turned in place", IN_PLACE),
    ] {
        let mut trace = trace(arm);
        carve(&trace).unwrap_or_else(|e| panic!("{what}: the merge carves: {e}"));
        let (merge, arms) = last_merge(&trace);
        let source = copied(&trace, arms[0])
            .unwrap_or_else(|| panic!("{what}: the arm joins as a copy over its own rows"));
        assert!(
            copied(&trace, arms[1]).is_none(),
            "{what}: the arm written first lands in place"
        );

        // Without the copy, the arm's column is written over the other's rows.
        let Def::Merge(joined) = &mut trace.values[merge.0 as usize].def else {
            unreachable!()
        };
        joined[0].0 = source;
        match carve(&trace) {
            Err(Error::MergeArmOverwrites { merge: m, .. }) => assert_eq!(m, merge, "{what}"),
            other => panic!("{what}: an arm landing over another's rows carves: {other:?}"),
        }
    }
}
