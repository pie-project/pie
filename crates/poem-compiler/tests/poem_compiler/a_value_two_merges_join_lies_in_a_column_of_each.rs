//! A merge's arm that is read again, by a later merge or by a node, is copied
//! for its merge where it is made: were they in one column, an op written in
//! place over the merge's rows would write over the arm, and a later merge's
//! other arm over rows the first is still read from. The carve refuses a plan that
//! has a value read after its rows were written over, whichever of the two
//! wrote them.

use std::collections::BTreeMap;

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_compiler::arena::columns;
use poem_compiler::overwrite::{Reader, overwritten};
use poem_compiler::{Budget, Budgets, DeviceProfile, Error, fuse, kernels};
use poem_ir::{Def, Elemwise, Operands as _, Operation, Trace, ValueId};

/// Two streams, `y` their rows turned `turns` times by a residual add that
/// lands over its second operand, and `came` one's rows as they came beside
/// zeros for the other's, both read out.
fn trace(platform: Platform, turns: usize) -> Trace {
    let entry = format!(
        r#"
def residual_add(x, y):
    xf, yf = x.cast(dtype.f32), y.cast(dtype.f32)
    return (yf + xf).cast(y.dtype)

def forward(s, inputs):
    switch("stream", ["text", "audio"])
    is_audio = fact.switch("stream", "audio")
    x = s.embed(inputs.tokens())
    text = ops.elemwise.scale(1.0, x.on(~is_audio))
    audio = ops.elemwise.scale(-1.0, x.on(is_audio))
    y = merge([text, audio])
    for _ in range({turns}):
        y = residual_add(ops.elemwise.scale(1.0, y), y)
    came = merge([ops.elemwise.scale(0.0, text), audio])
    both = ops.gather.concat_cols([y, came])
    output("rows", both.read())

def model():
    return program(struct(embed = embed(64, 128)), forward)
"#
    );
    let source = Source::files([("merged.poem", entry)]).unwrap();
    let trace = Program::open(&source, "merged.poem")
        .unwrap_or_else(|e| panic!("{e:#}"))
        .trace("merged-twice", platform, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    let catalog = kernels::builtin_catalog(platform.backend());
    fuse::select::annotate_specs(trace, &catalog, &BTreeMap::new())
}

fn compiled(trace: &Trace) -> Result<poem_compiler::CompiledModel, Error> {
    poem_compiler::compile(trace, &Budget::new(2, 64), &DeviceProfile::default())
}

/// `trace` with its merges joining what each copied arm is a copy of.
fn uncopied(mut trace: Trace) -> (Trace, usize) {
    let source: BTreeMap<ValueId, ValueId> = (trace.nodes.iter())
        .filter_map(|node| match node.op {
            Operation::Elemwise(Elemwise::Cast { x, y })
                if trace.values[x.0 as usize].ty == trace.values[y.0 as usize].ty =>
            {
                Some((y, x))
            }
            _ => None,
        })
        .collect();
    let mut undone = 0;
    for decl in &mut trace.values {
        if let Def::Merge(arms) = &mut decl.def {
            for (arm, _) in arms {
                if let Some(of) = source.get(arm) {
                    *arm = *of;
                    undone += 1;
                }
            }
        }
    }
    (trace, undone)
}

/// The platforms whose kernels write a residual add in place (Cerebras has no
/// launch kernels, so nothing of its plan is).
const PLATFORMS: [Platform; 5] = [
    Platform::Cuda,
    Platform::Metal,
    Platform::Wgpu,
    Platform::Vulkan,
    Platform::Xla,
];

#[test]
fn a_value_two_merges_join_lies_in_a_column_of_each() {
    for (platform, turns) in PLATFORMS.into_iter().flat_map(|p| [(p, 0), (p, 3)]) {
        let trace = trace(platform, turns);
        let what = format!("{platform:?}, turned {turns} times");
        let model = compiled(&trace).unwrap_or_else(|why| panic!("{what}: {why}"));
        assert!(
            overwritten(&trace, &model.classes, &model.arena.placements).is_empty(),
            "{what}"
        );
        // Joined twice as it is, its rows are written over: in place where
        // `y` is turned, and by the later merge's zeros where it is read as
        // it was.
        let (joined, undone) = uncopied(trace);
        // (the audio's, which both join; and turned, the text's, read again
        // for its zeros)
        assert_eq!(undone, if turns == 0 { 1 } else { 2 }, "{what}");
        let Err(Error::Overwritten { how, node, op, .. }) = compiled(&joined) else {
            panic!("{what}: a plan that reads rows written over is carved");
        };
        let wrote = &joined.nodes[node as usize].op;
        assert_eq!(wrote.name(), op, "{what}");
        let expected = if turns == 0 {
            "landing in the rows they share"
        } else {
            "in place"
        };
        assert_eq!(how, expected, "{what}: {op}");
    }
}

/// Of a plan that joins the arm itself both reads are found: the arm the
/// second merge joins, the adds written in place over it, and the turned rows
/// read out once the second merge's zeros lie in them.
#[test]
fn every_read_of_rows_written_over_is_found() {
    let whole = trace(Platform::Vulkan, 3);
    let model = compiled(&whole).unwrap();
    let (joined, _) = uncopied(whole);
    let columns = columns(
        &joined,
        &Budgets::of(Budget::new(2, 64)),
        &model.classes,
        &model.concurrency,
    )
    .unwrap();
    let found = overwritten(&joined, &model.classes, &columns);
    let over = |in_place: bool| -> Vec<&'static str> {
        (found.iter().filter(|read| read.in_place == in_place))
            .map(|read| match read.by {
                Reader::Node(node) => joined.nodes[node as usize].op.name(),
                Reader::Output(_) => "output",
            })
            .collect()
    };
    assert!(over(true).contains(&"gather.concat_cols"), "{found:?}");
    assert!(over(false).contains(&"gather.concat_cols"), "{found:?}");
}
