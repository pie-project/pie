use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::{Def, Elemwise, Gather, Operands, Operation, RuntimeInput, Trace, ValueId};

fn trace_of(stem: &str) -> Option<Trace> {
    let deployed = poem_compiler::catalog::deployment(&format!("{stem}-bf16-kv-bf16"))?;
    deployed.try_trace(poem_ir::Platform::Cuda).ok()
}

/// The positions each lane class of `stem` holds, where it reads tables.
fn positions(stem: &str) -> Vec<Option<u32>> {
    let trace = trace_of(stem).unwrap_or_else(|| panic!("`{stem}` traces"));
    let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(65536, 4));
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default()).unwrap();
    let classes = poem_exec::feeds::lane_classes(&trace, &compiled, &[]);
    let mut held: Vec<_> = classes
        .classes
        .iter()
        .map(|class| class.positions)
        .collect();
    held.sort_unstable();
    held.dedup();
    held
}

/// Each class of its own table: Whisper's encoder reads 1500 rows and its
/// decoder 448, beside a memory that reads none; BART reads its table two
/// rows past each position.
#[test]
fn a_lane_class_holds_the_positions_its_table_does() {
    assert_eq!(positions("whisper"), [None, Some(448), Some(1500)]);
    assert_eq!(positions("bart"), [None, Some(1024)]);
    assert_eq!(positions("gpt2"), [Some(1024)]);
}

/// A constant moves a table whichever side of the sum it stands.
#[test]
fn a_table_is_read_past_a_constant_on_either_side() {
    use poem::star::{Knobs, Program, Source};
    for moved in ["at + 2.0", "fill_like(at, 2.0) + at"] {
        let program = format!(
            r#"def forward(s, inputs):
    at = inputs.positions().cast(dtype.f32)
    ids = ({moved}).cast(dtype.i32)
    x = ops.gather.embed(inputs.tokens(), s.table, 16) + ops.gather.embed(ids, s.pos, 12)
    output("y", x)

def model():
    return program(struct(table = weight([16, 8]), pos = weight([12, 8])), forward)
"#
        );
        let trace = Program::open(&Source::files([("m.poem", program)]).unwrap(), "m.poem")
            .and_then(|p| p.trace("m", poem_ir::Platform::Cuda, &Knobs::default()))
            .unwrap_or_else(|e| panic!("{moved}: {e:#}"));
        assert_eq!(trace.position_limit(), Some(10), "{moved}");
    }
}

/// What `value` is computed of: its lane's positions, and anything else but
/// constants (a picture's cell is of its clip's grid as well).
fn sources(trace: &Trace, value: ValueId, seen: &mut Vec<bool>) -> (bool, bool) {
    if std::mem::replace(&mut seen[value.0 as usize], true) {
        return (false, false);
    }
    let mut read = (false, false);
    let mut add = |value: ValueId| {
        let of = sources(trace, value, seen);
        read = (read.0 | of.0, read.1 | of.1);
    };
    match &trace.values[value.0 as usize].def {
        Def::Input(RuntimeInput::Positions) => return (true, false),
        Def::Op(node) => match &trace.nodes[*node as usize].op {
            Operation::Elemwise(Elemwise::Fill { .. }) => {}
            op => {
                let mut inputs = Vec::new();
                op.inputs(&mut inputs);
                inputs.into_iter().for_each(&mut add);
            }
        },
        Def::Merge(arms) => arms.iter().for_each(|&(arm, _)| add(arm)),
        _ => return (false, true),
    }
    read
}

/// The programs whose moved positions stay in their table by another
/// statement: SAM 2 clamps its token's index into it; VGGT's picture is
/// exactly the rows its input states, its specials and a patch a table row;
/// FLiTo clamps its picture's and its times', and its latents are exactly the
/// rows their input states, one a table row past the times.
const HELD: [&str; 3] = ["flito", "sam2", "vggt"];

/// No other program of the catalog looks a table up at positions it moves in
/// a way `Trace::position_tables` does not follow: one that did would serve
/// lanes past its table.
#[test]
fn every_position_table_of_the_catalog_is_seen() {
    let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
    let found =
        poem_compiler::testing::over_traced(&formats, poem_ir::Platform::Cuda, |row, trace| {
            let tables = trace.position_tables();
            let unseen: Vec<String> = (trace.nodes.iter().enumerate())
                .filter_map(|(at, node)| match node.op {
                    Operation::Gather(Gather::Embed { ids, vocab, .. }) => {
                        let mut seen = vec![false; trace.values.len()];
                        let position = sources(trace, ids, &mut seen) == (true, false);
                        (position && !tables.iter().any(|&(table, _)| table == at))
                            .then(|| format!("{}: node {at} of {vocab} rows", row.name))
                    }
                    _ => None,
                })
                .collect();
            let held = HELD.contains(&row.name.split(['(', '-']).next().unwrap_or(""));
            (tables.len(), if held { Vec::new() } else { unseen })
        });
    assert!(found.iter().any(|(tables, _)| *tables > 0));
    let unseen: Vec<&String> = found.iter().flat_map(|(_, unseen)| unseen).collect();
    assert!(unseen.is_empty(), "{unseen:#?}");
}
