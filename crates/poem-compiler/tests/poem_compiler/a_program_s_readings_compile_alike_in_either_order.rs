//! A program's readings may be stated in any order: two readings over rows
//! and one over a clip's voxels compile, and compile to the same schedule,
//! whether the clip's is stated between the rows' or after them. Each row
//! axis's ops run as one stretch (`poem_ir::units::gather`).

use poem::fact::switch_is;
use poem::ops::elemwise;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, trace_hybrid};
use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::{Guard, InputAxis, Trace};

/// The readings `rows.a`, `clip` and `rows.b`, stated in `order`.
struct Readings {
    order: [&'static str; 3],
}

impl ForwardHybrid for Readings {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["rows.a", "clip", "rows.b"]);
        for reading in self.order {
            let arm = inputs.on(switch_is("reading", reading));
            if reading == "clip" {
                let g = arm.grid();
                let x = arm.input("frames", Dtype::Bf16, InputAxis::Voxel, 8, None);
                poem::output("clip", &elemwise::silu(&x), Some(&g));
            } else {
                let x = arm.input(reading, Dtype::Bf16, InputAxis::Row, 8, None);
                poem::output(reading, &elemwise::silu(&x), None);
            }
        }
    }
}

fn traced(order: [&'static str; 3]) -> Trace {
    trace_hybrid("readings", &Readings { order }, Platform::Cuda)
}

/// The schedule a trace runs: each op's kind and the fact it runs under,
/// by what the fact says (a fact's number is the order it was first read).
fn schedule(trace: &Trace) -> Vec<String> {
    trace
        .nodes
        .iter()
        .map(|node| {
            let op = format!("{:?}", node.op);
            let kind = op.split(['(', '{', ' ']).next().unwrap_or_default();
            let fact = match node.guard {
                Guard::Fact(bit) => format!("{:?}", trace.facts.table[usize::from(bit)]),
                ref other => format!("{other:?}"),
            };
            format!("{kind} {fact}")
        })
        .collect()
}

#[test]
fn a_program_s_readings_compile_alike_in_either_order() {
    let budgets = Budgets::of(Budget::new(4, 64)).with_voxels(VoxelLadder::new(256, 4));
    let between = traced(["rows.a", "clip", "rows.b"]);
    let after = traced(["rows.a", "rows.b", "clip"]);
    for trace in [&between, &after] {
        compile_axes(trace, &budgets, &DeviceProfile::default())
            .unwrap_or_else(|why| panic!("the readings compile: {why}"));
    }
    assert_eq!(
        schedule(&between),
        schedule(&after),
        "the clip's reading stated between the rows' runs after them"
    );
}
