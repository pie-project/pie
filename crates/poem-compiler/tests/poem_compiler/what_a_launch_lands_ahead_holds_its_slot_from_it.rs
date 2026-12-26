//! Metal lands both halves of a product's rows with the product, where a
//! split alone reads it. An op between the two that reads a value for the
//! last time runs after that launch, so the halves may not be seated on what
//! it reads: they are live from the product on.

use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};
use poem_ir::{Gather, Linear, Operands, Operation, Trace, ValueId};

const VOCAB: u32 = 64;
const HIDDEN: u64 = 128;

struct Split;

impl ForwardHybrid for Split {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let weight = |name: &str, rows: u64| Weight::sym(name, [rows, HIDDEN], Dtype::Bf16);
        let table = weight("embed", u64::from(VOCAB));
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let early = ops::elemwise::residual_add(&x, &x);
        let product = ops::linear::matmul(&x, &weight("w", 2 * HIDDEN));
        let between = ops::elemwise::residual_add(&early, &x);
        let halves = ops::gather::split_cols(&product, &[HIDDEN as u32, HIDDEN as u32]);
        let y = ops::elemwise::residual_add(&halves[0], &halves[1]);
        let y = ops::elemwise::residual_add(&y, &between);
        poem::output("logits", &ops::linear::lm_head(&y, &table), None);
    }
}

/// The product's node, its split's, and the split's halves.
fn places(trace: &Trace) -> (u32, u32, Vec<ValueId>) {
    let at = |is: &dyn Fn(&Operation) -> bool| {
        let node = trace.nodes.iter().position(|node| is(&node.op));
        node.expect("the program holds it") as u32
    };
    let product = at(&|op| matches!(op, Operation::Linear(Linear::Matmul { logits: false, .. })));
    let split = at(&|op| matches!(op, Operation::Gather(Gather::SplitCols { .. })));
    let mut halves = Vec::new();
    trace.nodes[split as usize].op.outputs(&mut halves);
    (product, split, halves)
}

#[test]
fn what_a_launch_lands_ahead_holds_its_slot_from_it() {
    for (platform, ahead) in [(Platform::Metal, true), (Platform::Cuda, false)] {
        let trace = trace_hybrid("split", &Split, platform);
        let (product, split, halves) = places(&trace);
        assert!(product + 1 < split, "an op runs between the two");
        let budget = poem_compiler::Budget::new(4, 16);
        let plan =
            poem_compiler::compile(&trace, &budget, &poem_compiler::DeviceProfile::default())
                .expect("it compiles");
        for half in halves {
            let slot = plan.arena.root(half);
            let span = plan.arena.spans[slot.0 as usize].expect("a half has a slot");
            let from = if ahead { product } else { split };
            assert_eq!(span.first, from, "{platform:?}: v{}", half.0);
        }
    }
}
