//! Llama 4 weighs a routed expert's input by its route, not its output (its
//! `Llama4TextMoe` scales the hidden rows by the router's sigmoid before the
//! experts read them): a SwiGLU of a scaled row is not the scaled SwiGLU. So
//! the routed gate and up read the rows times their route's weight, at the
//! rows' dtype, and the shared expert the rows as they are.

use poem::star::Knobs;
use poem_ir::{BinaryOp, Elemwise, Linear, Operation, Platform, ValueId};

#[test]
fn llama4_s_experts_read_their_input_weighed_by_its_route() {
    let entry = "llama4(experts=16,layers=1,size=scout)";
    let trace = crate::programs::program(entry)
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    let ops: Vec<&Operation> = trace.nodes.iter().map(|n| &n.op).collect();
    let route = ops
        .iter()
        .find_map(|op| match op {
            Operation::Linear(Linear::MoeRoute { weights, .. }) => Some(*weights),
            _ => None,
        })
        .expect("the layer routes");
    let rounded: Vec<ValueId> = ops
        .iter()
        .filter_map(|op| match op {
            Operation::Elemwise(Elemwise::Cast { x, y }) if *x == route => Some(*y),
            _ => None,
        })
        .collect();
    let weighed: Vec<ValueId> = ops
        .iter()
        .filter_map(|op| match op {
            Operation::Elemwise(Elemwise::Binary {
                x,
                y,
                z,
                op: BinaryOp::Mul,
            }) if rounded.contains(x) || rounded.contains(y) => Some(*z),
            _ => None,
        })
        .collect();
    let reads: Vec<ValueId> = ops
        .iter()
        .filter_map(|op| match op {
            Operation::Linear(Linear::IndexedMatmul { x, .. }) => Some(*x),
            _ => None,
        })
        .collect();
    assert_eq!(
        reads.iter().filter(|x| weighed.contains(x)).count(),
        2,
        "{entry}: the routed gate and up read the rows weighed by their route ({reads:?})"
    );
}
