use poem::{
    Dtype, ForwardHybrid, Input, Platform, Predicate, StateRows, Value, ops, trace_hybrid,
};
use poem_ir::{Elemwise, Operands, Operation, RopeForm, Trace, ValueId};

const WIDTH: u32 = 64;
const BLOCKS: usize = 3;
fn text() -> Predicate {
    poem::fact::switch_is("stream", "text")
}

struct Stack {
    copy: bool,
}

impl ForwardHybrid for Stack {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["text", "image", "video", "audio"]);
        let x = inputs.input("latents", Dtype::Bf16, poem_ir::InputAxis::Row, WIDTH, None);
        let lanes = inputs.request_of_token();
        let t = inputs.input("lane", Dtype::F32, poem_ir::InputAxis::Lane, 1, None);
        let proj = ops::elemwise::sinusoid(&t, WIDTH, 10_000.0, true, 1.0);

        let mut x = x;
        for _ in 0..BLOCKS {
            let vector = if self.copy {
                ops::elemwise::copy(&proj)
            } else {
                proj.clone()
            };
            let m = ops::elemwise::rope_axes(
                &vector,
                &t,
                [WIDTH, 0, 0, 0],
                [10_000.0, 0.0, 0.0, 0.0],
                RopeForm::Interleaved,
                WIDTH,
                WIDTH,
            );
            x = ops::elemwise::gated_residual_add(&x, &m, &x, Some(&lanes));
        }
        poem::output("velocity", &x, None);
    }
}

struct TwoArms;

impl ForwardHybrid for TwoArms {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["text", "image", "video", "audio"]);
        let x = inputs.input("latents", Dtype::Bf16, poem_ir::InputAxis::Row, WIDTH, None);
        let pos = inputs.input("pos", Dtype::F32, poem_ir::InputAxis::Row, 1, None);
        let (txt, img) = (x.on(text()), x.on(!text()));
        let (ptxt, pimg) = (pos.on(text()), pos.on(!text()));
        let txt = ops::elemwise::rope_axes(
            &txt,
            &ptxt,
            [WIDTH, 0, 0, 0],
            [10_000.0, 0.0, 0.0, 0.0],
            RopeForm::Interleaved,
            WIDTH,
            WIDTH,
        );
        let img = ops::elemwise::rope_axes(
            &img,
            &pimg,
            [WIDTH, 0, 0, 0],
            [10_000.0, 0.0, 0.0, 0.0],
            RopeForm::Interleaved,
            WIDTH,
            WIDTH,
        );
        let x = Value::merge(vec![txt, img]);
        poem::output("velocity", &x, None);
    }
}

fn refusal(m: &(impl ForwardHybrid + std::panic::RefUnwindSafe)) -> String {
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let refused = std::panic::catch_unwind(|| trace_hybrid("stack", m, Platform::Cuda));
    std::panic::set_hook(quiet);
    match refused {
        Ok(_) => String::new(),
        Err(payload) => payload
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default(),
    }
}

#[test]
fn an_in_place_fold_is_the_last_read_of_its_operand_every_case() {
    a_table_folded_onto_the_vector_the_stack_shares_is_refused();
    the_same_stack_folding_onto_a_copy_traces();
    two_arms_of_one_split_fold_one_rectangle_on_disjoint_rows();
}

fn a_table_folded_onto_the_vector_the_stack_shares_is_refused() {
    let message = refusal(&Stack { copy: false });
    assert!(
        message.contains("elemwise.rope_axes"),
        "a stack that folded three rotations into one shared vector traced: {message:?}"
    );
    assert!(
        message.contains("overwrites") && message.contains("reads it afterwards"),
        "{message}"
    );
    let named = message.matches("elemwise.rope_axes").count();
    assert!(named >= 2, "{named} folds named in:\n{message}");
}

fn the_same_stack_folding_onto_a_copy_traces() {
    let plan: Trace = trace_hybrid("stack", &Stack { copy: true }, Platform::Cuda);
    let folds = plan
        .nodes
        .iter()
        .filter(|n| matches!(&n.op, Operation::Elemwise(Elemwise::RopeAxes { .. })))
        .count();
    assert_eq!(folds, BLOCKS, "one fold a block");
    let mut pairs = Vec::new();
    let mut ins = Vec::new();
    for (j, node) in plan.nodes.iter().enumerate() {
        pairs.clear();
        node.op.aliases(&mut pairs);
        for &(_, ValueId(input)) in &pairs {
            for later in &plan.nodes[j + 1..] {
                ins.clear();
                later.op.inputs(&mut ins);
                assert!(
                    !ins.contains(&ValueId(input)),
                    "node {j} folds into v{input}, which a later node reads"
                );
            }
        }
    }
    let copies = plan
        .nodes
        .iter()
        .filter(|n| match &n.op {
            Operation::Elemwise(Elemwise::Cast { x, y }) => {
                matches!(
                    (&plan.values[x.0 as usize].ty, &plan.values[y.0 as usize].ty),
                    (
                        poem_ir::Ty::Tensor { shape: sx, dtype: dx },
                        poem_ir::Ty::Tensor { shape: sy, dtype: dy },
                    ) if sx == sy && dx == dy && sx.first() == Some(&poem_ir::Dim::Lanes)
                )
            }
            _ => false,
        })
        .count();
    assert_eq!(copies, BLOCKS, "one copy a block");
}

fn two_arms_of_one_split_fold_one_rectangle_on_disjoint_rows() {
    let message = refusal(&TwoArms);
    assert!(
        message.is_empty(),
        "a guarded fold was read as a clobber: {message}"
    );
    let plan = trace_hybrid("arms", &TwoArms, Platform::Cuda);
    let operands: Vec<ValueId> = plan
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            Operation::Elemwise(Elemwise::RopeAxes { x, .. }) => Some(*x),
            _ => None,
        })
        .collect();
    assert_eq!(operands.len(), 2, "two folds");
    assert_eq!(
        operands[0], operands[1],
        "the two arms fold different values, so the claim proves nothing"
    );
}
