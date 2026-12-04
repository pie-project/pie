//! A buffer a lane may not carry is read only on rows a runtime switch says carry it.

use poem::{
    AdapterWeight, Dtype, ForwardHybrid, Input, Platform, Predicate, StateRows, Value, Weight,
    fact, ops, switch, trace_hybrid,
};

const WIDTH: u64 = 64;

struct Probe {
    rows: fn() -> Predicate,
}

impl ForwardHybrid for Probe {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = inputs.input(
            "latents",
            Dtype::Bf16,
            poem_ir::InputAxis::Row,
            WIDTH as u32,
            None,
        );
        let y = ops::linear::matmul(&x, &Weight::sym("w", [WIDTH, WIDTH], Dtype::Bf16));
        let a = AdapterWeight::sym("w.lora_a", [8, WIDTH], Dtype::Bf16);
        let b = AdapterWeight::sym("w.lora_b", [WIDTH, 8], Dtype::Bf16);
        let logits = switch(&y)
            .case((self.rows)(), |y| {
                let h = ops::linear::adapter_matmul(&x.on((self.rows)()), &a);
                let delta = ops::linear::adapter_matmul(&h, &b);
                ops::elemwise::residual_add(&delta, y)
            })
            .otherwise(Value::clone);
        poem::output("logits", &logits, None);
    }
}

fn traces(rows: fn() -> Predicate) -> Result<(), String> {
    std::panic::catch_unwind(|| {
        trace_hybrid("probe", &Probe { rows }, Platform::Cuda);
    })
    .map_err(|why| {
        why.downcast_ref::<String>()
            .cloned()
            .unwrap_or_else(|| "a panic with no message".to_string())
    })
}

#[test]
fn a_custom_branch_reads_no_buffer_its_builtin_does_not_vouch_for() {
    let why = traces(fact::scores).expect_err("a flag alone does not vouch for adapter routes");
    assert!(why.contains("reads Adapted input"), "{why}");
    assert!(
        why.contains("fact.has(fact.Adapter)"),
        "and names the fact that would: {why}"
    );

    traces(|| fact::scores() & fact::has(fact::Adapter))
        .expect("the flag narrowed to the lanes that carry routes reads them");
    traces(|| fact::has(fact::Adapter)).expect("so does the builtin alone");
}
