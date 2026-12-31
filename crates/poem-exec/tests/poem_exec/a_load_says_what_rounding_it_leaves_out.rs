//! A backend that runs a release's products on bf16 activations, where the
//! release rounds them, says so: a line a form of weight, counting the
//! products, and nothing of a trace that states no rounding.

use poem_ir::{Linear, Operation, Platform, Trace};

/// `name`'s trace as [`poem_exec::a16`] leaves it, and what is said of it.
fn told(trace: Trace) -> (Trace, Vec<String>) {
    let mut said = Vec::new();
    let trace = poem_exec::leaving_out(trace, |line| said.push(line.to_string()));
    (trace, said)
}

fn traced(name: &str) -> Trace {
    let deployment = poem_compiler::catalog::deployment(name).expect("the catalog holds it");
    deployment.trace(Platform::Vulkan)
}

#[test]
fn a_load_says_what_rounding_it_leaves_out() {
    let trace = traced("deepseek4(size=v4_flash,layers=2,experts_dtype=mxfp4a8)-mxfp4-kv-bf16");
    let rounding = |trace: &Trace| {
        let rounds = |op: &Operation| {
            matches!(
                op,
                Operation::Linear(Linear::IndexedMatmul { quant: Some(_), .. })
            )
        };
        trace.nodes.iter().filter(|node| rounds(&node.op)).count()
    };
    let products = rounding(&trace);
    assert!(products > 1, "{products} routed products round");
    let (runs, said) = told(trace);
    assert_eq!(rounding(&runs), 0);
    assert_eq!(
        said,
        [format!(
            "{products} products over mxfp4 weights state a rounding of their activations, left \
             out here: they read bf16 activations, and the answers differ from the release's"
        )]
    );
    // Said once: nothing is left to leave out.
    assert_eq!(told(runs).1, Vec::<String>::new());
    let plain = traced("deepseek4(size=v4_flash,layers=2)-mxfp4-kv-bf16");
    assert_eq!(told(plain).1, Vec::<String>::new());
}

/// The ops of `trace` in order, its values numbered as they are met.
fn ops(trace: &Trace) -> Vec<String> {
    let met = std::cell::RefCell::new(std::collections::BTreeMap::new());
    let number = |v: poem_ir::ValueId| {
        let mut met = met.borrow_mut();
        let next = u32::try_from(met.len()).expect("a value's id");
        poem_ir::ValueId(*met.entry(v).or_insert(next))
    };
    let op = |node: &poem_ir::Node| format!("{:?}", poem_ir::tree::remap(&node.op, &number));
    trace.nodes.iter().map(op).collect()
}

/// DeepSeek's experts weigh their routes before the product that rounds them:
/// with nothing rounded, they run the ops of the program told to round none.
#[test]
fn a_release_whose_rounding_is_left_out_runs_the_plain_program() {
    let (runs, _) = told(traced(
        "deepseek4(size=v4_flash,layers=4,experts_dtype=mxfp4a8)-mxfp4-kv-bf16",
    ));
    let plain = traced("deepseek4(size=v4_flash,layers=4)-mxfp4-kv-bf16");
    assert_eq!(ops(&runs), ops(&plain));
}
