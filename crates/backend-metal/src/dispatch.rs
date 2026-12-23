pub(crate) mod copy;

mod attn;
mod collective;
mod custom;
#[cfg(test)]
pub(crate) use custom::refuses_symbol;
mod elemwise;
mod gather;
mod linear;
mod rs;
mod sampling;
mod ssm;

/// An op of a trace no kernel here runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Unserved {
    /// The first of them, by its name.
    pub op: &'static str,
    /// Whether some request reaches an output past none of them: the load
    /// serves those, and a request that reaches one fails by its name.
    pub some_served: bool,
}

/// What of `trace` no kernel here runs: known at load, before a weight is
/// read. The walks' own arms for these say so: "No kernel here: named at
/// load too (`dispatch::unserved`)".
pub(crate) fn unserved(trace: &poem_ir::Trace) -> Option<Unserved> {
    use poem_ir::{Attn, Conv, Linear, Operands as _, Operation};
    let refused = |op: &Operation| {
        matches!(
            op,
            Operation::Attn(
                Attn::Channel { .. }
                    | Attn::MlaPaged {
                        window: Some(_),
                        ..
                    }
                    | Attn::MlaPaged {
                        selection: None,
                        lse: Some(_),
                        ..
                    }
            ) | Operation::Linear(
                Linear::BatchedMatmul { .. }
                    | Linear::MixHeads { .. }
                    | Linear::MoeRoute {
                        groups: Some(_),
                        ..
                    }
                    | Linear::Matmul {
                        quant: Some(_),
                        logits: false,
                        ..
                    }
                    | Linear::IndexedMatmul {
                        bias: None,
                        quantized: true,
                        quant: Some(_),
                        ..
                    }
                    | Linear::WeightedSum {
                        weights: None,
                        shared: Some(_),
                        ..
                    }
            ) | Operation::Conv(
                Conv::ResizeBilinear { .. }
                    | Conv::MaxDown { .. }
                    | Conv::Windows { .. }
                    | Conv::Unwindows { .. }
                    | Conv::Conv3d { cache: Some(_), .. }
            )
        )
    };
    let past: Vec<_> = trace.nodes.iter().filter(|n| refused(&n.op)).collect();
    let op = past.first()?.op.name();
    let mut landed = Vec::new();
    let mut lands_output = |node: &poem_ir::Node| {
        landed.clear();
        node.op.outputs(&mut landed);
        (trace.outputs.iter()).any(|output| landed.contains(&output.value))
    };
    let outputs: Vec<_> = trace.nodes.iter().filter(|n| lands_output(n)).collect();
    // A trace whose readings do not resolve is refused by the compiler.
    let classes = poem_ir::resolve_classes(trace).map_or(Vec::new(), |table| table.classes);
    let some_served = (classes.iter().flat_map(|class| &class.words)).any(|&word| {
        outputs.iter().any(|node| node.guard.holds(word))
            && !past.iter().any(|node| node.guard.holds(word))
    });
    Some(Unserved { op, some_served })
}

#[cfg(test)]
mod tests {
    /// A model that answers nothing without an op no kernel here runs is
    /// told from one some of whose readings need none, and from one with no
    /// such op.
    #[test]
    fn a_load_names_the_op_it_cannot_run() {
        let unserved = |name: &str| {
            let model = poem_compiler::catalog::parse(name).expect("the catalog holds it");
            super::unserved(&model.trace(poem_ir::Platform::Metal))
                .map(|found| (found.op, found.some_served))
        };
        let grouped = Some(("linear.moe_route", false));
        assert_eq!(unserved("deepseek3-bf16-kv-bf16"), grouped);
        assert_eq!(unserved("wan2-bf16-kv-bf16"), Some(("conv.conv3d", true)));
        assert_eq!(unserved("sd15-bf16-kv-bf16"), None);
    }
}
