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

/// The op of `trace` no kernel here runs, by its name: what a load refuses
/// before it reads a weight. The walks' own arms for these say so: "No
/// kernel here: refused at load too (`dispatch::unserved`)".
pub(crate) fn unserved(trace: &poem_ir::Trace) -> Option<&'static str> {
    use poem_ir::{Attn, Conv, Linear, Operands as _, Operation};
    let refused = |op: &Operation| {
        matches!(
            op,
            Operation::Attn(
                Attn::RelPos { .. }
                    | Attn::Channel { .. }
                    | Attn::MlaPaged {
                        selection: None,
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
            ) | Operation::Conv(
                Conv::ResizeBilinear { .. }
                    | Conv::MaxDown { .. }
                    | Conv::Windows { .. }
                    | Conv::Unwindows { .. }
                    | Conv::Conv3d { cache: Some(_), .. }
            )
        )
    };
    (trace.nodes.iter())
        .find(|node| refused(&node.op))
        .map(|node| node.op.name())
}

#[cfg(test)]
mod tests {
    /// A model with an op no kernel here runs is refused by that op's name,
    /// and one with none is not.
    #[test]
    fn a_load_names_the_op_it_cannot_run() {
        let unserved = |name: &str| {
            let model = poem_compiler::catalog::parse(name).expect("the catalog holds it");
            super::unserved(&model.trace(poem_ir::Platform::Metal))
        };
        assert_eq!(unserved("wan2-bf16-kv-bf16"), Some("conv.conv3d"));
        assert_eq!(unserved("sd15-bf16-kv-bf16"), None);
    }
}
