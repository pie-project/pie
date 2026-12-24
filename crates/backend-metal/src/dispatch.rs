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

use poem_exec::{Dispatch as _, KernelError};
use poem_ir::{Def, Dim, Operands as _, Trace, Ty};

use crate::device::{Context, Handles, handles::NIL};
use crate::error::Result;
use crate::kernels_metal::Tensor;
use crate::run::{FireBindings, Readers, Run, SlotTable, WeightRow, WeightTable};
use crate::scratch::Scratch;
use crate::window::Windows;

/// An op of a trace no kernel here runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Unserved {
    /// The first of them, as its dispatch refuses it.
    pub why: KernelError,
    /// Whether some request reaches an output past none of them: the load
    /// serves those, and a request that reaches one fails by its name.
    pub some_served: bool,
}

/// What of `trace` no kernel here runs: known at load, before a weight is
/// read.
pub(crate) fn unserved(device: &Context, trace: &Trace) -> Result<Option<Unserved>> {
    let past = without_a_kernel(device, trace)?;
    let Some((_, why)) = past.first() else {
        return Ok(None);
    };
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
            && !past
                .iter()
                .any(|(at, _)| trace.nodes[*at].guard.holds(word))
    });
    Ok(Some(Unserved {
        why: why.clone(),
        some_served,
    }))
}

/// The nodes of `trace` whose own dispatch says no kernel here runs them, or
/// none at their element. Each is dispatched over a fire that stages nothing
/// and an encode that launches nothing, its operands at their declared widths
/// and elements; any other refusal is of what this fire leaves out (a cache's
/// pool, a quantized bank), and says nothing of the kernels.
fn without_a_kernel(device: &Context, trace: &Trace) -> Result<Vec<(usize, KernelError)>> {
    let width = |dims: &[u64]| u32::try_from(dims.iter().product::<u64>()).unwrap_or(u32::MAX);
    let arena = SlotTable(
        (trace.values.iter())
            .map(|decl| match (&decl.def, &decl.ty) {
                (Def::Op(_) | Def::Merge(_), Ty::Tensor { shape, dtype }) => {
                    let sizes: Vec<u64> = (shape.iter())
                        .map(|dim| match dim {
                            Dim::Const(n) => *n,
                            _ => 1,
                        })
                        .collect();
                    let rows = sizes.first().map_or(1, |&n| width(&[n]));
                    let wide = width(sizes.get(1..).unwrap_or_default());
                    Some(Tensor::new(NIL, rows, wide, *dtype))
                }
                _ => None,
            })
            .collect(),
    );
    let dense = (trace.params.iter())
        .map(|param| {
            poem_compiler::arena::elem_bytes(param.dtype)?;
            let (rows, rest) = param.shape.split_first()?;
            let plane = Tensor::new(NIL, width(&[*rows]), width(rest), param.dtype);
            Some(WeightRow::Dense(plane))
        })
        .collect();
    let weights = WeightTable(dense, Vec::new(), Vec::new());
    let (caches, place) = Default::default();
    let windows = Windows::one_row(1 << 20);
    let (handles, scratch) = (Handles::new(), Scratch::none(device)?);
    let (readers, tuning) = (Readers::new(trace), crate::chip::tuning("", false));
    let mut run = Run::new(
        &Unfired,
        &handles,
        &trace.values,
        &trace.nodes,
        &readers,
        &weights,
        &arena,
        &caches,
        FireBindings::unstaged(trace),
        &windows,
        &place,
        &scratch,
        &tuning,
    )
    .with_ane(None, true);
    Ok((trace.nodes.iter().enumerate())
        .filter_map(|(at, node)| match run.exec(node) {
            Ok(()) | Err(KernelError::Backend { .. }) => None,
            Err(why) => Some((at, why)),
        })
        .collect())
}

/// An encode that launches nothing.
struct Unfired;

impl crate::kernels_metal::Encode for Unfired {
    fn fire(
        &self,
        _: crate::kernels_metal::Fire,
        _: &[crate::kernels_metal::ArgValue],
    ) -> std::result::Result<(), crate::kernels_metal::Error> {
        Ok(())
    }

    fn absent(
        &self,
    ) -> std::result::Result<crate::kernels_metal::ArgValue, crate::kernels_metal::Error> {
        Ok(crate::kernels_metal::ArgValue::Buffer(u32::MAX))
    }
}

#[cfg(test)]
mod tests {
    use poem_ir::Operands as _;

    /// A model that answers nothing without an op no kernel here runs is
    /// told from one some of whose readings need none, and from one with no
    /// such op.
    #[test]
    fn a_load_names_the_op_it_cannot_run() {
        let Ok(device) = crate::device::Context::bind() else {
            eprintln!("not asked: no Metal device");
            return;
        };
        let unserved = |name: &str| {
            let model = poem_compiler::catalog::parse(name).expect("the catalog holds it");
            super::unserved(&device, &model.trace(poem_ir::Platform::Metal))
                .expect("the arms answer")
                .map(|found| (found.why, found.some_served))
        };
        assert_eq!(unserved("deepseek3-bf16-kv-bf16"), None);
        assert_eq!(unserved("wan2-bf16-kv-bf16"), None);

        let mut trace = poem::pattern::template(|p| {
            let x = p.rows("x", 8);
            poem::ops::elemwise::silu(&x);
            poem::ops::elemwise::silu(&x);
        })
        .trace;
        (trace.facts.declare("reading", &["product", "plain"])).expect("a switch");
        for (at, value) in ["product", "plain"].into_iter().enumerate() {
            let mut landed = Vec::new();
            trace.nodes[at].op.outputs(&mut landed);
            trace.nodes[at].guard = trace.facts.switch("reading", value);
            trace.outputs.push(poem_ir::Output {
                name: value.into(),
                value: landed[0],
                grid: None,
                planes: vec![],
            });
        }
        let mut read = Vec::new();
        trace.nodes[0].op.inputs(&mut read);
        for (at, some_served) in [(0, true), (1, false)] {
            trace.nodes[at].op = poem_ir::Linear::BatchedMatmul {
                act: read[0],
                w: read[0],
                heads: 1,
                k: 8,
                n: 8,
                w_transposed: false,
                y: trace.outputs[at].value,
            }
            .into();
            let found = super::unserved(&device, &trace)
                .expect("the arms answer")
                .map(|found| (found.why, found.some_served));
            let why = poem_exec::KernelError::Unsupported {
                op: "linear.batched_matmul",
            };
            assert_eq!(found, Some((why, some_served)));
        }
    }
}
