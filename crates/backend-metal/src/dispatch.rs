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

use crate::device::{Handles, handles::NIL};
use crate::error::{Fault, Result};
use crate::kernels_metal::Tensor;
use crate::run::{FireBindings, Readers, Run, SlotTable};
use crate::scratch::Scratch;
use crate::window::Windows;

/// Refuses `trace` where no load of it could serve every request, before a
/// weight is read and with no device: a feature no backend staging here has,
/// a weight stored in a form no kernel reads, or an op a request can reach
/// that no kernel runs, by the readings that do and what each lacks.
pub(crate) fn admit(trace: &Trace) -> Result<()> {
    let stored = poem_exec::Stored {
        at: &|_| None,
        imports_at: &|_| true,
    };
    poem_exec::admit_on(poem_ir::Platform::Metal, trace.clone(), &stored)
        .map_err(Fault::Unserved)?;
    let lacking = without_a_kernel(trace)?;
    poem_exec::unserved(trace, &lacking).map_or(Ok(()), |why| Err(Fault::Unserved(why)))
}

/// The nodes of `trace` whose own dispatch says no kernel here runs them, or
/// none at their element. Each is dispatched over a fire that stages nothing
/// and an encode that launches nothing, its operands at their declared widths
/// and elements and the rows of one token, lane and clip; a `Backend`
/// refusal is of what this fire leaves out (a cache's pool, a segment list),
/// and says nothing of the kernels.
fn without_a_kernel(trace: &Trace) -> Result<Vec<(usize, KernelError)>> {
    let width = |dims: &[u64]| u32::try_from(dims.iter().product::<u64>()).unwrap_or(u32::MAX);
    let arena = SlotTable(
        (trace.values.iter())
            .map(|decl| match (&decl.def, &decl.ty) {
                (Def::Op(_) | Def::Merge(_), Ty::Tensor { shape, dtype }) => {
                    let sizes: Vec<u64> = (shape.iter())
                        .map(|dim| match *dim {
                            Dim::Const(n) => n,
                            Dim::TokensTimes(n) => u64::from(n),
                            Dim::LanesPlus(n) | Dim::ImagesPlus(n) | Dim::ClipsPlus(n) => {
                                1 + u64::from(n)
                            }
                            Dim::VoxelsScaled(num, den) | Dim::Ragged { num, den, .. } => {
                                u64::from(num.div_ceil(den))
                            }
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
    let weights = crate::weights::unbound(trace)?;
    let (caches, place) = Default::default();
    let windows = Windows::one_row(1 << 20);
    let (handles, scratch) = (Handles::new(), Scratch::none());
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
            Err(KernelError::Unstamped { detail, .. }) => {
                let op = node.op.name();
                Some((at, KernelError::Unstamped { op, detail }))
            }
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

    /// A model stored in a format is asked for at that format: with no device,
    /// the kernels that read its planes are there or the load refuses it.
    #[test]
    fn a_quantized_weight_is_asked_for_in_its_own_format() {
        for (name, lacks) in [
            ("qwen3(size=0p6b)-u4g64-kv-bf16", None),
            ("flux(size=dev)-u4g64-kv-bf16", None),
            ("gemma4(size=e4b)-vision-u4g64-kv-bf16", None),
            ("deepseek3-u4g64-kv-bf16", None),
            ("deepseek3-u4g32-kv-bf16", None),
            ("deepseek3-ptq1_0-kv-bf16", Some("`linear.indexed_matmul`")),
            ("qwen3(size=0p6b)-nvfp4-kv-bf16", None),
            ("qwen3(size=0p6b)-i4g32-kv-bf16", Some("i4g32")),
        ] {
            let model = poem_compiler::catalog::parse(name).expect("the catalog holds it");
            let said = crate::admit(model.trace(poem_ir::Platform::Metal)).err();
            let said = said.map(|why| why.to_string());
            match lacks {
                None => assert_eq!(said, None, "{name}"),
                Some(lacks) => assert!(
                    said.as_ref().is_some_and(|w| w.contains(lacks)),
                    "{name}: {said:?}"
                ),
            }
        }
    }

    /// Every program the repository ships asks what this engine has: a load is
    /// not the first to say that an op has no kernel here.
    #[test]
    fn every_program_is_served() {
        served(false);
    }

    /// [`every_program_is_served`] at each size a program has, before a
    /// release: `cargo test --release -p backend-metal --lib -- --ignored
    /// every_size_is_served`.
    #[test]
    #[ignore = "it traces every size of every program: before a release"]
    fn every_size_is_served() {
        served(true);
    }

    fn served(every_size: bool) {
        let refused = poem_compiler::testing::refused(poem_ir::Platform::Metal, every_size, |t| {
            crate::admit(t.clone()).err().map(|why| why.to_string())
        });
        assert!(refused.is_empty(), "{}", refused.join("\n"));
    }

    /// What a host with no Metal engine is told each op lacks
    /// (`poem_exec::metal`) is what this dispatch says it does.
    #[test]
    fn each_op_lacks_what_a_host_without_this_engine_is_told() {
        for name in [
            "deepseek4(size=v4_flash)-f16-kv-bf16",
            "deepseek3-nvfp4-kv-bf16",
            "deepseek3-ptq1_0-kv-bf16",
            "gemma3(size=4b)-f16-kv-bf16",
            "qwen3(size=0p6b)-e4m3g128-kv-bf16",
            "qwen35(size=d0p8b)-mxfp4-kv-bf16",
            "qwen4(size=35b_a3b)-mxfp4-kv-bf16",
            "deepseek3(dtype=f32)-bf16-kv-bf16",
            "nemotron_h(dtype=f32,size=nano_4b)-bf16-kv-bf16",
            "qwen35(dtype=f32,size=d0p8b)-bf16-kv-bf16",
        ] {
            assert_eq!(unlike(name), Vec::<String>::new(), "{name}");
        }
    }

    /// A routed product a release computes over quantized activations is
    /// served over its bf16 ones: NVFP4's, whose static input scales go
    /// unread, as an MXFP4 release's.
    #[test]
    fn a_routed_product_over_quantized_activations_has_a_kernel() {
        for name in [
            "qwen3_moe(size=30b_a3b)-nvfp4-kv-bf16",
            "deepseek4(size=v4_flash)-mxfp4-kv-bf16",
        ] {
            let model = poem_compiler::catalog::parse(name).expect("the catalog holds it");
            let trace = poem_exec::a16(model.trace(poem_ir::Platform::Metal));
            let routed = trace.nodes.iter().filter(|node| {
                let op = &node.op;
                matches!(op, poem_ir::Operation::Linear(op) if op.name() == "linear.indexed_matmul")
            });
            let lacks: Vec<_> = routed
                .filter_map(|node| poem_exec::metal::lacks(&trace, node))
                .collect();
            assert!(lacks.is_empty(), "{name}: {lacks:?}");
        }
    }

    /// The ops of `name` that one of the two says lack a kernel, but for the
    /// kv append: this dispatch reads its pool first, which no fire here has.
    fn unlike(name: &str) -> Vec<String> {
        let model = poem_compiler::catalog::parse(name).expect("the catalog holds it");
        let trace = poem_exec::a16(model.trace(poem_ir::Platform::Metal));
        let lacking = super::without_a_kernel(&trace).expect("its weights are read");
        (trace.nodes.iter().enumerate())
            .filter(|(at, node)| {
                let dispatch = lacking.iter().any(|(lacks, _)| lacks == at);
                node.op.name() != "attn.kv_append"
                    && poem_exec::metal::lacks(&trace, node).is_some() != dispatch
            })
            .map(|(at, node)| format!("{at}: {}", node.op.name()))
            .collect()
    }

    /// A model one of whose readings needs an op no kernel here runs is
    /// refused by that reading's name and the op's; one with no such op is
    /// not.
    #[test]
    fn a_load_names_the_op_it_cannot_run() {
        let refused = |trace: &poem_ir::Trace| super::admit(trace).err();
        for name in ["deepseek3-bf16-kv-bf16", "wan2-bf16-kv-bf16"] {
            let model = poem_compiler::catalog::parse(name).expect("the catalog holds it");
            let refused = refused(&model.trace(poem_ir::Platform::Metal));
            assert!(refused.is_none(), "{name}: {refused:?}");
        }

        let mut trace = poem::pattern::template(|p| {
            let x = p.rows("x", 8);
            poem::ops::elemwise::silu(&x);
            poem::ops::elemwise::silu(&x);
        })
        .trace;
        (trace.facts.declare("reading", &["product", "plain"])).expect("a switch");
        for (at, value) in ["product", "plain"].into_iter().enumerate() {
            trace.nodes[at].guard = trace.facts.switch("reading", value);
        }
        let mut read = Vec::new();
        trace.nodes[0].op.inputs(&mut read);
        let mut landed = Vec::new();
        trace.nodes[0].op.outputs(&mut landed);
        trace.nodes[0].op = poem_ir::Collective::Combine {
            y: read[0],
            origin: read[0],
            local: read[0],
            ep: 2,
            top_k: 1,
            comm: Default::default(),
            routed: landed[0],
        }
        .into();
        let why = refused(&trace).expect("a reading needs the product");
        let named = "reading `product`: this backend has no `collective.combine`";
        assert!(why.to_string().contains(named), "{why}");
        assert!(!why.to_string().contains("plain"), "{why}");
    }
}
