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

use std::collections::BTreeSet;

use poem_exec::{Dispatch as _, KernelError};
use poem_ir::{Def, Dim, Guard, Operands as _, Request, Trace, Ty};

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
    if let Err(engine::Error::Load(why)) =
        engine::load::refuse_unserved_products("metal", trace, engine::load::f16_reads_f16)
    {
        return Err(Fault::Unserved(why));
    }
    poem_exec::admit(trace, SERVES)?;
    let mut lacks: Vec<(&Guard, String)> = Vec::new();
    for (at, why) in without_a_kernel(trace)? {
        let lack = (&trace.nodes[at].guard, why.to_string());
        if !lacks.contains(&lack) {
            lacks.push(lack);
        }
    }
    if lacks.is_empty() {
        return Ok(());
    }
    let requests = trace.facts.requests();
    let of = |requests: &mut dyn Iterator<Item = Request>| -> BTreeSet<&str> {
        let words: BTreeSet<u64> = requests.map(|r| trace.facts.word(&r)).collect();
        (lacks.iter())
            .filter(|(guard, _)| words.iter().any(|&word| guard.holds(word)))
            .map(|(_, why)| why.as_str())
            .collect()
    };
    let list = |lacks: BTreeSet<&str>| lacks.into_iter().collect::<Vec<_>>().join(", ");
    let all = of(&mut requests.iter().cloned());
    if all.is_empty() {
        return Ok(());
    }
    // A switch some of whose values reach none of them tells the readings
    // apart; one all of whose values do says nothing.
    let mut named = Vec::new();
    for switch in &trace.facts.switches {
        let lacking: Vec<(&String, BTreeSet<&str>)> = (switch.values.iter())
            .map(|value| {
                let mut chosen = (requests.iter()).map(|r| r.clone().switched(&switch.name, value));
                (value, of(&mut chosen))
            })
            .filter(|(_, lacks)| !lacks.is_empty())
            .collect();
        if lacking.len() < switch.values.len() {
            named.extend(
                (lacking.into_iter())
                    .map(|(value, lacks)| format!("{} `{value}`: {}", switch.name, list(lacks))),
            );
        }
    }
    Err(Fault::Unserved(if named.is_empty() {
        list(all)
    } else {
        named.join("; ")
    }))
}

/// The nodes of `trace` whose own dispatch says no kernel here runs them, or
/// none at their element. Each is dispatched over a fire that stages nothing
/// and an encode that launches nothing, its operands at their declared widths
/// and elements; a `Backend` refusal is of what this fire leaves out (a
/// cache's pool, a segment list), and says nothing of the kernels.
fn without_a_kernel(trace: &Trace) -> Result<Vec<(usize, KernelError)>> {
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

/// What a trace may ask of this backend beyond the ops every backend runs.
const SERVES: &[poem_exec::Feature] = &[
    poem_exec::Feature::RelPosAttn,
    poem_exec::Feature::ChannelAttn,
    poem_exec::Feature::SegmentPool,
    poem_exec::Feature::ImageMarks,
    poem_exec::Feature::PatchPlaces,
];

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
            ("deepseek3-u4g64-kv-bf16", None),
            ("deepseek3-u4g32-kv-bf16", None),
            ("deepseek3-ptq1_0-kv-bf16", Some("`linear.indexed_matmul`")),
            ("qwen3(size=0p6b)-nvfp4-kv-bf16", Some("`linear.matmul`")),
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
        trace.nodes[0].op = poem_ir::Linear::BatchedMatmul {
            act: read[0],
            w: read[0],
            heads: 1,
            k: 8,
            n: 8,
            w_transposed: false,
            y: landed[0],
        }
        .into();
        let why = refused(&trace).expect("a reading needs the product");
        let named = "reading `product`: this backend has no `linear.batched_matmul`";
        assert!(why.to_string().contains(named), "{why}");
        assert!(!why.to_string().contains("plain"), "{why}");
    }
}
