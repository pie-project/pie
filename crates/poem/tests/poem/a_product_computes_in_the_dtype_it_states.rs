//! `dtype` is the precision a product computes in; what its weight is stored
//! at is the deployment's to say. Over the codes it multiplies, a product
//! quantizing its activations reads them so; over a weight stored plain it
//! computes plain, and over other codes it is refused, naming the weight.

use std::collections::BTreeMap;

use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Platform, Precision};
use poem_ir::{ActQuant, Def, Linear, Operation};

const ENTRY: &str = r#"
def forward(s, inputs):
    output("logits", s.b(s.a(s.embed(inputs.tokens()))))

def model():
    return program(
        struct(
            embed = embed(128, 128),
            a = linear(128, 128, dtype = dtype.e4m3tile128a8),
            b = linear(128, 128),
        ),
        forward,
    )
"#;

fn program(entry: &str) -> anyhow::Result<Program> {
    Program::open(&Source::files([("m.poem", entry)])?, "m.poem")
}

/// Each product's activations' quantization, both weights stored at `at`.
fn quantized(at: Dtype) -> anyhow::Result<BTreeMap<String, Option<ActQuant>>> {
    let knobs = Knobs {
        precisions: ["a", "b"]
            .map(|w| (w.to_string(), Precision::of(at)))
            .into(),
        ..Knobs::default()
    };
    let trace = program(ENTRY)?.trace("m", Platform::Cuda, &knobs)?;
    let quant = |op: &Operation| match op {
        Operation::Linear(Linear::Matmul { w, quant, .. }) => {
            match trace.values[w.0 as usize].def {
                Def::Weight(at) => Some((trace.params[at as usize].name.clone(), *quant)),
                _ => None,
            }
        }
        _ => None,
    };
    Ok(trace.nodes.iter().filter_map(|n| quant(&n.op)).collect())
}

#[test]
fn a_product_computes_in_the_dtype_it_states() {
    let each = |a| [("a".to_string(), a), ("b".to_string(), None)].into();
    let act = ActQuant::E4m3 { gran: 128 };
    assert_eq!(quantized(Dtype::E4m3tile128).unwrap(), each(Some(act)));
    assert_eq!(quantized(Dtype::Bf16).unwrap(), each(None));
    let why = format!("{:#}", quantized(Dtype::Nvfp4).unwrap_err());
    assert!(why.contains("`a` is stored nvfp4"), "{why}");
}

#[test]
fn a_dtype_a_weight_is_stored_at_is_no_precision_a_product_computes_in() {
    let entry = ENTRY.replace("e4m3tile128a8", "u4g64");
    let why = format!("{:#}", program(&entry).unwrap_err());
    assert!(
        why.contains("`dtype.u4g64` is one a weight is stored at"),
        "{why}"
    );
}
