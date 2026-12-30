//! `dtype` is the precision a product computes in; what its weight is stored
//! at is the deployment's to say. Over the codes it multiplies, a product
//! quantizing its activations reads them so; over a weight stored plain it
//! computes plain. Over other codes it does too where the deployment stores
//! others of its products in the codes it multiplies, as releases mixing two
//! formats by layer do; where none is, it is refused, naming the weight.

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
    stored([("a", at), ("b", at)])
}

fn stored(at: [(&str, Dtype); 2]) -> anyhow::Result<BTreeMap<String, Option<ActQuant>>> {
    let knobs = Knobs {
        precisions: at.map(|(w, at)| (w.to_string(), Precision::of(at))).into(),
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
    let mixed = stored([("a", Dtype::Nvfp4), ("b", Dtype::U4g64)]);
    assert!(
        mixed.is_err(),
        "nothing is stored in the codes it multiplies"
    );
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

/// A plain target is asked of every weight stating no float of its own, the
/// table and a product that stands once among them; a bias stays at what the
/// program computes in, and what computes in f32 reads any float over.
#[test]
fn a_plain_target_is_held_as_it_is_asked() {
    let entry = ENTRY
        .replace(
            "b = linear(128, 128)",
            "b = linear(128, 128, dtype = dtype.f32, bias = dtype.f32)",
        )
        .replace(
            "s.b(s.a(s.embed(inputs.tokens())))",
            "s.b(s.a(s.embed(inputs.tokens())).cast(dtype.f32))",
        );
    let program = program(&entry).unwrap();
    let held = |target| {
        let knobs = Knobs {
            precisions: program.laid(target, &Knobs::default()).unwrap(),
            ..Knobs::default()
        };
        let trace = program.trace("m", Platform::Cuda, &knobs).unwrap();
        ["embed", "a", "b.w"].map(|name| {
            let param = trace.params.iter().find(|p| p.name == name);
            param.unwrap_or_else(|| panic!("no `{name}`")).dtype
        })
    };
    assert_eq!(held(Dtype::F16), [Dtype::F16, Dtype::F16, Dtype::F32]);
    assert_eq!(held(Dtype::Bf16), [Dtype::Bf16, Dtype::Bf16, Dtype::F32]);
}

/// Asked for a float (`-a dtype=f32`), a program computes every row in it
/// that states no other, whatever float its table is stored in, and keeps its
/// kv in f32; one asked for none reads its table as it is stored.
#[test]
fn a_program_asked_for_a_float_computes_in_it() {
    let entry = ENTRY
        .replace(", dtype = dtype.e4m3tile128a8", "")
        .replace("def model():", "def model(dtype = None):");
    let landed = |args: poem::Args| {
        let files = Source::files([("m.poem", entry.as_str())]).unwrap();
        let program = Program::open_with_args(&files, "m.poem", &args).unwrap();
        let knobs = Knobs {
            precisions: [("embed".to_string(), Precision::of(Dtype::Bf16))].into(),
            ..Knobs::default()
        };
        let trace = program.trace("m", Platform::Cuda, &knobs).unwrap();
        let mut landed = std::collections::BTreeSet::new();
        for node in &trace.nodes {
            let mut outs = Vec::new();
            poem_ir::Operands::outputs(&node.op, &mut outs);
            landed.extend(
                outs.iter()
                    .filter_map(|v| match &trace.values[v.0 as usize].ty {
                        poem_ir::Ty::Tensor { dtype, .. } => Some(format!("{dtype:?}")),
                        _ => None,
                    }),
            );
        }
        landed.into_iter().collect::<Vec<_>>()
    };
    let asked = |word: &str| poem::Args::new().with("dtype", poem::Arg::Str(word.into()));
    assert_eq!(landed(poem::Args::new()), ["Bf16"]);
    assert_eq!(landed(asked("f32")), ["F32"]);
    assert_eq!(landed(asked("f16")), ["F16"]);
}

/// A program that computes in one of two floats alone opens over whatever is
/// stored: what its weights hold tells it no precision it doesn't take.
#[test]
fn a_program_of_two_floats_is_told_no_other() {
    let entry = ENTRY
        .replace(", dtype = dtype.e4m3tile128a8", "")
        .replace(
            "def model():",
            "def model(dtype = \"f16\"):\n    if dtype not in [\"f16\", \"bf16\"]:\n        fail(\"f16 or bf16, not {}\".format(dtype))",
        );
    let stored = |at| [("a".to_string(), Precision::of(at))].into();
    let files = Source::files([("m.poem", entry.as_str())]).unwrap();
    let program = Program::open(&files, "m.poem").unwrap();
    for at in [Dtype::F16, Dtype::E4m3tile128] {
        let told = program.computing_over(&stored(at), None);
        assert!(told.is_ok_and(|told| told.is_empty()), "{at:?}");
    }
}

/// A plain float is every model's to compute in, one naming no `dtype` too,
/// whose entry and importer are not told; any other precision is refused
/// there, and passed on where the entry names it.
#[test]
fn a_float_is_the_hosts_to_read_where_an_entry_names_no_dtype() {
    let entry = |model: &str| {
        ENTRY
            .replace(", dtype = dtype.e4m3tile128a8", "")
            .replace("def model():", model)
    };
    let open = |entry: &str, word: &str| {
        let args = poem::Args::new().with("dtype", poem::Arg::Str(word.into()));
        Program::open_with_args(
            &Source::files([("m.poem", entry)]).unwrap(),
            "m.poem",
            &args,
        )
    };
    for bare in [entry("def model():"), entry("def model(**overrides):")] {
        let program = open(&bare, "f32").unwrap();
        assert_eq!(program.compute(), Some(Dtype::F32));
        assert_eq!(program.argument("dtype"), None);
        for word in ["e4m3tile128a8", "f23"] {
            let why = format!("{:#}", open(&bare, word).unwrap_err());
            assert!(why.contains("takes no `dtype`"), "{why}");
        }
    }
    let named = entry("def model(dtype = None):");
    let program = open(&named, "e4m3tile128a8").unwrap();
    assert_eq!(program.compute(), None);
    assert!(program.argument("dtype").is_some());
}
