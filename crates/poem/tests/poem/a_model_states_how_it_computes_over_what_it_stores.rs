//! A model states how it computes over the dtypes it stores
//! (`program(..., acts = [...])`, each an acted precision): a group of
//! weights held as stored at one such dtype quantizes its products'
//! activations so, where no `act` knob is given. A product reading its
//! activations at their own dtype (a head) reads them so still.

use std::collections::BTreeMap;

use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Platform, Precision};
use poem_ir::{ActQuant, Def, Linear, Operation, Trace};

const ENTRY: &str = r#"
def forward(s, inputs):
    x = s.b(s.a(s.embed(inputs.tokens())))
    output("logits", ops.linear.lm_head(x, s.head))

def model():
    return program(
    struct(
        embed = embed(64, 64),
        a = linear(64, 64, group = "proj"),
        b = linear(64, 64, group = "mid"),
        head = linear(64, 64, group = "head"),
    ),
    forward,
    acts = [dtype.nvfp4a4],
)
"#;

fn program(entry: &str) -> anyhow::Result<Program> {
    Program::open(&Source::files([("m.poem", entry)])?, "m.poem")
}

/// Every weight but the table held as stored at NVFP4.
fn stored() -> BTreeMap<String, Precision> {
    ["a", "b", "head"]
        .into_iter()
        .map(|w| (w.to_string(), Precision::of(Dtype::Nvfp4)))
        .collect()
}

/// Each product's activations' quantization, by its weight.
fn quantized(trace: &Trace) -> BTreeMap<String, Option<ActQuant>> {
    trace
        .nodes
        .iter()
        .filter_map(|node| match &node.op {
            Operation::Linear(Linear::Matmul {
                w,
                quant,
                logits: false,
                ..
            }) => match trace.values[w.0 as usize].def {
                Def::Weight(at) => Some((trace.params[at as usize].name.clone(), *quant)),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[test]
fn a_group_held_at_a_dtype_its_model_computes_over_quantizes_so() {
    let p = program(ENTRY).unwrap_or_else(|e| panic!("{e:#}"));
    let acts = p.stored_acts(&stored()).unwrap();
    assert_eq!(
        acts,
        [
            ("head".to_string(), ActQuant::Nvfp4),
            ("mid".to_string(), ActQuant::Nvfp4),
            ("proj".to_string(), ActQuant::Nvfp4),
        ]
        .into()
    );
    let knobs = Knobs {
        precisions: stored(),
        ..Knobs::default()
    };
    // The head, which reads its activations as they are, traces.
    let trace = p
        .trace("m", Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        quantized(&trace),
        [
            ("a".to_string(), Some(ActQuant::Nvfp4)),
            ("b".to_string(), Some(ActQuant::Nvfp4)),
        ]
        .into()
    );
}

/// [`ENTRY`] with `a` and `b` one group, stating `acts`.
fn one_group(acts: &str) -> Program {
    let entry = ENTRY
        .replace(
            "b = linear(64, 64, group = \"mid\")",
            "b = linear(64, 64, group = \"proj\")",
        )
        .replace("[dtype.nvfp4a4]", acts);
    program(&entry).unwrap_or_else(|e| panic!("{e:#}"))
}

/// `a` held at one dtype and `b` at another.
fn held(a: Dtype, b: Dtype) -> BTreeMap<String, Precision> {
    [("a", a), ("b", b)]
        .map(|(w, dtype)| (w.to_string(), Precision::of(dtype)))
        .into()
}

#[test]
fn a_bf16_member_reads_as_it_is_beside_ones_its_group_quantizes() {
    let p = one_group("[dtype.e4m3tile128a8]");
    let precisions = held(Dtype::E4m3tile128, Dtype::Bf16);
    let act = ActQuant::E4m3 { gran: 128 };
    assert_eq!(
        p.stored_acts(&precisions).unwrap(),
        [("proj".to_string(), act)].into()
    );
    let knobs = Knobs {
        precisions,
        ..Knobs::default()
    };
    let trace = p
        .trace("m", Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        quantized(&trace),
        [("a".to_string(), Some(act)), ("b".to_string(), None)].into()
    );
}

#[test]
fn a_group_whose_weights_tell_no_one_quantization_is_refused() {
    for (acts, a, b) in [
        // Two dtypes, each stated over its own.
        (
            "[dtype.e4m3tile128a8, dtype.nvfp4a4]",
            Dtype::E4m3tile128,
            Dtype::Nvfp4,
        ),
        // One stated, and one that would take its quantization unstated.
        ("[dtype.e4m3tile128a8]", Dtype::E4m3tile128, Dtype::E4m3g128),
    ] {
        let why = format!(
            "{:#}",
            one_group(acts).stored_acts(&held(a, b)).unwrap_err()
        );
        for says in [
            "the group `proj`".to_string(),
            format!("`a` {a:?}"),
            format!("`b` {b:?}"),
        ] {
            assert!(why.contains(&says), "{acts}: no {says} in {why}");
        }
    }
    // Two dtypes stated over one quantization tell it.
    assert_eq!(
        one_group("[dtype.e4m3tile128a8, dtype.e4m3g128a8]")
            .stored_acts(&held(Dtype::E4m3tile128, Dtype::E4m3g128))
            .unwrap(),
        [("proj".to_string(), ActQuant::E4m3 { gran: 128 })].into()
    );
}
