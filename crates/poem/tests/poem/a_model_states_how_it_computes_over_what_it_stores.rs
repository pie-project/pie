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

#[test]
fn a_knob_given_states_the_activations_instead() {
    let p = program(ENTRY).unwrap();
    let knobs = Knobs {
        precisions: stored(),
        act: Some([("proj".to_string(), ActQuant::Nvfp4)].into()),
        ..Knobs::default()
    };
    let trace = p
        .trace("m", Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        quantized(&trace),
        [
            ("a".to_string(), Some(ActQuant::Nvfp4)),
            ("b".to_string(), None),
        ]
        .into()
    );
    // One naming no group quantizes none.
    let knobs = Knobs {
        act: Some(BTreeMap::new()),
        ..knobs
    };
    let trace = p
        .trace("m", Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(quantized(&trace).values().all(Option::is_none));
    // A head the knob quantizes is refused, as ever.
    let knobs = Knobs {
        precisions: stored(),
        act: Some([("head".to_string(), ActQuant::Nvfp4)].into()),
        ..Knobs::default()
    };
    let why = format!("{:#}", p.trace("m", Platform::Cuda, &knobs).unwrap_err());
    assert!(
        why.contains("a head reads them at their own dtype"),
        "{why}"
    );
}

#[test]
fn a_group_held_at_other_dtypes_or_none_it_computes_over_reads_as_it_is() {
    let p = program(ENTRY).unwrap();
    // Stored otherwise: no group quantizes.
    let bf16: BTreeMap<String, Precision> = ["a", "b", "head"]
        .into_iter()
        .map(|w| (w.to_string(), Precision::of(Dtype::Bf16)))
        .collect();
    assert!(p.stored_acts(&bf16).unwrap().is_empty());
    // A model stating nothing: none.
    let plain = program(&ENTRY.replace("    acts = [dtype.nvfp4a4],\n", "")).unwrap();
    assert!(plain.stored_acts(&stored()).unwrap().is_empty());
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

#[test]
fn acts_are_acted_precisions() {
    for (stated, says) in [
        ("[dtype.bf16]", "lists acted precisions"),
        ("dtype.nvfp4a4", "lists acted precisions"),
        ("[dtype.nvfp4a4, dtype.nvfp4a4]", "twice"),
    ] {
        let entry = ENTRY.replace("[dtype.nvfp4a4]", stated);
        let why = format!("{:#}", program(&entry).unwrap_err());
        assert!(why.contains(says), "{stated}: {why}");
    }
}

#[test]
fn a_model_states_it_group_by_group() {
    let entry = ENTRY.replace(
        "acts = [dtype.nvfp4a4]",
        "acts = {\"proj\": dtype.nvfp4a4, \"mid\": [dtype.e4m3tile128a8, dtype.nvfp4a4]}",
    );
    let p = program(&entry).unwrap_or_else(|e| panic!("{e:#}"));
    // Each group named as it is stored; the head, named by none, reads as
    // it is.
    assert_eq!(
        p.stored_acts(&stored()).unwrap(),
        [
            ("mid".to_string(), ActQuant::Nvfp4),
            ("proj".to_string(), ActQuant::Nvfp4),
        ]
        .into()
    );
    // A group stored otherwise than it is named at reads as it is.
    let mut fp8 = stored();
    fp8.insert("a".to_string(), Precision::of(Dtype::E4m3tile128));
    fp8.insert("b".to_string(), Precision::of(Dtype::E4m3tile128));
    assert_eq!(
        p.stored_acts(&fp8).unwrap(),
        [("mid".to_string(), ActQuant::E4m3 { gran: 128 })].into()
    );
    let knobs = Knobs {
        precisions: stored(),
        ..Knobs::default()
    };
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

#[test]
fn a_group_by_group_statement_names_declared_groups_and_mixes_no_list() {
    for (stated, says) in [
        ("{\"nowhere\": dtype.nvfp4a4}", "names the group `nowhere`"),
        ("{\"proj\": dtype.nvfp4}", "lists acted precisions"),
        ("[{\"proj\": dtype.nvfp4a4}]", "lists acted precisions"),
        ("{\"proj\": [dtype.nvfp4a4, dtype.nvfp4a4]}", "twice"),
    ] {
        let entry = ENTRY.replace("[dtype.nvfp4a4]", stated);
        let why = format!("{:#}", program(&entry).unwrap_err());
        assert!(why.contains(says), "{stated}: {why}");
    }
}
