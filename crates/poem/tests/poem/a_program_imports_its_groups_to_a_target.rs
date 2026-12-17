//! A deployment imports a program's weights to one dtype, its target
//! (`Knobs::weights`): each leaf weight stating no dtype is held at its
//! group's dtype as the model's `precisions(target)` lays it out, else at
//! the target; a precision named weight by weight comes first.

use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Platform};

const ENTRY: &str = r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    x = s.router(x)
    output("logits", s.head(s.proj(x)))

def precisions(target):
    return {"table": dtype.bf16, "router": dtype.u8g64 if target == dtype.u4g64 else target}

def model():
    return program(
    struct(
        embed = embed(64, 64, group = "table"),
        router = linear(64, 64, group = "router"),
        proj = linear(64, 64, group = "proj"),
        head = linear(64, 64),
    ),
    forward,
    precisions = precisions,
)
"#;

fn dtypes(entry: &str, knobs: &Knobs) -> anyhow::Result<Vec<(String, Dtype)>> {
    let program = Program::open(&Source::files([("m.poem", entry)])?, "m.poem")?;
    let trace = program.trace("m", Platform::Cuda, knobs)?;
    let mut held: Vec<(String, Dtype)> = trace
        .params
        .iter()
        .filter(|p| ["embed", "router", "proj", "head"].contains(&p.name.as_str()))
        .map(|p| (p.name.clone(), p.dtype))
        .collect();
    held.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(held)
}

#[test]
fn each_group_is_imported_as_the_model_lays_it_out() {
    let knobs = Knobs {
        weights: Some(Dtype::U4g64),
        ..Knobs::default()
    };
    assert_eq!(
        dtypes(ENTRY, &knobs).unwrap(),
        [
            ("embed".to_string(), Dtype::Bf16),
            ("head".to_string(), Dtype::U4g64),
            ("proj".to_string(), Dtype::U4g64),
            ("router".to_string(), Dtype::U8g64),
        ]
    );
}

#[test]
fn a_precision_named_by_weight_comes_before_its_group_s() {
    let mut knobs = Knobs {
        weights: Some(Dtype::U4g64),
        ..Knobs::default()
    };
    knobs
        .precisions
        .insert("router".to_string(), poem::Precision::of(Dtype::Bf16));
    let held = dtypes(ENTRY, &knobs).unwrap();
    assert!(
        held.contains(&("router".to_string(), Dtype::Bf16)),
        "{held:?}"
    );
}

#[test]
fn without_a_target_the_weights_compute_as_they_did() {
    let held = dtypes(ENTRY, &Knobs::default()).unwrap();
    assert!(held.iter().all(|(_, d)| *d == Dtype::Bf16), "{held:?}");
}

#[test]
fn a_layout_naming_a_group_the_model_declares_none_of_is_refused() {
    let entry = ENTRY.replace(r#""table": dtype.bf16"#, r#""tables": dtype.bf16"#);
    let knobs = Knobs {
        weights: Some(Dtype::U4g64),
        ..Knobs::default()
    };
    let why = dtypes(&entry, &knobs).unwrap_err();
    assert!(format!("{why:#}").contains("the group `tables`"), "{why:#}");
}

#[test]
fn a_layout_that_is_no_function_is_refused() {
    let entry = ENTRY.replace("precisions = precisions,", "precisions = 1,");
    let why = dtypes(&entry, &Knobs::default()).unwrap_err();
    assert!(
        format!("{why:#}").contains("`precisions` is a function"),
        "{why:#}"
    );
}

/// Each product's activations' quantization in a trace, by its weight.
fn acts(trace: &poem::Trace) -> Vec<(String, Option<poem_ir::ActQuant>)> {
    let mut held: Vec<_> = trace
        .nodes
        .iter()
        .filter_map(|node| match &node.op {
            poem_ir::Operation::Linear(poem_ir::Linear::Matmul { w, quant, .. }) => {
                match trace.values[w.0 as usize].def {
                    poem_ir::Def::Weight(at) => {
                        Some((trace.params[at as usize].name.clone(), *quant))
                    }
                    _ => None,
                }
            }
            _ => None,
        })
        .collect();
    held.sort_by(|a, b| a.0.cmp(&b.0));
    held
}

/// A release choosing its projections' precision layer by layer (ModelOpt's
/// mixes) holds one group's members FP8, NVFP4 and bf16: the group's
/// activations' quantization pairs with the members whose dtype forms an
/// acted pair with it, and the others (a member at its compute dtype, NVFP4
/// under e4m3 activations) read their activations as they are.
#[test]
fn a_group_s_activations_are_quantized_for_the_members_they_pair_with_only() {
    const MIXED: &str = r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    output("logits", s.c(s.b(s.a(x))))

def model():
    return program(
    struct(
        embed = embed(256, 256, dtype.bf16),
        a = linear(256, 256, group = "proj"),
        b = linear(256, 256, group = "proj"),
        c = linear(256, 256, group = "proj"),
    ),
    forward,
)
"#;
    let program = Program::open(&Source::files([("m.poem", MIXED)]).unwrap(), "m.poem").unwrap();
    let mut knobs = Knobs::default();
    for (name, dtype) in [
        ("a", Dtype::E4m3tile128),
        ("b", Dtype::Bf16),
        ("c", Dtype::Nvfp4),
    ] {
        knobs
            .precisions
            .insert(name.to_string(), poem::Precision::of(dtype));
    }
    let gran = poem_ir::ActQuant::E4m3 { gran: 128 };
    knobs
        .act
        .get_or_insert_default()
        .insert("proj".to_string(), gran);
    let trace = program.trace("m", Platform::Cuda, &knobs).unwrap();
    assert_eq!(
        acts(&trace),
        [
            ("a".to_string(), Some(gran)),
            ("b".to_string(), None),
            ("c".to_string(), None),
        ]
    );
}

/// A leaf's group is keyed by the name its weight is materialized at: a
/// biased linear's `.w`, and a wrapper's primary field (a LoRA's `base`)
/// at the wrapper's own name.
#[test]
fn a_group_names_each_weight_as_it_is_materialized() {
    const NAMED: &str = r#"
def wrapped(proj):
    def forward(s, x):
        return s.base(x)

    return module(struct(base = proj), forward, primary = "base")

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    output("logits", s.o(s.q(x)))

def model():
    return program(
    struct(
        embed = embed(64, 64, group = "table"),
        q = linear(64, 64, bias = True, group = "proj"),
        o = wrapped(linear(64, 64, group = "proj")),
    ),
    forward,
)
"#;
    let program = Program::open(&Source::files([("m.poem", NAMED)]).unwrap(), "m.poem").unwrap();
    let trace = program
        .trace("m", Platform::Cuda, &Knobs::default())
        .unwrap();
    let groups = program.groups();
    for name in ["q.w", "o"] {
        assert!(
            trace.params.iter().any(|p| p.name == name),
            "the trace holds `{name}`"
        );
        assert_eq!(
            groups.get(name).map(String::as_str),
            Some("proj"),
            "{groups:?}"
        );
    }
    assert!(
        !groups.contains_key("q") && !groups.contains_key("o.base"),
        "{groups:?}"
    );
}
