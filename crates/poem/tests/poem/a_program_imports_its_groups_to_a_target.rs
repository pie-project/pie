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

MODEL = model(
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
