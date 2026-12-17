//! A deployment stretches its model's rope by YaRN (`Knobs::yarn`, a
//! name's `-yarn{f}`): a rope the model states may be stretched
//! (`stretched(native)`, its native context) turns at the stretched
//! frequencies; one given no stretch turns as stated; and a model stating
//! no rope a stretch applies to refuses one by name.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_ir::{Elemwise, Operation, Trace};

fn entry(scaling: &str) -> String {
    format!(
        r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    q = ops.elemwise.rope(s.q(x), inputs.positions(), 16, 10000.0, rotary.partial(16), scaling = {scaling})
    output("logits", ops.linear.lm_head(q, s.head))

def model():
    return program(
    struct(embed = embed(64, 64), q = linear(64, 64), head = linear(64, 64)),
    forward,
)
"#
    )
}

fn traced(scaling: &str, yarn: Option<u32>) -> anyhow::Result<Trace> {
    let text = entry(scaling);
    let program = Program::open(&Source::files([("m.poem", text.as_str())])?, "m.poem")?;
    program.trace(
        "m",
        Platform::Cuda,
        &Knobs {
            yarn,
            ..Knobs::default()
        },
    )
}

/// Whether each rope turns at frequencies stated outright.
fn stretched(trace: &Trace) -> Vec<bool> {
    trace
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            Operation::Elemwise(Elemwise::Rope { freqs, .. }) => Some(freqs.is_some()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_stretchable_rope_turns_stretched_only_under_a_stretch() {
    let native = traced("stretched(4096)", None).unwrap();
    assert_eq!(stretched(&native), [false]);
    let stretched_by_4 = traced("stretched(4096)", Some(4)).unwrap();
    assert_eq!(stretched(&stretched_by_4), [true]);
}

#[test]
fn a_model_stating_no_stretchable_rope_refuses_a_stretch_by_name() {
    assert_eq!(stretched(&traced("None", None).unwrap()), [false]);
    let why = traced("None", Some(4)).unwrap_err().to_string();
    assert!(why.contains("no rope a stretch applies to"), "{why}");
    assert!(why.contains("-yarn4"), "{why}");
}
