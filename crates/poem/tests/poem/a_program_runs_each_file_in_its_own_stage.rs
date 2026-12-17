//! A program's entry runs in its own stage; a builtin called outside its
//! stage, or another misuse of the DSL, is an error naming the script's line
//! rather than a crash.

use poem::Platform;
use poem::star::{Knobs, Program, Source};

fn traced(files: &[(&str, &str)]) -> anyhow::Result<poem::Trace> {
    let source = Source::files(files.iter().copied())?;
    Program::open(&source, "toy.poem")?.trace("toy", Platform::Cuda, &Knobs::default())
}

const LAYOUT: &str = r#"
s = struct(
    embed = embed(16, 8, dtype.bf16),
    head = linear(8, 16, dtype.bf16),
)
"#;

#[test]
fn a_forward_traces_the_ops_it_calls() {
    let entry = format!(
        "{LAYOUT}
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    output(\"logits\", ops.linear.lm_head(x, s.head))

def model():
    return program(s, forward)
"
    );
    let trace = traced(&[("toy.poem", &entry)]).unwrap_or_else(|e| panic!("{e:#}"));
    let ops: Vec<&str> = trace
        .nodes
        .iter()
        .map(|n| {
            use poem::Operands;
            n.op.name()
        })
        .collect();
    assert_eq!(ops, ["gather.embed", "linear.matmul"], "{ops:?}");
    assert_eq!(trace.params.len(), 2);
}

#[test]
fn an_op_called_by_a_layout_is_an_error_at_its_line() {
    let entry = "\nX = ops.linear.matmul(None, None)\ndef model():\n    return program(struct(), lambda s, inputs: None)\n";
    let why =
        traced(&[("toy.poem", entry)]).expect_err("a layout records no trace for an op to join");
    let why = format!("{why:#}");
    assert!(why.contains("ops.linear.matmul"), "{why}");
    assert!(
        why.contains("toy.poem:2"),
        "at the line that calls one: {why}"
    );
}

#[test]
fn a_misused_op_is_an_error_at_the_scripts_line() {
    let entry = format!(
        "{LAYOUT}
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    y = ops.elemwise.add(x.on(fact.drafts), x.on(~fact.drafts))
    output(\"logits\", ops.linear.lm_head(y, s.head))

def model():
    return program(s, forward)
"
    );
    let why = traced(&[("toy.poem", &entry)]).expect_err("two arms do not add");
    let why = format!("{why:#}");
    assert!(
        why.contains("mixes values from different split arms"),
        "{why}"
    );
    assert!(why.contains("toy.poem"), "it names the script: {why}");
}

#[test]
fn a_library_is_loaded_by_any_file_that_needs_it() {
    let entry = format!(
        "load(\"./lib/head/forward.poem\", \"read_out\")
{LAYOUT}
def forward(s, inputs):
    output(\"logits\", read_out(s, s.embed(inputs.tokens())))

def model():
    return program(s, forward)
"
    );
    let library = r#"
def read_out(s, x):
    return ops.linear.lm_head(x, s.head)
"#;
    let trace = traced(&[("toy.poem", &entry), ("lib/head/forward.poem", library)])
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(trace.params.len(), 2);
}
