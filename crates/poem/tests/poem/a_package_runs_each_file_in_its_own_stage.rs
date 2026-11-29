//! A package's entries run in their own stage; a builtin called outside its
//! stage, or another misuse of the DSL, is an error naming the script's line
//! rather than a crash.

use poem::star::{Deploy, Package};
use poem::{Dtype, Platform};

const HEADER: &str = r#"
TEMPLATE = template("raw", stop = ["<eos>"])
TOKENIZER = tokenizer(markers = [["<eos>"]])
SPECS = [spec("toy", template = TEMPLATE, tokenizer = TOKENIZER, vocab = 16, hidden = 8)]
"#;

fn deploy() -> Deploy {
    Deploy {
        weights: vec![Dtype::Bf16.into()],
        kv: Dtype::Bf16,
        tp: 1,
        ep: 1,
        parts: vec![],
        drafter: None,
        yarn: None,
        tap: None,
        layers: None,
        experts: None,
    }
}

fn package(body: &str) -> anyhow::Result<Package> {
    Package::new("toy", &[("toy.poem", &format!("{HEADER}\n{body}"))])
}

#[test]
fn a_forward_traces_the_ops_it_calls() {
    let body = r#"
def model(c, deploy):
    s = struct(
        embed = embed(c.vocab, c.hidden, deploy.weights[0]),
        head = linear(c.hidden, c.vocab, deploy.weights[0]),
    )

    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        return ops.linear.lm_head(x, s.head)

    return module(s, forward)
"#;
    let trace = package(body)
        .unwrap()
        .trace("toy", &deploy(), "toy-bf16", Platform::Cuda)
        .unwrap_or_else(|e| panic!("{e:#}"));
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
    let body = r#"
def model(c, deploy):
    return ops.linear.matmul(None, None)
"#;
    let why = package(body)
        .expect("every file sees every builtin, so the package loads")
        .trace("toy", &deploy(), "toy-bf16", Platform::Cuda)
        .expect_err("a layout records no trace for an op to join");
    let why = format!("{why:#}");
    assert!(why.contains("ops.linear.matmul"), "{why}");
    assert!(
        why.contains("toy/toy.poem:8"),
        "at the line that calls one: {why}"
    );
}

#[test]
fn a_misused_op_is_an_error_at_the_scripts_line() {
    let body = r#"
def model(c, deploy):
    s = struct(
        embed = embed(c.vocab, c.hidden, deploy.weights[0]),
        head = linear(c.hidden, c.vocab, deploy.weights[0]),
    )

    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        y = ops.elemwise.add(x.on(fact.drafts()), x.on(~fact.drafts()))
        return ops.linear.lm_head(y, s.head)

    return module(s, forward)
"#;
    let why = package(body)
        .unwrap()
        .trace("toy", &deploy(), "toy-bf16", Platform::Cuda)
        .expect_err("two arms do not add");
    let why = format!("{why:#}");
    assert!(
        why.contains("mixes values from different split arms"),
        "{why}"
    );
    assert!(why.contains("toy/toy.poem"), "it names the script: {why}");
}

#[test]
fn a_package_may_be_one_file() {
    let body = r#"
def model(c, deploy):
    s = struct(
        embed = embed(c.vocab, c.hidden, deploy.weights[0]),
        head = linear(c.hidden, c.vocab, deploy.weights[0]),
    )

    def forward(s, inputs):
        return ops.linear.lm_head(s.embed(inputs.tokens()), s.head)

    return module(s, forward)
"#;
    let pkg = package(body).expect("one file, every entry");
    pkg.trace("toy", &deploy(), "toy-bf16", Platform::Cuda)
        .expect("it traces cleanly");
}

#[test]
fn an_entry_is_defined_once() {
    let m = format!(
        "{HEADER}\ndef model(c, deploy):\n    return module(struct(), lambda s, inputs: None)\n"
    );
    let dup = "def model(c, deploy):\n    return module(struct(), lambda s, inputs: None)\n";
    let why = Package::new("toy", &[("a.poem", &m), ("b.poem", dup)])
        .expect("a package loads whatever its files define")
        .trace("toy", &deploy(), "toy-bf16", Platform::Cuda)
        .expect_err("`model` is defined twice");
    let why = format!("{why:#}");
    assert!(
        why.contains("defines `model` in both `a.poem` and `b.poem`"),
        "{why}"
    );
}

#[test]
fn a_library_is_loaded_by_any_file_that_needs_it() {
    let src = format!(
        r#"load("//lib/head/forward.poem", "read_out")
{HEADER}
def model(c, deploy):
    s = struct(
        embed = embed(c.vocab, c.hidden, deploy.weights[0]),
        head = linear(c.hidden, c.vocab, deploy.weights[0]),
    )

    def forward(s, inputs):
        return read_out(s, s.embed(inputs.tokens()))

    return module(s, forward)
"#
    );
    let library = r#"
def read_out(s, x):
    return ops.linear.lm_head(x, s.head)
"#;
    let package = Package::new(
        "toy",
        &[("toy.poem", &src), ("//lib/head/forward.poem", library)],
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let trace = package
        .trace("toy", &deploy(), "toy-bf16", Platform::Cuda)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(trace.params.len(), 2);
}
