//! A program traces as the older package it replaces does: the same graph
//! for the same sizes and dtypes, its kv at the knob's dtype, else the model's
//! own, else bf16.

use poem::star::{Deploy, Knobs, Package, Program, Source};
use poem::{Dtype, Platform, Precision};

const OLD: &str = r#"
TEMPLATE = template("raw", stop = ["<eos>"])
TOKENIZER = tokenizer(markers = [["<eos>"]])

SPECS = [
    spec("m", template = TEMPLATE, tokenizer = TOKENIZER, hidden = 16, vocab = 64, layers = 2,
         schema = [schema(weights = dtype.bf16, kv = dtype.bf16), schema(weights = dtype.bf16, kv = dtype.e4m3)]),
]

def model(c, deploy):
    e = embed(c.vocab, c.hidden, deploy.weights[0])
    s = struct(
        embed = e,
        head = e.as_linear(),
        layers = [struct(q = linear(c.hidden, c.hidden, deploy.weights[0]), kv = state([1, c.hidden], deploy.kv)) for _ in range(c.layers)],
    )

    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        for l in s.layers:
            x = l.q(x)
        output("logits", s.head(x))

    return module(s, forward)
"#;

const FAMILY: &str = r#"
def tiny(vocab, hidden, layers, kv = None):
    e = embed(vocab, hidden)
    s = struct(
        embed = e,
        head = e.as_linear(),
        layers = [struct(q = linear(hidden, hidden), kv = state([1, hidden])) for _ in range(layers)],
    )

    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        for l in s.layers:
            x = l.q(x)
        output("logits", s.head(x))

    return model(s, forward, kv = kv)
"#;

fn program(entry: &str) -> Program {
    let source = Source::files([("lib/tiny.poem", FAMILY), ("m.poem", entry)]).unwrap();
    Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"))
}

fn old(kv: Dtype) -> poem::Trace {
    old_at(kv, Dtype::Bf16)
}

fn old_at(kv: Dtype, weights: Dtype) -> poem::Trace {
    let package = Package::new("old", &[("old.poem", OLD)]).unwrap_or_else(|e| panic!("{e:#}"));
    let deploy = Deploy {
        weights: vec![Precision::of(weights)],
        kv,
        tp: 1,
        ep: 1,
        parts: Vec::new(),
        drafter: None,
        yarn: None,
        tap: None,
        layers: None,
        experts: None,
    };
    package
        .trace("m", &deploy, "m", Platform::Cuda)
        .unwrap_or_else(|e| panic!("{e:#}"))
}

const ENTRY: &str =
    "load(\"./lib/tiny.poem\", \"tiny\")\n\nMODEL = tiny(vocab = 64, hidden = 16, layers = 2)\n";

#[test]
fn a_program_traces_the_older_package_s_graph() {
    let new = program(ENTRY)
        .trace("m", Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(poem_ir::canon::difference(&old(Dtype::Bf16), &new), None);
}

#[test]
fn its_kv_is_the_knob_s_then_the_model_s_then_bf16() {
    let e4m3 = Knobs {
        kv: Some(Dtype::E4m3),
        ..Knobs::default()
    };
    let p = program(ENTRY);
    assert_eq!(p.kv(), None);
    let knobbed = p.trace("m", Platform::Cuda, &e4m3).unwrap();
    assert_eq!(
        poem_ir::canon::difference(&old(Dtype::E4m3), &knobbed),
        None
    );
    assert!(poem_ir::canon::difference(&old(Dtype::Bf16), &knobbed).is_some());

    let preferring = program(
        "load(\"./lib/tiny.poem\", \"tiny\")\n\nMODEL = tiny(vocab = 64, hidden = 16, layers = 2, kv = dtype.e4m3)\n",
    );
    assert_eq!(preferring.kv(), Some(Dtype::E4m3));
    let own = preferring
        .trace("m", Platform::Cuda, &Knobs::default())
        .unwrap();
    assert_eq!(poem_ir::canon::difference(&old(Dtype::E4m3), &own), None);
    let overridden = preferring
        .trace(
            "m",
            Platform::Cuda,
            &Knobs {
                kv: Some(Dtype::Bf16),
                ..Knobs::default()
            },
        )
        .unwrap();
    assert_eq!(
        poem_ir::canon::difference(&old(Dtype::Bf16), &overridden),
        None
    );
}

#[test]
fn its_weights_take_the_precisions_a_deployment_states_by_name() {
    let old = old_at(Dtype::Bf16, Dtype::F32);
    let precisions = old
        .params
        .iter()
        .map(|p| (p.name.clone(), Precision::of(p.dtype)))
        .collect();
    let knobs = Knobs {
        precisions,
        ..Knobs::default()
    };
    let new = program(ENTRY)
        .trace("m", Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(poem_ir::canon::difference(&old, &new), None);
    let plain = program(ENTRY)
        .trace("m", Platform::Cuda, &Knobs::default())
        .unwrap();
    assert!(poem_ir::canon::difference(&old, &plain).is_some());
}
