//! The lane gate: a program serves each lane its older deployment does.
//! For each deployment (its parts, its drafter) and each pick of a value for
//! every switch, the older package's trace and the program's, with its parts
//! cut alike, pinned to the pick, hash alike.

use std::collections::BTreeSet;

use poem::star::{Deploy, Knobs, Package, Program, Source, same_lanes};
use poem::{Dtype, Platform, Precision};

const OLD: &str = r#"
TEMPLATE = template("raw", stop = ["<eos>"])
TOKENIZER = tokenizer(markers = [["<eos>"]])

SPECS = [
    spec("m", template = TEMPLATE, tokenizer = TOKENIZER, hidden = 16, vocab = 64,
         parts = ["vision"], drafters = ["mtp"],
         schema = [schema(weights = dtype.bf16, kv = dtype.bf16)]),
]

def model(c, deploy):
    w = deploy.weights[0]
    s = struct(
        embed = embed(c.vocab, c.hidden, w),
        head = linear(c.hidden, c.vocab, w),
        echo = linear(c.hidden, c.hidden, w),
        vision = linear(c.hidden, c.hidden, w) if "vision" in deploy.parts else None,
        mtp = linear(c.hidden, c.vocab, w) if deploy.drafter == "mtp" else None,
    )

    def forward(s, inputs):
        switch("stream", ["text", "echo"])
        text = inputs.on(fact.switch("stream", "text"))
        output("logits", s.head(s.embed(text.tokens())))
        echo = inputs.on(fact.switch("stream", "echo"))
        output("echo", s.echo(s.embed(echo.tokens())))
        if s.vision != None:
            output("vision", s.vision(s.embed(inputs.tokens())))
        if s.mtp != None:
            drafted = inputs.on(fact.drafts)
            output("draft", s.mtp(s.embed(drafted.tokens())))

    return module(s, forward)
"#;

const ENTRY: &str = r#"
def forward(s, inputs):
    switch("stream", ["text", "echo"])
    text = inputs.on(fact.switch("stream", "text"))
    output("logits", s.head(s.embed(text.tokens())))
    echo = inputs.on(fact.switch("stream", "echo"))
    output("echo", s.echo(s.embed(echo.tokens())))
    if s.vision != None:
        output("vision", s.vision(s.embed(inputs.tokens())))
    if s.mtp != None:
        drafted = inputs.on(fact.drafts)
        output("draft", s.mtp(s.embed(drafted.tokens())))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed")
    read_weight(b, s.head, "head")
    read_weight(b, s.echo, "echo")
    read_weight(b, s.vision, "vision", part = "vision")
    read_weight(b, s.mtp, "mtp", part = "mtp")

MODEL = model(
    struct(
        embed = embed(64, 16),
        head = linear(16, 64),
        echo = linear(16, 16),
        vision = linear(16, 16),
        mtp = linear(16, 64),
    ),
    forward,
    checkpoints = checkpoints,
    parts = {"vision": "vision", "mtp": "mtp"},
)
"#;

const CHECKPOINTS: &str = include_str!("../../../../models/lib/checkpoints.poem");

fn program(entry: &str) -> Program {
    let entry = format!("load(\"./lib/checkpoints.poem\", \"read_weight\")\n{entry}");
    let source = Source::files([
        ("m.poem", entry.as_str()),
        ("lib/checkpoints.poem", CHECKPOINTS),
    ])
    .unwrap();
    Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"))
}

fn old(parts: &[&str], drafter: Option<&str>) -> poem::Trace {
    let package = Package::new("old", &[("old.poem", OLD)]).unwrap_or_else(|e| panic!("{e:#}"));
    let deploy = Deploy {
        weights: vec![Precision::of(Dtype::Bf16)],
        kv: Dtype::Bf16,
        tp: 1,
        ep: 1,
        parts: parts.iter().map(|p| (*p).to_string()).collect(),
        drafter: drafter.map(str::to_string),
        yarn: None,
        tap: None,
        layers: None,
        experts: None,
    };
    package
        .trace("m", &deploy, "m", Platform::Cuda)
        .unwrap_or_else(|e| panic!("{e:#}"))
}

fn new(p: &Program, parts: &[&str]) -> poem::Trace {
    let knobs = Knobs {
        parts: Some(
            parts
                .iter()
                .map(|p| (*p).to_string())
                .collect::<BTreeSet<_>>(),
        ),
        ..Knobs::default()
    };
    p.trace("m", Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"))
}

#[test]
fn each_deployment_s_lanes_are_the_program_s() {
    let p = program(ENTRY);
    assert_eq!(p.parts().collect::<Vec<_>>(), ["mtp", "vision"]);
    for (parts, drafter, served) in [
        (&[][..], None, &[][..]),
        (&["vision"][..], None, &["vision"][..]),
        (&[][..], Some("mtp"), &["mtp"][..]),
        (&["vision"][..], Some("mtp"), &["mtp", "vision"][..]),
    ] {
        let lanes = same_lanes(&old(parts, drafter), &new(&p, served))
            .unwrap_or_else(|e| panic!("{parts:?} {drafter:?}: {e}"));
        assert_eq!(lanes, 2, "one lane a value of `stream`");
        // The fallback: the whole graphs, unpinned, are the same too.
        assert_eq!(
            poem_ir::canon::difference(&old(parts, drafter), &new(&p, served)),
            None
        );
    }
}

#[test]
fn a_lane_that_differs_is_named_with_how() {
    let p = program(ENTRY);
    // The program serving mtp against the deployment that does not.
    let why = same_lanes(&old(&[], None), &new(&p, &["mtp"])).unwrap_err();
    assert!(why.contains("the lane"), "{why}");

    // A program whose echo stream computes otherwise differs on that lane
    // alone: its text lane is still the deployment's.
    let other = program(&ENTRY.replace(
        "output(\"echo\", s.echo(s.embed(echo.tokens())))",
        "output(\"echo\", s.echo(s.echo(s.embed(echo.tokens()))))",
    ));
    let why = same_lanes(&old(&[], None), &new(&other, &[])).unwrap_err();
    assert!(why.contains("(\"stream\", \"echo\")"), "{why}");
    let text = poem_ir::lane::pinned(&old(&[], None), &[("stream", "text")]).unwrap();
    let text_new = poem_ir::lane::pinned(&new(&other, &[]), &[("stream", "text")]).unwrap();
    assert_eq!(
        poem_ir::lane::lane_hash(&text),
        poem_ir::lane::lane_hash(&text_new)
    );
}

#[test]
fn programs_declaring_other_switches_are_refused() {
    let p = program(&ENTRY.replace("[\"text\", \"echo\"]", "[\"text\", \"echo\", \"audio\"]"));
    let why = same_lanes(&old(&[], None), &new(&p, &[])).unwrap_err();
    assert!(why.contains("declares the switches"), "{why}");
}

#[test]
fn a_part_cut_is_not_read_from_the_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    for (name, shape) in [
        ("echo", [16u64, 16]),
        ("embed", [64, 16]),
        ("head", [64, 16]),
    ] {
        let bytes = vec![0u8; (shape[0] * shape[1]) as usize * 2];
        writer
            .add(name, shape.to_vec(), ztensor::Leaf::BF16, &bytes)
            .unwrap();
    }
    writer.finish().unwrap();
    let src = ztensor::Source::open(&path).unwrap();
    let p = program(ENTRY);
    let served = p.serving_parts(&src, None, None).unwrap();
    assert!(served.is_empty());
    let knobs = Knobs {
        parts: Some(served),
        ..Knobs::default()
    };
    p.import(&src, Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));
}
