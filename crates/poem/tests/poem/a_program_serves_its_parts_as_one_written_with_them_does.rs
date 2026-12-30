//! A program serving some of its parts is the program with those parts
//! written in: for each pick of parts and drafter the two trace the same.

use std::collections::BTreeSet;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

/// The program with the parts it serves written in: `{vision}` and `{mtp}`
/// each `True` where it serves that part.
const OLD: &str = r#"
s = struct(
    embed = embed(64, 16, dtype.bf16),
    head = linear(16, 64, dtype.bf16),
    echo = linear(16, 16, dtype.bf16),
    vision = linear(16, 16, dtype.bf16) if {vision} else None,
    mtp = linear(16, 64, dtype.bf16) if {mtp} else None,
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

def model():
    return program(s, forward)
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

def model():
    return program(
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

const CHECKPOINTS: &str = include_str!("../../../../importers/lib/codec.poem");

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
    let said = |on: bool| if on { "True" } else { "False" };
    let source = OLD
        .replace("{vision}", said(parts.contains(&"vision")))
        .replace("{mtp}", said(drafter == Some("mtp")));
    let source = Source::files([("old.poem", source.as_str())]).unwrap();
    Program::open(&source, "old.poem")
        .and_then(|p| p.trace("m", Platform::Cuda, &Knobs::default()))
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
fn each_deployment_traces_the_program_with_its_parts_written_in() {
    let p = program(ENTRY);
    assert_eq!(p.parts().collect::<Vec<_>>(), ["mtp", "vision"]);
    for (parts, drafter, served) in [
        (&[][..], None, &[][..]),
        (&["vision"][..], None, &["vision"][..]),
        (&[][..], Some("mtp"), &["mtp"][..]),
        (&["vision"][..], Some("mtp"), &["mtp", "vision"][..]),
    ] {
        assert_eq!(
            poem_ir::canon::difference(&old(parts, drafter), &new(&p, served)),
            None
        );
    }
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
