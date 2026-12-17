//! A part may be several fields of the state (`parts = {"audio": ["dec",
//! "q"]}`): served where the checkpoint holds every weight under them, both
//! cut where it holds none, and refused where it holds one field's weights
//! and not the other's, half a part.

use std::collections::BTreeSet;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    if s.dec != None:
        output("audio", s.dec.proj(s.q.proj(x)))
    output("logits", s.head(x))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")
    if s.dec != None:
        read_weight(b, s.dec.proj, "dec.proj.weight", part = "audio")
        read_weight(b, s.q.proj, "q.proj.weight", part = "audio")

def model():
    return program(
    struct(
        embed = embed(64, 16),
        head = linear(16, 64),
        dec = struct(proj = linear(16, 16)),
        q = struct(proj = linear(16, 16)),
    ),
    forward,
    checkpoints = checkpoints,
    parts = {"audio": ["dec", "q"]},
)
"#;

const CHECKPOINTS: &str = include_str!("../../../../importers/lib/codec.poem");

fn program(entry: &str) -> anyhow::Result<Program> {
    let source = Source::files([("m.poem", entry), ("lib/checkpoints.poem", CHECKPOINTS)])?;
    Program::open(&source, "m.poem")
}

fn checkpoint(dir: &std::path::Path, names: &[&str]) -> ztensor::Source {
    let path = dir.join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    let mut names = names.to_vec();
    names.sort_unstable();
    for name in names {
        let shape = match name {
            "embed.weight" | "head.weight" => vec![64, 16],
            _ => vec![16, 16],
        };
        let bytes = vec![0u8; shape.iter().product::<u64>() as usize * 2];
        writer
            .add(name, shape, ztensor::Leaf::BF16, &bytes)
            .unwrap();
    }
    writer.finish().unwrap();
    ztensor::Source::open(&path).unwrap()
}

const TEXT: [&str; 2] = ["embed.weight", "head.weight"];

fn params(p: &Program, parts: &[&str]) -> Vec<String> {
    let knobs = Knobs {
        parts: Some(parts.iter().map(|p| (*p).to_string()).collect()),
        ..Knobs::default()
    };
    let trace = p
        .trace("m", Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));
    trace.params.iter().map(|p| p.name.clone()).collect()
}

#[test]
fn a_part_of_two_fields_is_served_and_cut_whole() {
    let p = program(ENTRY).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(p.parts().collect::<Vec<_>>(), ["audio"]);
    let served = params(&p, &["audio"]);
    assert!(served.contains(&"dec.proj".to_string()), "{served:?}");
    assert!(served.contains(&"q.proj".to_string()), "{served:?}");
    let cut = params(&p, &[]);
    assert!(
        !cut.iter()
            .any(|n| n.starts_with("dec") || n.starts_with("q.")),
        "{cut:?}"
    );
}

#[test]
fn a_checkpoint_holding_every_field_of_the_part_serves_it() {
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(
        dir.path(),
        &[&TEXT[..], &["dec.proj.weight", "q.proj.weight"]].concat(),
    );
    let p = program(ENTRY).unwrap();
    assert_eq!(
        p.live_parts(&src).unwrap(),
        BTreeSet::from(["audio".to_string()])
    );
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &TEXT);
    assert!(p.live_parts(&src).unwrap().is_empty());
}

#[test]
fn a_checkpoint_holding_half_a_part_is_refused() {
    let p = program(ENTRY).unwrap();
    for (held, missed) in [
        ("dec.proj.weight", "q.proj.weight"),
        ("q.proj.weight", "dec.proj.weight"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let src = checkpoint(dir.path(), &[&TEXT[..], &[held]].concat());
        let why = format!("{}", p.live_parts(&src).unwrap_err());
        assert!(
            why.contains("holds some of the part `audio`'s weights") && why.contains(missed),
            "{why}"
        );
        assert!(!why.contains(held), "{why}");
    }
}

#[test]
fn a_part_of_several_fields_is_declared_of_fields_the_state_has() {
    let one = ENTRY.replace("[\"dec\", \"q\"]", "[\"dec\"]");
    let why = format!("{:#}", program(&one).unwrap_err());
    assert!(why.contains("lists two fields or more, each once"), "{why}");
    let twice = ENTRY.replace("[\"dec\", \"q\"]", "[\"dec\", \"dec\"]");
    let why = format!("{:#}", program(&twice).unwrap_err());
    assert!(why.contains("lists two fields or more, each once"), "{why}");
    let stray = ENTRY.replace("[\"dec\", \"q\"]", "[\"dec\", \"codes\"]");
    let why = format!("{:#}", program(&stray).unwrap_err());
    assert!(
        why.contains("the part `audio` is the field `codes`, which the model's state has not"),
        "{why}"
    );
    let shared = ENTRY.replace(
        "parts = {\"audio\": [\"dec\", \"q\"]}",
        "parts = {\"audio\": [\"dec\", \"q\"], \"codes\": \"q\"}",
    );
    let why = format!("{:#}", program(&shared).unwrap_err());
    assert!(why.contains("are both the field `q`"), "{why}");
}
