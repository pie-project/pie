//! A part of a program (a field of its state its weights are read under) is
//! served where the checkpoint holds every weight of it, cut where it holds
//! none, and refused where it holds some; a config may narrow the parts
//! served, never ask for one the checkpoint does not hold.

use std::collections::BTreeSet;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    if s.vision != None:
        output("vision", s.vision.proj(x))
    output("logits", s.head(x))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")
    if s.vision != None:
        read_weight(b, s.vision.proj, "vision.proj.weight", part = "vision")
        read_weight(b, s.vision.norm, "vision.norm.weight", part = "vision")

MODEL = model(
    struct(
        embed = embed(64, 16),
        head = linear(16, 64),
        vision = struct(proj = linear(16, 16), norm = linear(16, 16)),
    ),
    forward,
    checkpoints = checkpoints,
    parts = ["vision"],
)
"#;

const CHECKPOINTS: &str = include_str!("../../../../models/lib/checkpoints.poem");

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
            "embed.weight" => vec![64, 16],
            "head.weight" => vec![64, 16],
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
const VISION: [&str; 2] = ["vision.proj.weight", "vision.norm.weight"];

fn serving(parts: &[&str]) -> Knobs {
    Knobs {
        parts: Some(parts.iter().map(|p| (*p).to_string()).collect()),
        ..Knobs::default()
    }
}

fn params(p: &Program, knobs: &Knobs) -> Vec<String> {
    let trace = p
        .trace("m", Platform::Cuda, knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));
    trace.params.iter().map(|p| p.name.clone()).collect()
}

#[test]
fn a_checkpoint_holding_a_part_serves_it() {
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &[&TEXT[..], &VISION[..]].concat());
    let p = program(ENTRY).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(p.parts().collect::<Vec<_>>(), ["vision"]);
    let live = p.serving_parts(&src, None).unwrap();
    assert_eq!(live, BTreeSet::from(["vision".to_string()]));
    let knobs = Knobs {
        parts: Some(live),
        ..Knobs::default()
    };
    assert!(params(&p, &knobs).contains(&"vision.proj".to_string()));
    p.import(&src, Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));
}

#[test]
fn a_checkpoint_holding_none_of_a_part_serves_without_it() {
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &TEXT);
    let p = program(ENTRY).unwrap();
    let live = p.serving_parts(&src, None).unwrap();
    assert!(live.is_empty());
    let knobs = serving(&[]);
    let names = params(&p, &knobs);
    assert!(!names.iter().any(|n| n.starts_with("vision")), "{names:?}");
    // The cut part's weights are not read: the text-only checkpoint imports.
    p.import(&src, Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));
    // Asking for the part it does not hold is refused.
    let why = p
        .serving_parts(&src, Some(&["vision".to_string()]))
        .unwrap_err();
    assert!(
        format!("{why}").contains("holds none of its weights"),
        "{why}"
    );
}

#[test]
fn a_checkpoint_holding_some_of_a_part_is_refused_with_what_it_misses() {
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &[&TEXT[..], &VISION[..1]].concat());
    let p = program(ENTRY).unwrap();
    let why = format!("{}", p.live_parts(&src).unwrap_err());
    assert!(why.contains("vision.norm.weight"), "{why}");
    assert!(!why.contains("vision.proj.weight"), "{why}");
}

#[test]
fn a_config_narrows_the_parts_and_names_only_the_model_s() {
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &[&TEXT[..], &VISION[..]].concat());
    let p = program(ENTRY).unwrap();
    assert!(p.serving_parts(&src, Some(&[])).unwrap().is_empty());
    let why = p
        .serving_parts(&src, Some(&["audio".to_string()]))
        .unwrap_err();
    assert!(format!("{why}").contains("has no part `audio`"), "{why}");
    let why = p
        .trace("m", Platform::Cuda, &serving(&["audio"]))
        .unwrap_err();
    assert!(format!("{why}").contains("no part `audio`"), "{why}");
}

#[test]
fn a_part_is_declared_and_a_field_of_the_state() {
    // Read as a part, and not declared one.
    let stray = ENTRY.replace(
        "part = \"vision\")\n        read_weight(b, s.vision.norm",
        "part = \"eyes\")\n        read_weight(b, s.vision.norm",
    );
    let why = format!("{:#}", program(&stray).unwrap_err());
    assert!(
        why.contains("part `eyes` is read but not declared in model(parts=)"),
        "{why}"
    );
    // Declared, and no field of the state.
    let stray = ENTRY.replace("parts = [\"vision\"]", "parts = [\"vision\", \"eyes\"]");
    let why = format!("{:#}", program(&stray).unwrap_err());
    assert!(why.contains("the part `eyes` is no field"), "{why}");
    // Read as a part with no part declared at all.
    let undeclared = ENTRY.replace("    parts = [\"vision\"],\n", "");
    let why = format!("{:#}", program(&undeclared).unwrap_err());
    assert!(
        why.contains("part `vision` is read but not declared in model(parts=)"),
        "{why}"
    );
}
