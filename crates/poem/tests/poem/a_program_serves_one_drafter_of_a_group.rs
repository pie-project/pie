//! Parts a model serves one at most (`program(..., exclusive = [...])`), its
//! drafters: a deployment serves the one it names, else the first its
//! checkpoint holds; two parts of a group may be one field of the state, one
//! of them without some of what the field holds (EAGLE, the MTP head but for
//! its norm); a part holding no weight (drafting by itself, its rows alone)
//! is held by every checkpoint.

use std::collections::BTreeSet;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    if s.mtp != None:
        d = s.mtp.fc(x)
        if s.mtp.norm != None:
            d = s.mtp.norm(d)
        output("draft", d)
    if s.dflash != None:
        output("block", s.dflash.fc(x))
    output("logits", s.head(x))

def read_drafts(b, s):
    d = s.mtp
    # While the probe runs every part's names are noted; an import reads
    # the one its state holds: MTP's, with its norm, or EAGLE's, without.
    if not b.reads_weights or (d != None and d.norm != None):
        read_weight(b, d.fc if d != None else None, "mtp.fc.weight", part = "mtp")
        read_weight(b, d.norm if d != None else None, "mtp.norm.weight", part = "mtp")
    if not b.reads_weights or (d != None and d.norm == None):
        read_weight(b, d.fc if d != None else None, "aux.fc.weight", part = "eagle")
    read_weight(b, s.dflash.fc if s.dflash != None else None, "dflash.fc.weight", part = "dflash")

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")
    read_drafts(b, s)

def model():
    return program(
    struct(
        embed = embed(64, 16),
        head = linear(16, 64),
        mtp = struct(fc = linear(16, 16), norm = linear(16, 16)),
        dflash = struct(fc = linear(16, 16)),
        draft = state([tokens, 16], dtype.bf16),
    ),
    forward,
    checkpoints = checkpoints,
    parts = {
        "self": "draft",
        "mtp": "mtp",
        "eagle": part("mtp", without = ["norm"]),
        "dflash": "dflash",
    },
    exclusive = [["mtp", "eagle", "dflash", "self"]],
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
const MTP: [&str; 2] = ["mtp.fc.weight", "mtp.norm.weight"];
const EAGLE: [&str; 1] = ["aux.fc.weight"];

fn serving(parts: &[&str]) -> Knobs {
    Knobs {
        parts: Some(parts.iter().map(|p| (*p).to_string()).collect()),
        ..Knobs::default()
    }
}

fn params(p: &Program, parts: &[&str]) -> Vec<String> {
    let trace = p
        .trace("m", Platform::Cuda, &serving(parts))
        .unwrap_or_else(|e| panic!("{e:#}"));
    trace.params.iter().map(|p| p.name.clone()).collect()
}

fn set(parts: &[&str]) -> BTreeSet<String> {
    parts.iter().map(|p| (*p).to_string()).collect()
}

#[test]
fn a_part_sharing_a_field_is_served_without_what_it_lacks() {
    let p = program(ENTRY).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(p.exclusive(), [vec!["mtp", "eagle", "dflash", "self"]]);
    let mtp = params(&p, &["mtp"]);
    assert!(
        mtp.contains(&"mtp.fc".to_string()) && mtp.contains(&"mtp.norm".to_string()),
        "{mtp:?}"
    );
    let eagle = params(&p, &["eagle"]);
    assert!(eagle.contains(&"mtp.fc".to_string()), "{eagle:?}");
    assert!(!eagle.contains(&"mtp.norm".to_string()), "{eagle:?}");
    let none = params(&p, &[]);
    assert!(
        !none
            .iter()
            .any(|n| n.starts_with("mtp") || n.starts_with("dflash")),
        "{none:?}"
    );
    let dflash = params(&p, &["dflash"]);
    assert!(dflash.contains(&"dflash.fc".to_string()), "{dflash:?}");
    assert!(!dflash.iter().any(|n| n.starts_with("mtp")), "{dflash:?}");
}

#[test]
fn two_parts_of_a_group_are_never_served_together() {
    let p = program(ENTRY).unwrap();
    let why = format!(
        "{:#}",
        p.trace("m", Platform::Cuda, &serving(&["mtp", "eagle"]))
            .unwrap_err()
    );
    assert!(why.contains("serves one at most of"), "{why}");
}

#[test]
fn a_checkpoint_serves_the_drafter_asked_for_else_the_first_it_holds() {
    let p = program(ENTRY).unwrap();

    // Drafting by itself holds no weight: every checkpoint holds it, and,
    // last of its group, a checkpoint shipping no head serves it.
    let dir = tempfile::tempdir().unwrap();
    let text = checkpoint(dir.path(), &TEXT);
    assert_eq!(p.live_parts(&text).unwrap(), set(&["self"]));
    assert_eq!(p.serving_parts(&text, None, None).unwrap(), set(&["self"]));

    let dir = tempfile::tempdir().unwrap();
    let mtp = checkpoint(dir.path(), &[&TEXT[..], &MTP[..]].concat());
    assert_eq!(p.live_parts(&mtp).unwrap(), set(&["self", "mtp"]));
    // One shipping a trained head serves it.
    assert_eq!(p.serving_parts(&mtp, None, None).unwrap(), set(&["mtp"]));
    assert_eq!(
        p.serving_parts(&mtp, None, Some("mtp")).unwrap(),
        set(&["mtp"])
    );
    let why = format!(
        "{}",
        p.serving_parts(&mtp, None, Some("eagle")).unwrap_err()
    );
    assert!(why.contains("holds none of its weights"), "{why}");
    p.import(&mtp, Platform::Cuda, &serving(&["mtp"]))
        .unwrap_or_else(|e| panic!("{e:#}"));

    let dir = tempfile::tempdir().unwrap();
    let eagle = checkpoint(dir.path(), &[&TEXT[..], &EAGLE[..]].concat());
    assert_eq!(
        p.serving_parts(&eagle, None, Some("eagle")).unwrap(),
        set(&["eagle"])
    );
    p.import(&eagle, Platform::Cuda, &serving(&["eagle"]))
        .unwrap_or_else(|e| panic!("{e:#}"));

    // A checkpoint holding both heads: the first of the group, or the one
    // asked; two of the group asked for are refused.
    let dir = tempfile::tempdir().unwrap();
    let both = checkpoint(dir.path(), &[&TEXT[..], &MTP[..], &EAGLE[..]].concat());
    assert_eq!(p.live_parts(&both).unwrap(), set(&["self", "mtp", "eagle"]));
    assert_eq!(p.serving_parts(&both, None, None).unwrap(), set(&["mtp"]));
    assert_eq!(
        p.serving_parts(&both, None, Some("eagle")).unwrap(),
        set(&["eagle"])
    );
    let asked = ["mtp".to_string(), "eagle".to_string()];
    let why = format!(
        "{}",
        p.serving_parts(&both, Some(&asked), None).unwrap_err()
    );
    assert!(why.contains("served one at most"), "{why}");
    let why = format!(
        "{}",
        p.serving_parts(&both, None, Some("embed")).unwrap_err()
    );
    assert!(why.contains("no part of an `exclusive` group"), "{why}");
}

#[test]
fn a_group_and_a_shared_field_are_declared_as_they_must_be() {
    let refused = |from: &str, to: &str, says: &str| {
        let entry = ENTRY.replace(from, to);
        assert_ne!(entry, ENTRY, "{from}");
        let why = format!("{:#}", program(&entry).unwrap_err());
        assert!(why.contains(says), "{why}");
    };
    // A field two parts share, outside one group.
    refused(
        "exclusive = [[\"mtp\", \"eagle\", \"dflash\", \"self\"]]",
        "exclusive = [[\"mtp\", \"dflash\", \"self\"]]",
        "the parts `eagle` and `mtp` are both the field `mtp`",
    );
    // A path it is without, below its field.
    refused(
        "without = [\"norm\"]",
        "without = [\"gate\"]",
        "is no field below `mtp`",
    );
    // A group's parts, declared.
    refused(
        "[[\"mtp\", \"eagle\", \"dflash\", \"self\"]]",
        "[[\"self\", \"mtp\", \"eagle\", \"dflash\", \"medusa\"]]",
        "`medusa` is no part `parts` names",
    );
    // A part in one group at most.
    refused(
        "[[\"mtp\", \"eagle\", \"dflash\", \"self\"]]",
        "[[\"mtp\", \"eagle\", \"dflash\", \"self\"], [\"dflash\", \"mtp\"]]",
        "in one group at most",
    );
}
