//! A part may be a path below a field of the state (`parts = {"vision":
//! "vlm.tower"}`): cut and probed like a field of the state, its params
//! named by where it is, a path the state has not refused, and two parts
//! one within the other refused but in one `exclusive` group.

use std::collections::BTreeSet;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    x = s.vlm.embed(inputs.tokens())
    if s.vlm.tower != None:
        x = s.vlm.tower.proj(x)
    output("logits", s.vlm.head(x))

def checkpoints(b, s):
    read_weight(b, s.vlm.embed, "embed.weight")
    read_weight(b, s.vlm.head, "head.weight")
    if s.vlm.tower != None:
        read_weight(b, s.vlm.tower.proj, "tower.proj.weight", part = "vision")

def model():
    return program(
    struct(
        vlm = struct(
            embed = embed(64, 16),
            head = linear(16, 64),
            tower = struct(proj = linear(16, 16)),
        ),
    ),
    forward,
    checkpoints = checkpoints,
    parts = {"vision": "vlm.tower"},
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
fn a_part_below_a_field_is_served_and_cut_where_it_is() {
    let p = program(ENTRY).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(p.parts().collect::<Vec<_>>(), ["vision"]);
    let served = params(&p, &["vision"]);
    assert!(served.contains(&"vlm.tower.proj".to_string()), "{served:?}");
    let cut = params(&p, &[]);
    assert!(!cut.iter().any(|n| n.starts_with("vlm.tower")), "{cut:?}");
    assert!(cut.contains(&"vlm.embed".to_string()), "{cut:?}");
    assert!(cut.contains(&"vlm.head".to_string()), "{cut:?}");
}

#[test]
fn a_part_below_a_field_is_probed_like_a_field() {
    let p = program(ENTRY).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &[&TEXT[..], &["tower.proj.weight"]].concat());
    assert_eq!(
        p.live_parts(&src).unwrap(),
        BTreeSet::from(["vision".to_string()])
    );
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &TEXT);
    assert!(p.live_parts(&src).unwrap().is_empty());
}

#[test]
fn a_part_is_a_path_the_state_has() {
    for stray in ["vlm.towers", "vlm.tower.lens", "vlm..tower", "vlm."] {
        let entry = ENTRY.replace("\"vlm.tower\"}", &format!("{stray:?}}}"));
        let why = format!("{:#}", program(&entry).unwrap_err());
        assert!(why.contains(stray), "{stray}: {why}");
    }
}

#[test]
fn parts_one_within_the_other_are_one_exclusive_group_s() {
    let within = ENTRY.replace(
        "parts = {\"vision\": \"vlm.tower\"}",
        "parts = {\"vision\": \"vlm.tower\", \"whole\": \"vlm\"}",
    );
    let why = format!("{:#}", program(&within).unwrap_err());
    assert!(
        why.contains("the one within the other") && why.contains("`vlm.tower`"),
        "{why}"
    );
    let exclusive = within.replace(
        "    parts = {",
        "    exclusive = [[\"vision\", \"whole\"]],\n    parts = {",
    );
    let p = program(&exclusive).unwrap_or_else(|e| panic!("{e:#}"));
    // Serving the part within leaves the field around it whole.
    let served = params(&p, &["vision"]);
    assert!(served.contains(&"vlm.tower.proj".to_string()), "{served:?}");
    assert!(served.contains(&"vlm.embed".to_string()), "{served:?}");
}
