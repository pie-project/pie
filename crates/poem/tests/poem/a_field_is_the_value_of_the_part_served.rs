//! A field of the state one of several parts is, each part its own value
//! (`by_part({...})`): two variants of one drafter, each its own widths
//! under one name. Where a part is served the field is its value; the reads
//! name the part a checkpoint holds (`b.variant(field, part)`, by `has`).

use std::collections::BTreeSet;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def drafter(block):
    return struct(fc = linear(16, block), block = block)

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    if s.dflash != None:
        output("block", s.dflash.fc(x))
    output("logits", s.head(x))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")
    # The variant the checkpoint holds: DFlash2's head carries a conv.
    which = "dflash2" if has("aux.conv.weight") else "dflash"
    d = b.variant(s.dflash, which)
    read_weight(b, d.fc if d != None else None, "aux.fc.weight", part = which)
    if which == "dflash2":
        read_weight(b, d.fc if d != None else None, "aux.conv.weight", part = which)

def model():
    return program(
    struct(
        embed = embed(64, 16),
        head = linear(16, 64),
        dflash = by_part({"dflash": drafter(16), "dflash2": drafter(8)}),
    ),
    forward,
    checkpoints = checkpoints,
    parts = {"dflash": "dflash", "dflash2": "dflash"},
    exclusive = [["dflash", "dflash2"]],
)
"#;

const CHECKPOINTS: &str = include_str!("../../../../importers/lib/codec.poem");

fn program(entry: &str) -> anyhow::Result<Program> {
    let source = Source::files([("m.poem", entry), ("lib/checkpoints.poem", CHECKPOINTS)])?;
    Program::open(&source, "m.poem")
}

fn checkpoint(dir: &std::path::Path, tensors: &[(&str, [u64; 2])]) -> ztensor::Source {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    let mut tensors = tensors.to_vec();
    tensors.sort_unstable();
    for (name, shape) in tensors {
        let bytes = vec![0u8; shape.iter().product::<u64>() as usize * 2];
        writer
            .add(name, shape.to_vec(), ztensor::Leaf::BF16, &bytes)
            .unwrap();
    }
    writer.finish().unwrap();
    ztensor::Source::open(&path).unwrap()
}

const TEXT: [(&str, [u64; 2]); 2] = [("embed.weight", [64, 16]), ("head.weight", [64, 16])];

fn serving(parts: &[&str]) -> Knobs {
    Knobs {
        parts: Some(parts.iter().map(|p| (*p).to_string()).collect()),
        ..Knobs::default()
    }
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("poem-by-part-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The shape of the weight `name` the trace serving `parts` declares.
fn shape(p: &Program, parts: &[&str], name: &str) -> Vec<u64> {
    let trace = p
        .trace("m", Platform::Cuda, &serving(parts))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let param = trace
        .params
        .iter()
        .find(|w| w.name == name)
        .unwrap_or_else(|| panic!("no `{name}`"));
    param.shape.clone()
}

#[test]
fn each_variant_is_its_own_widths_under_one_name() {
    let p = program(ENTRY).unwrap();
    assert_eq!(shape(&p, &["dflash"], "dflash.fc"), [16, 16]);
    assert_eq!(shape(&p, &["dflash2"], "dflash.fc"), [8, 16]);
}

#[test]
fn a_checkpoint_serves_the_variant_it_holds() {
    let p = program(ENTRY).unwrap();
    let dir = scratch("live");
    let mut v1 = TEXT.to_vec();
    v1.push(("aux.fc.weight", [16, 16]));
    let one = checkpoint(&dir.join("one"), &v1);
    let set = |parts: &[&str]| {
        parts
            .iter()
            .map(|p| (*p).to_string())
            .collect::<BTreeSet<_>>()
    };
    assert_eq!(p.live_parts(&one).unwrap(), set(&["dflash"]));
    let mut v2 = TEXT.to_vec();
    v2.extend([("aux.fc.weight", [8, 16]), ("aux.conv.weight", [8, 16])]);
    let two = checkpoint(&dir.join("two"), &v2);
    assert_eq!(p.live_parts(&two).unwrap(), set(&["dflash2"]));
    p.import(&two, Platform::Cuda, &serving(&["dflash2"]))
        .unwrap_or_else(|e| panic!("{e}"));
    // The variant a checkpoint does not hold is not served from it.
    let why = p.serving_parts(&one, None, Some("dflash2")).unwrap_err();
    assert!(
        format!("{why}").contains("holds none of its weights"),
        "{why}"
    );
    assert_eq!(p.serving_parts(&one, None, None).unwrap(), set(&["dflash"]));
}

#[test]
fn reads_naming_both_variants_of_one_checkpoint_are_refused() {
    let entry = ENTRY.replace(
        r#"    if which == "dflash2":"#,
        r#"    read_weight(b, None, "aux.fc.weight", part = "dflash2" if which == "dflash" else "dflash")
    if which == "dflash2":"#,
    );
    let p = program(&entry).unwrap();
    let dir = scratch("both");
    let mut v1 = TEXT.to_vec();
    v1.push(("aux.fc.weight", [16, 16]));
    let why = p.live_parts(&checkpoint(&dir, &v1)).unwrap_err();
    assert!(format!("{why:#}").contains("holds both"), "{why:#}");
}

#[test]
fn a_by_part_holds_each_part_of_its_field_and_no_other() {
    let missing = ENTRY.replace(r#", "dflash2": drafter(8)"#, "");
    let why = program(&missing).err().unwrap();
    assert!(
        format!("{why:#}").contains("a `by_part` holds the value of each part"),
        "{why:#}"
    );
}

#[test]
fn a_by_part_below_a_field_is_refused() {
    let nested = ENTRY.replace(
        r#"dflash = by_part({"dflash": drafter(16), "dflash2": drafter(8)}),"#,
        r#"dflash = struct(inner = by_part({"dflash": drafter(16), "dflash2": drafter(8)})),"#,
    );
    let why = program(&nested).err().unwrap();
    assert!(format!("{why:#}").contains("not below one"), "{why:#}");
}

#[test]
fn a_weight_the_variants_put_in_two_groups_is_refused() {
    let grouped = ENTRY.replace(
        "def drafter(block):\n    return struct(fc = linear(16, block), block = block)",
        "def drafter(block):\n    return struct(fc = linear(16, block, group = \"a\" if block == 16 else \"b\"), block = block)",
    );
    let why = program(&grouped).err().unwrap();
    assert!(format!("{why:#}").contains("groups `a` and `b`"), "{why:#}");
}
