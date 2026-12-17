//! A value the state holds only without a part (`unless_part("audio",
//! ...)`): anywhere in the state, its value where the part is cut, `None`
//! where it is served, decided where the parts are cut; the contract then
//! expects its weights, or does not.

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def layer():
    return struct(mix = linear(16, 16), adapter = unless_part("audio", linear(16, 16)))

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    for l in s.layers:
        x = l.mix(x)
        if l.adapter != None:
            x = l.adapter(x)
    if s.audio != None:
        output("audio", s.audio(x))
    output("logits", s.head(x))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")
    for i, l in enumerate(s.layers):
        read_weight(b, l.mix, "layers.{}.mix.weight".format(i))
        if l.adapter != None:
            read_weight(b, l.adapter, "layers.{}.adapter.weight".format(i))
    read_weight(b, s.audio, "audio.weight", part = "audio")

def model():
    return program(
    struct(
        embed = embed(64, 16),
        head = linear(16, 64),
        layers = [layer(), layer()],
        audio = linear(16, 4),
    ),
    forward,
    checkpoints = checkpoints,
    parts = {"audio": "audio"},
)
"#;

const CHECKPOINTS: &str = include_str!("../../../../importers/lib/codec.poem");

fn program(entry: &str) -> anyhow::Result<Program> {
    let source = Source::files([("m.poem", entry), ("lib/checkpoints.poem", CHECKPOINTS)])?;
    Program::open(&source, "m.poem")
}

fn checkpoint(dir: &std::path::Path) -> ztensor::Source {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    let mut tensors = vec![
        ("audio.weight".to_string(), [4u64, 16]),
        ("embed.weight".to_string(), [64, 16]),
        ("head.weight".to_string(), [64, 16]),
    ];
    for i in 0..2 {
        tensors.push((format!("layers.{i}.adapter.weight"), [16, 16]));
        tensors.push((format!("layers.{i}.mix.weight"), [16, 16]));
    }
    tensors.sort_unstable();
    for (name, shape) in tensors {
        let bytes = vec![0u8; shape.iter().product::<u64>() as usize * 2];
        writer
            .add(&name, shape.to_vec(), ztensor::Leaf::BF16, &bytes)
            .unwrap();
    }
    writer.finish().unwrap();
    ztensor::Source::open(&path).unwrap()
}

fn serving(parts: &[&str]) -> Knobs {
    Knobs {
        parts: Some(parts.iter().map(|p| (*p).to_string()).collect()),
        ..Knobs::default()
    }
}

/// The names of the weights the trace serving `parts` declares.
fn params(p: &Program, parts: &[&str]) -> Vec<String> {
    let trace = p
        .trace("m", Platform::Cuda, &serving(parts))
        .unwrap_or_else(|e| panic!("{e:#}"));
    trace.params.iter().map(|w| w.name.clone()).collect()
}

/// The names of the tensors the contract serving `parts` expects.
fn expected(p: &Program, src: &ztensor::Source, parts: &[&str]) -> Vec<String> {
    let contract = p
        .import(src, Platform::Cuda, &serving(parts))
        .unwrap_or_else(|e| panic!("{e}"));
    contract.tensors.iter().map(|t| t.name.clone()).collect()
}

#[test]
fn the_value_is_held_where_its_part_is_cut_and_not_where_it_is_served() {
    let p = program(ENTRY).unwrap();
    let cut = params(&p, &[]);
    assert!(cut.iter().any(|n| n == "layers.1.adapter"), "{cut:?}");
    assert!(!cut.iter().any(|n| n == "audio"), "{cut:?}");
    let served = params(&p, &["audio"]);
    assert!(!served.iter().any(|n| n.contains("adapter")), "{served:?}");
    assert!(served.iter().any(|n| n == "audio"), "{served:?}");
}

#[test]
fn the_contract_expects_its_weights_only_where_its_part_is_cut() {
    let p = program(ENTRY).unwrap();
    let dir = std::env::temp_dir().join(format!("poem-unless-part-{}", std::process::id()));
    let src = checkpoint(&dir);
    let cut = expected(&p, &src, &[]);
    assert!(cut.iter().any(|n| n == "layers.0.adapter"), "{cut:?}");
    assert!(!cut.iter().any(|n| n == "audio"), "{cut:?}");
    let served = expected(&p, &src, &["audio"]);
    assert!(!served.iter().any(|n| n.contains("adapter")), "{served:?}");
    assert!(served.iter().any(|n| n == "audio"), "{served:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_unless_part_naming_an_undeclared_part_is_refused() {
    let stray = ENTRY.replace(r#"unless_part("audio","#, r#"unless_part("vision","#);
    let why = program(&stray).err().unwrap();
    assert!(
        format!("{why:#}").contains("names the part `vision`, which the model declares not"),
        "{why:#}"
    );
}

#[test]
fn a_part_below_a_field_decides_the_value_as_a_field_does() {
    // The part `audio` a path below a field: the adapter is decided by it
    // as by a part that is a field.
    let nested = ENTRY
        .replace(
            "audio = linear(16, 4),",
            "codec = struct(audio = linear(16, 4)),",
        )
        .replace("s.audio", "s.codec.audio")
        .replace(
            r#"parts = {"audio": "audio"}"#,
            r#"parts = {"audio": "codec.audio"}"#,
        );
    let p = program(&nested).unwrap_or_else(|e| panic!("{e:#}"));
    let cut = params(&p, &[]);
    assert!(cut.iter().any(|n| n == "layers.1.adapter"), "{cut:?}");
    assert!(!cut.iter().any(|n| n == "codec.audio"), "{cut:?}");
    let served = params(&p, &["audio"]);
    assert!(!served.iter().any(|n| n.contains("adapter")), "{served:?}");
    assert!(served.iter().any(|n| n == "codec.audio"), "{served:?}");
}

#[test]
fn a_part_below_a_value_held_unless_another_is_served_is_cut_there() {
    // The part `vision` a path through a value held only without `audio`:
    // a path of the state where `audio` is cut, gone with the value where
    // it is served.
    let through = ENTRY
        .replace(
            "        audio = linear(16, 4),\n",
            "        audio = linear(16, 4),\n        extra = unless_part(\"audio\", struct(tower = linear(16, 16))),\n",
        )
        .replace(
            r#"parts = {"audio": "audio"}"#,
            r#"parts = {"audio": "audio", "vision": "extra.tower"}"#,
        )
        .replace(
            "    if s.audio != None:\n",
            "    if s.extra != None and s.extra.tower != None:\n        x = s.extra.tower(x)\n    if s.audio != None:\n",
        );
    let p = program(&through).unwrap_or_else(|e| panic!("{e:#}"));
    let vision = params(&p, &["vision"]);
    assert!(vision.iter().any(|n| n == "extra.tower"), "{vision:?}");
    let neither = params(&p, &[]);
    assert!(
        !neither.iter().any(|n| n.starts_with("extra")),
        "{neither:?}"
    );
    let both = params(&p, &["audio", "vision"]);
    assert!(!both.iter().any(|n| n.starts_with("extra")), "{both:?}");
}
