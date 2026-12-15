//! A program's `checkpoints(b, s)` may list the formats its checkpoints come
//! in: each recognized by the tensors a checkpoint holds and read by its
//! `extra(b, s)`. The one format a checkpoint is reads it, as an older
//! package's format list does; a dimension the checkpoint disagrees on fails
//! on the extents its tensors are read at.

use std::collections::BTreeSet;

use poem::star::{Deploy, Knobs, Package, Program, Source};
use poem::{Dtype, Platform, Precision};

const CHECKPOINTS: &str = include_str!("../../../../models/lib/checkpoints.poem");

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    if s.vision != None:
        output("vision", s.vision(x))
    output("logits", s.head(x))

def read_hf(b, s):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    b.read(s.head, "lm_head.weight")
    read_weight(b, s.vision, "model.visual.proj.weight", part = "vision")

def read_mlx(b, s):
    read_weight(b, s.embed, "language_model.model.embed_tokens.weight")
    b.read(s.head, "language_model.lm_head.weight")
    read_weight(b, s.vision, "vision_tower.proj.weight", part = "vision")

def checkpoints(b, s):
    return [
        checkpoint("hf", recognizes = lambda ckpt: has("model.embed_tokens.weight"), extra = read_hf),
        checkpoint("mlx", recognizes = lambda ckpt: has("language_model.model.embed_tokens.weight"), extra = read_mlx),
    ]

MODEL = model(
    struct(embed = embed(64, 16), head = linear(16, 64), vision = linear(16, 16)),
    forward,
    checkpoints = checkpoints,
    parts = {"vision": "vision"},
)
"#;

const OLD: &str = r#"
TEMPLATE = template("raw", stop = ["<eos>"])
TOKENIZER = tokenizer(markers = [["<eos>"]])

load("//pie/codec.poem", read_weight = "weight")

SPECS = [
    spec("m", template = TEMPLATE, tokenizer = TOKENIZER, parts = ["vision"],
         schema = [schema(weights = dtype.bf16, kv = dtype.bf16)]),
]

def model(c, deploy):
    w = deploy.weights[0]
    s = struct(
        embed = embed(64, 16, w),
        head = linear(16, 64, w),
        vision = linear(16, 16, w) if "vision" in deploy.parts else None,
    )

    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        if s.vision != None:
            output("vision", s.vision(x))
        output("logits", s.head(x))

    return module(s, forward)

def checkpoints(m):
    def read(reads, m, trunk, head, vision):
        read_weight(reads, m.embed, trunk + "embed_tokens.weight")
        reads.read(m.head, head)
        if m.vision != None:
            read_weight(reads, m.vision, vision)
    return [
        checkpoint("hf", map = [], recognizes = lambda ckpt: has("model.embed_tokens.weight"),
                   extra = lambda reads, m: read(reads, m, "model.", "lm_head.weight", "model.visual.proj.weight")),
        checkpoint("mlx", map = [], recognizes = lambda ckpt: has("language_model.model.embed_tokens.weight"),
                   extra = lambda reads, m: read(reads, m, "language_model.model.", "language_model.lm_head.weight", "vision_tower.proj.weight")),
    ]
"#;

fn program(entry: &str) -> anyhow::Result<Program> {
    let source = Source::files([("m.poem", entry), ("lib/checkpoints.poem", CHECKPOINTS)])?;
    Program::open(&source, "m.poem")
}

fn checkpoint(dir: &std::path::Path, tensors: &[(&str, [u64; 2])]) -> ztensor::Source {
    let path = dir.join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    let mut tensors = tensors.to_vec();
    tensors.sort_unstable_by_key(|(name, _)| *name);
    for (name, shape) in tensors {
        let bytes = vec![0u8; (shape[0] * shape[1]) as usize * 2];
        writer
            .add(name, shape.to_vec(), ztensor::Leaf::BF16, &bytes)
            .unwrap();
    }
    writer.finish().unwrap();
    ztensor::Source::open(&path).unwrap()
}

const HF: [(&str, [u64; 2]); 3] = [
    ("model.embed_tokens.weight", [64, 16]),
    ("lm_head.weight", [64, 16]),
    ("model.visual.proj.weight", [16, 16]),
];
const MLX: [(&str, [u64; 2]); 3] = [
    ("language_model.model.embed_tokens.weight", [64, 16]),
    ("language_model.lm_head.weight", [64, 16]),
    ("vision_tower.proj.weight", [16, 16]),
];

fn old(parts: &[&str], src: &ztensor::Source) -> String {
    let package = Package::new("old", &[("old.poem", OLD)]).unwrap_or_else(|e| panic!("{e:#}"));
    let deploy = Deploy {
        weights: vec![Precision::of(Dtype::Bf16)],
        kv: Dtype::Bf16,
        tp: 1,
        ep: 1,
        parts: parts.iter().map(|p| (*p).to_string()).collect(),
        drafter: None,
        yarn: None,
        tap: None,
        layers: None,
        experts: None,
    };
    let contract = package
        .import("m", &deploy, src, Platform::Cuda)
        .unwrap_or_else(|e| panic!("{e:#}"));
    format!("{contract:?}")
}

fn serving(parts: &[&str]) -> Knobs {
    Knobs {
        parts: Some(
            parts
                .iter()
                .map(|p| (*p).to_string())
                .collect::<BTreeSet<_>>(),
        ),
        ..Knobs::default()
    }
}

#[test]
fn the_format_a_checkpoint_is_reads_it_as_the_older_package_does() {
    let p = program(ENTRY).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(p.parts().collect::<Vec<_>>(), ["vision"]);
    for tensors in [&HF[..], &MLX[..]] {
        let dir = tempfile::tempdir().unwrap();
        let src = checkpoint(dir.path(), tensors);
        let live = p.live_parts(&src).unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(live, BTreeSet::from(["vision".to_string()]));
        let new = p
            .import(&src, Platform::Cuda, &serving(&["vision"]))
            .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(format!("{new:?}"), old(&["vision"], &src));
    }
}

#[test]
fn a_format_s_part_is_probed_by_its_own_names() {
    let p = program(ENTRY).unwrap();
    // An mlx checkpoint with no tower: the part is cut, though the hf
    // format's tower is spelled otherwise.
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &MLX[..2]);
    assert!(p.live_parts(&src).unwrap().is_empty());
    let new = p
        .import(&src, Platform::Cuda, &serving(&[]))
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(format!("{new:?}"), old(&[], &src));
}

#[test]
fn a_format_that_reads_none_of_a_part_serves_without_it() {
    // The mlx format reads no tower at all: its checkpoints hold none.
    let p = program(&ENTRY.replace(
        "    read_weight(b, s.vision, \"vision_tower.proj.weight\", part = \"vision\")\n",
        "",
    ))
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &MLX);
    assert!(p.live_parts(&src).unwrap().is_empty());

    // A format reading a part the model does not declare is refused once a
    // checkpoint of it is probed.
    let p = program(&ENTRY.replace(
        "\"vision_tower.proj.weight\", part = \"vision\"",
        "\"vision_tower.proj.weight\", part = \"tower\"",
    ))
    .unwrap();
    let why = format!("{:#}", p.live_parts(&src).unwrap_err());
    assert!(
        why.contains("part `tower` is read but not declared"),
        "{why}"
    );
}

#[test]
fn a_checkpoint_two_formats_or_none_recognize_is_refused() {
    let p = program(ENTRY).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let both = checkpoint(dir.path(), &[&HF[..], &MLX[..]].concat());
    let why = format!(
        "{}",
        p.import(&both, Platform::Cuda, &serving(&["vision"]))
            .unwrap_err()
    );
    assert!(why.contains("hf and mlx all recognize"), "{why}");
    let why = format!("{:#}", p.live_parts(&both).unwrap_err());
    assert!(why.contains("hf and mlx all recognize"), "{why}");

    let dir = tempfile::tempdir().unwrap();
    let neither = checkpoint(dir.path(), &[("embed", [64, 16])]);
    let why = format!(
        "{}",
        p.import(&neither, Platform::Cuda, &serving(&[]))
            .unwrap_err()
    );
    assert!(why.contains("recognizes this checkpoint"), "{why}");
}

#[test]
fn a_dimension_the_checkpoint_disagrees_on_fails_on_its_extent() {
    let p = program(ENTRY).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let wide = checkpoint(
        dir.path(),
        &[
            ("model.embed_tokens.weight", [64, 32]),
            ("lm_head.weight", [64, 16]),
        ],
    );
    let why = format!(
        "{}",
        p.import(&wide, Platform::Cuda, &serving(&[])).unwrap_err()
    );
    assert!(
        why.contains("`embed` is declared [64, 16] and the checkpoint stores `model.embed_tokens.weight` as [64, 32]"),
        "{why}"
    );
}

#[test]
fn a_checkpoint_whose_configuration_disagrees_with_the_format_is_refused() {
    use ztensor::format::cbor::Value;
    let stating = |states: &str| {
        ENTRY.replace(
            "extra = read_hf)",
            &format!("extra = read_hf, states = {states})"),
        )
    };
    let p = program(&stating(r#"{"rope_theta": 1e6, "rope.theta": 1e6}"#)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let import = |config: Option<Value>| {
        let src = checkpoint(dir.path(), &HF);
        let src = match config {
            Some(config) => src.with_attribute("config", config),
            None => src,
        };
        p.import(&src, Platform::Cuda, &serving(&["vision"]))
            .map(|_| ())
            .map_err(|why| why.to_string())
    };
    let map = |key: &str, value| Value::Map(vec![(Value::Text(key.into()), value)]);
    assert_eq!(import(None), Ok(()), "no configuration");
    assert_eq!(import(Some(map("eps", Value::Uint(1)))), Ok(()), "silent");
    assert_eq!(
        import(Some(map("rope_theta", Value::Uint(1_000_000)))),
        Ok(())
    );
    for (config, key) in [
        (map("rope_theta", Value::Uint(5_000_000)), "`rope_theta`"),
        (map("rope", map("theta", Value::Float(5e6))), "`rope.theta`"),
    ] {
        let why = import(Some(config)).unwrap_err();
        assert!(
            why.contains(key) && why.contains("5000000") && why.contains("built for 1000000"),
            "{why}"
        );
    }

    // Refused when it is opened: its formats are probed then.
    for states in [r#"{"rope_theta": "theta"}"#, "{1: 1.0}", "[1.0]"] {
        let why = format!("{:#}", program(&stating(states)).unwrap_err());
        assert!(why.contains("format states"), "{why}");
    }
}

#[test]
fn a_program_reads_weights_in_its_body_or_lists_formats() {
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &HF);

    let both = ENTRY.replace(
        "def checkpoints(b, s):\n",
        "def checkpoints(b, s):\n    b.read(s.head, \"lm_head.weight\")\n",
    );
    let p = program(&both).unwrap();
    let why = format!(
        "{}",
        p.import(&src, Platform::Cuda, &serving(&["vision"]))
            .unwrap_err()
    );
    assert!(why.contains("in its body and lists formats"), "{why}");
}
