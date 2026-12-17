//! A program's `checkpoints(b, s)` reads each tensor a checkpoint holds into
//! its contract; a tensor it misses is named; and its tokenizers' paths are
//! recorded as the weights are read.

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    for l in s.layers:
        x = l.o(l.q(x))
    output("logits", s.head(x))

def checkpoints(b, s):
    b.read_tokenizer(s.tok, ["tokenizer.json"])
    read_weight(b, s.embed, "embed.weight")
    for i, l in enumerate(s.layers):
        read_weight(b, l.q, "layers.{}.q.weight".format(i))
        read_weight(b, l.o, "layers.{}.o.weight".format(i))

e = embed(64, 16)
def model():
    return program(
    struct(
        tok = tokenizer.byte_bpe(vocab = 64),
        embed = e,
        head = e.as_linear(),
        layers = [struct(q = linear(16, 16), o = linear(16, 16)) for _ in range(2)],
    ),
    forward,
    checkpoints = checkpoints,
)
"#;

const CHECKPOINTS: &str = include_str!("../../../../importers/lib/codec.poem");

fn program(entry: &str) -> Program {
    let source = Source::files([("m.poem", entry), ("lib/checkpoints.poem", CHECKPOINTS)]).unwrap();
    Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"))
}

/// A bf16 checkpoint holding `names` at the toy's shapes.
fn checkpoint(dir: &std::path::Path, names: &[&str]) -> ztensor::Source {
    let path = dir.join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    let mut names = names.to_vec();
    names.sort_unstable();
    for name in &names {
        let shape = if *name == "embed.weight" {
            vec![64, 16]
        } else {
            vec![16, 16]
        };
        let bytes = vec![0u8; shape.iter().product::<u64>() as usize * 2];
        writer
            .add(*name, shape, ztensor::Leaf::BF16, &bytes)
            .unwrap();
    }
    writer.finish().unwrap();
    ztensor::Source::open(&path).unwrap()
}

const ALL: [&str; 5] = [
    "embed.weight",
    "layers.0.q.weight",
    "layers.0.o.weight",
    "layers.1.q.weight",
    "layers.1.o.weight",
];

#[test]
fn a_program_reads_each_tensor_its_checkpoint_holds() {
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &ALL);
    let contract = program(ENTRY)
        .import(&src, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    let said = format!("{contract:?}");
    for name in ALL {
        assert!(said.contains(name), "{name} is read: {said}");
    }
}

#[test]
fn a_tensor_the_checkpoint_misses_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &ALL[..3]);
    let why = program(ENTRY)
        .import(&src, Platform::Cuda, &Knobs::default())
        .expect_err("a tensor is missing");
    assert!(format!("{why}").contains("layers.1.q.weight"), "{why}");
}

#[test]
fn naming_its_tokenizers_reads_no_weight() {
    // `open` runs `checkpoints(b, s)` for the tokenizers' paths, no
    // checkpoint at hand: the weight reads wait for an import.
    let p = program(ENTRY);
    assert_eq!(p.tokenizers()["tok"].1, ["tokenizer.json"]);
}
