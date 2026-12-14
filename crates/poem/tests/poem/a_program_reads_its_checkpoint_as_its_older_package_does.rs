//! A program's `checkpoints(b, s)` reads a checkpoint into the contract the
//! older package's `checkpoints(m)` map reads it into; a tensor it misses is
//! named; and its tokenizers' paths are recorded as the weights are read.

use poem::star::{Deploy, Knobs, Package, Program, Source};
use poem::{Dtype, Platform, Precision};

const OLD: &str = r#"
TEMPLATE = template("raw", stop = ["<eos>"])
TOKENIZER = tokenizer(markers = [["<eos>"]])

SPECS = [
    spec("m", template = TEMPLATE, tokenizer = TOKENIZER, hidden = 16, vocab = 64, layers = 2,
         schema = [schema(weights = dtype.bf16, kv = dtype.bf16)]),
]

def model(c, deploy):
    e = embed(c.vocab, c.hidden, deploy.weights[0])
    s = struct(
        embed = e,
        head = e.as_linear(),
        layers = [struct(q = linear(c.hidden, c.hidden, deploy.weights[0]), o = linear(c.hidden, c.hidden, deploy.weights[0])) for _ in range(c.layers)],
    )

    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        for l in s.layers:
            x = l.o(l.q(x))
        output("logits", s.head(x))

    return module(s, forward)

def checkpoints(m):
    return [
        checkpoint(
            "hf",
            map = [
                ("embed.weight", "embed"),
                ("layers.{l}.q.weight", "layers.{l}.q"),
                ("layers.{l}.o.weight", "layers.{l}.o"),
            ],
        ),
    ]
"#;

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
MODEL = model(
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

const CHECKPOINTS: &str = include_str!("../../../../models/lib/checkpoints.poem");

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
fn a_program_reads_the_contract_its_older_package_reads() {
    let dir = tempfile::tempdir().unwrap();
    let src = checkpoint(dir.path(), &ALL);
    let package = Package::new("old", &[("old.poem", OLD)]).unwrap_or_else(|e| panic!("{e:#}"));
    let deploy = Deploy {
        weights: vec![Precision::of(Dtype::Bf16)],
        kv: Dtype::Bf16,
        tp: 1,
        ep: 1,
        parts: Vec::new(),
        drafter: None,
        yarn: None,
        tap: None,
        layers: None,
        experts: None,
    };
    let old = package
        .import("m", &deploy, &src, Platform::Cuda)
        .unwrap_or_else(|e| panic!("{e:#}"));
    let new = program(ENTRY)
        .import(&src, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(format!("{old:?}"), format!("{new:?}"));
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
