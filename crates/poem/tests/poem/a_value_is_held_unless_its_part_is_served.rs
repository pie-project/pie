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
