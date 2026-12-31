//! A program traces as its knobs state: the graph a program writing the
//! same sizes and dtypes out records, its kv at the knob's dtype, else the
//! model's own, else f32 where it is asked for f32, else bf16.

use poem::star::{Knobs, Program, Source};
use poem::{Arg, Args, Dtype, Platform};

/// The family's model with its dtypes written out: `{w}` its weights',
/// `{kv}` its kv's.
const OLD: &str = r#"
e = embed(64, 16, dtype.{w})
s = struct(
    embed = e,
    head = e.as_linear(),
    layers = [struct(q = linear(16, 16, dtype.{w}), kv = state([tokens, 2, 1, 16], dtype.{kv})) for _ in range(2)],
)

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    for l in s.layers:
        q = l.q(x)
        k, v = l.kv.append(q, q)
        x = ops.attention(q, k, v, 16, 0.25)
    output("logits", s.head(x))

def model():
    return program(s, forward, kv = dtype.{kv})
"#;

const FAMILY: &str = r#"
def tiny(vocab, hidden, layers, kv = None):
    e = embed(vocab, hidden)
    s = struct(
        embed = e,
        head = e.as_linear(),
        layers = [struct(q = linear(hidden, hidden), kv = state([tokens, 2, 1, hidden])) for _ in range(layers)],
    )

    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        for l in s.layers:
            q = l.q(x)
            k, v = l.kv.append(q, q)
            x = ops.attention(q, k, v, hidden, 0.25)
        output("logits", s.head(x))

    return program(s, forward, kv = kv)
"#;

fn program(entry: &str) -> Program {
    let source = Source::files([("lib/tiny.poem", FAMILY), ("m.poem", entry)]).unwrap();
    Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"))
}

fn old(kv: Dtype) -> poem::Trace {
    let word = |d: Dtype| match d {
        Dtype::Bf16 => "bf16",
        Dtype::E4m3 => "e4m3",
        other => panic!("no word for {other:?} here"),
    };
    let source = OLD.replace("{w}", "bf16").replace("{kv}", word(kv));
    let source = Source::files([("old.poem", source.as_str())]).unwrap();
    Program::open(&source, "old.poem")
        .and_then(|p| p.trace("m", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"))
}

const ENTRY: &str = "load(\"./lib/tiny.poem\", \"tiny\")\n\ndef model():\n    return tiny(vocab = 64, hidden = 16, layers = 2)\n";

#[test]
fn its_kv_is_the_knob_s_then_the_model_s_then_bf16() {
    let e4m3 = Knobs {
        kv: Some(Dtype::E4m3),
        ..Knobs::default()
    };
    let p = program(ENTRY);
    assert_eq!(p.kv(), None);
    let source = Source::files([("lib/tiny.poem", FAMILY), ("m.poem", ENTRY)]).unwrap();
    let args = Args::new().with("dtype", Arg::Str("f32".into()));
    let asked = Program::open_with_args(&source, "m.poem", &args).unwrap();
    assert_eq!(asked.kv(), Some(Dtype::F32));
    let knobbed = p.trace("m", Platform::Cuda, &e4m3).unwrap();
    assert_eq!(
        poem_ir::canon::difference(&old(Dtype::E4m3), &knobbed),
        None
    );
    assert!(poem_ir::canon::difference(&old(Dtype::Bf16), &knobbed).is_some());

    let preferring = program(
        "load(\"./lib/tiny.poem\", \"tiny\")\n\ndef model():\n    return tiny(vocab = 64, hidden = 16, layers = 2, kv = dtype.e4m3)\n",
    );
    assert_eq!(preferring.kv(), Some(Dtype::E4m3));
    let own = preferring
        .trace("m", Platform::Cuda, &Knobs::default())
        .unwrap();
    assert_eq!(poem_ir::canon::difference(&old(Dtype::E4m3), &own), None);
    let overridden = preferring
        .trace(
            "m",
            Platform::Cuda,
            &Knobs {
                kv: Some(Dtype::Bf16),
                ..Knobs::default()
            },
        )
        .unwrap();
    assert_eq!(
        poem_ir::canon::difference(&old(Dtype::Bf16), &overridden),
        None
    );
}

#[test]
fn every_model_with_a_kv_is_asked_its_dtype() {
    let open = |text: &str, word: &str| {
        let source = Source::files([("m.poem", text)]).unwrap();
        let args = poem::Args::new().with("kv_dtype", poem::Arg::Str(word.into()));
        Program::open_with_args(&source, "m.poem", &args)
    };
    let kept = r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    s.kv.append(x, x)
    o = ops.attn.paged(x, inputs.kv_ends(s.kv), s.kv, None, 16, 1.0)
    output("logits", s.head(o))

def model():
    return program(struct(embed = embed(64, 16), slab = state([4, 16]), kv = state([tokens, 2, 1, 16]), head = linear(16, 64)), forward)
"#;
    assert_eq!(open(kept, "e4m3").unwrap().kv(), Some(Dtype::E4m3));
    assert!(open(kept, "e4m4").is_err());
    let none = kept.replace("state([tokens, 2, 1, 16])", "None");
    let why = format!("{:#}", open(&none, "e4m3").unwrap_err());
    assert!(why.contains("keeps no kv"), "{why}");
}

#[test]
fn a_part_read_and_not_served_is_refused_by_its_name() {
    let p = program(
        r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    output("logits", s.head(x))
    output("drafts", s.draft(x))

def model():
    return program(
        struct(embed = embed(32, 16), head = linear(16, 32), draft = linear(16, 32)),
        forward,
        parts = {"mtp": "draft"},
    )
"#,
    );
    let without = Knobs {
        parts: Some(std::collections::BTreeSet::new()),
        ..Knobs::default()
    };
    p.trace("m", Platform::Cuda, &Knobs::default()).unwrap();
    let why = p.trace("m", Platform::Cuda, &without).unwrap_err();
    assert!(
        format!("{why:#}").contains("reads its part `mtp`, which is not served"),
        "{why:#}"
    );
}
