//! A format reads what its checkpoint's configuration states with
//! `config_value(path)`: the value at the dotted path, into a pipeline's
//! components by their prefix, or `None` where it states nothing there.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use ztensor::format::cbor::Value;

const ENTRY: &str = r#"
def read_hf(b, s):
    b.read(s.head, "lm_head.weight")
    found = [config_value(path) for path in ["vae.latents_mean", "vae.kind", "vae.absent", "absent.x", "tracks"]]
    fail("found %s" % found)

def model():
    return program(
    struct(head = linear(16, 64)),
    lambda s, inputs: output("logits", s.head(inputs.tokens())),
    checkpoints = lambda b, s: [checkpoint("hf", recognizes = lambda ckpt: has("lm_head.weight"), extra = read_hf)],
)
"#;

fn import(config: Option<Value>) -> String {
    let source = Source::files([("m.poem", ENTRY)]).unwrap();
    let p = Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    writer
        .add(
            "lm_head.weight",
            vec![64, 16],
            ztensor::Leaf::BF16,
            &[0; 2048],
        )
        .unwrap();
    writer.finish().unwrap();
    let src = ztensor::Source::open(&path).unwrap();
    let src = match config {
        Some(config) => src.with_attribute("config", config),
        None => src,
    };
    let why = p
        .import(&src, Platform::Cuda, &Knobs::default())
        .unwrap_err();
    format!("{why:#}")
}

fn map(entries: Vec<(&str, Value)>) -> Value {
    Value::Map(
        entries
            .into_iter()
            .map(|(k, v)| (Value::Text(k.into()), v))
            .collect(),
    )
}

#[test]
fn a_value_stated_is_read_and_one_not_stated_is_none() {
    let config = map(vec![
        (
            "vae",
            map(vec![
                (
                    "latents_mean",
                    Value::Array(vec![Value::Float(0.5), Value::Nint(2), Value::Uint(3)]),
                ),
                ("kind", Value::Text("kl".into())),
            ]),
        ),
        ("tracks", Value::Uint(2)),
    ]);
    let why = import(Some(config));
    assert!(
        why.contains(r#"found [[0.5, -3, 3], "kl", None, None, 2]"#),
        "{why}"
    );
    let why = import(None);
    assert!(
        why.contains("found [None, None, None, None, None]"),
        "{why}"
    );
}

#[test]
fn a_table_where_a_value_is_read_is_refused_by_its_path() {
    let config = map(vec![("vae", map(vec![("latents_mean", map(vec![]))]))]);
    let why = import(Some(config));
    assert!(
        why.contains("the configuration's `vae.latents_mean` is no value read here"),
        "{why}"
    );
}
