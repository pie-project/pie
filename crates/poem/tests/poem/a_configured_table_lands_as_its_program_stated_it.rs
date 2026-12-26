//! A latent's per-channel statistics a release states in its configuration
//! are read at import (`importers/lib/configured.poem`): each plane formed of
//! them lands bit for bit as a program stating the same numbers itself lays
//! it, and a table that is absent, of another length, not finite, or a
//! deviation not past 0 is refused by its path.

use checkpoint::contract::{Expr, ModelContract, TensorContract};
use checkpoint::types::{DType, Encoding};
use poem::Platform;
use poem::star::{Knobs, Program, Source};
use ztensor::format::cbor::Value;

const CODEC: &str = include_str!("../../../../importers/lib/codec.poem");
const CONFIGURED: &str = include_str!("../../../../importers/lib/configured.poem");
const STAGED: &str = include_str!("../../../../importers/lib/staged.poem");

/// The program stating the planes of `MEAN` and `STD` itself.
const STATED: &str = r#"
def model():
    return program(
    struct(
        head = linear(16, 64),
        bias = weight([N], values = [f32(-mu / sd) for mu, sd in zip(MEAN, STD)]),
        scale = weight([N], dtype.bf16, values = [f32(sd) for sd in STD]),
        rstd = weight([N], dtype.f32, values = [f32(1.0 / sd) for sd in STD]),
    ),
    lambda s, inputs: output("logits", s.head(inputs.tokens())),
    checkpoints = lambda b, s: [checkpoint("hf", recognizes = lambda ckpt: has("lm_head.weight"), extra = lambda b, s: b.read(s.head, "lm_head.weight"))],
)
"#;

/// The program reading them of its release's configuration.
const CONFIGURED_ENTRY: &str = r#"
load("./lib/configured.poem", "configured_number", "configured_numbers", "read_configured")
load("./lib/staged.poem", "reads")

def read(b, s):
    b.read(s.head, "lm_head.weight")
    r = reads(b)
    configured_number("vae.scaling_factor", 0.476986)
    mean = configured_numbers("vae.latents_mean", N)
    std = configured_numbers("vae.latents_std", N, past_zero = True)
    read_configured(r, s.bias, [-mu / sd for mu, sd in zip(mean, std)])
    read_configured(r, s.scale, std)
    read_configured(r, s.rstd, [1.0 / sd for sd in std])

def model():
    return program(
    struct(
        head = linear(16, 64),
        bias = weight([N]),
        scale = weight([N], dtype.bf16),
        rstd = weight([N], dtype.f32),
    ),
    lambda s, inputs: output("logits", s.head(inputs.tokens())),
    checkpoints = lambda b, s: [checkpoint("hf", recognizes = lambda ckpt: has("lm_head.weight"), extra = read)],
)
"#;

const N: usize = 24;
const PLANES: [&str; 3] = ["bias", "scale", "rstd"];

/// `N` means and deviations of a seeded walk, each at all of f64's digits.
fn seeded() -> (Vec<f64>, Vec<f64>) {
    let mut state: u64 = 0x5eed_f57a;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mean = (0..N).map(|_| 4.0 * next() - 2.0).collect();
    let std = (0..N).map(|_| 0.3 + 3.0 * next()).collect();
    (mean, std)
}

fn spelled(values: &[f64]) -> String {
    let each: Vec<String> = values.iter().map(|v| format!("{v:?}")).collect();
    format!("[{}]", each.join(", "))
}

fn program(entry: &str, mean: &[f64], std: &[f64]) -> anyhow::Result<Program> {
    let entry = format!(
        "N = {N}\nMEAN = {}\nSTD = {}\n{entry}",
        spelled(mean),
        spelled(std)
    );
    let source = Source::files([
        ("m.poem", entry.as_str()),
        ("lib/codec.poem", CODEC),
        ("lib/configured.poem", CONFIGURED),
        ("lib/staged.poem", STAGED),
    ])?;
    Program::open(&source, "m.poem")
}

fn floats(values: &[f64]) -> Value {
    Value::Array(values.iter().map(|v| Value::Float(*v)).collect())
}

fn vae(entries: Vec<(&str, Value)>) -> Value {
    let vae = Value::Map(
        entries
            .into_iter()
            .map(|(k, v)| (Value::Text(k.into()), v))
            .collect(),
    );
    Value::Map(vec![(Value::Text("vae".into()), vae)])
}

/// A release in `dir` of the one tensor the programs read of it, its
/// configuration `config`.
fn release(dir: &std::path::Path, config: Value) -> ztensor::Source {
    let path = dir.join("model.zt");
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
    ztensor::Source::open(&path)
        .unwrap()
        .with_attribute("config", config)
}

fn import(p: &Program, config: Value) -> Result<ModelContract, String> {
    let dir = tempfile::tempdir().unwrap();
    let src = release(dir.path(), config);
    p.import(&src, Platform::Cuda, &Knobs::default())
        .map_err(|why| format!("{why:#}"))
}

/// The plane `name` of the contract `c`.
fn plane<'c>(c: &'c ModelContract, name: &str) -> &'c TensorContract {
    (c.tensors.iter().find(|t| t.name == name)).unwrap_or_else(|| panic!("{name} lands"))
}

fn stating(mean: Value, std: Value, scale: Value) -> Value {
    vae(vec![
        ("latents_mean", mean),
        ("latents_std", std),
        ("scaling_factor", scale),
    ])
}

#[test]
fn a_configured_table_lands_bit_for_bit_as_its_program_stated_it() {
    let (mean, std) = seeded();
    let stated = program(STATED, &mean, &std).unwrap_or_else(|e| panic!("{e:#}"));
    let configured = program(CONFIGURED_ENTRY, &[], &[]).unwrap_or_else(|e| panic!("{e:#}"));
    let config = stating(floats(&mean), floats(&std), Value::Float(0.476986));
    let stated = import(&stated, config.clone()).unwrap();
    let configured = import(&configured, config).unwrap();
    for name in PLANES {
        let (stated, configured) = (plane(&stated, name), plane(&configured, name));
        assert_eq!(stated.expr, configured.expr, "{name}");
        assert_eq!(stated.encoding, configured.encoding, "{name}");
    }
}

/// An artifact the stated form's import wrote holds each plane under the
/// name and shape the configured form reads it by, its bits the ones the
/// configured form's own import lays: it serves on as it is.
#[test]
fn an_artifact_of_the_stated_form_serves_the_configured_one_bit_for_bit() {
    let (mean, std) = seeded();
    let config = stating(floats(&mean), floats(&std), Value::Float(0.476986));
    let dir = tempfile::tempdir().unwrap();
    let src = release(dir.path(), config);
    let old = program(STATED, &mean, &std).unwrap_or_else(|e| panic!("{e:#}"));
    let new = program(CONFIGURED_ENTRY, &[], &[]).unwrap_or_else(|e| panic!("{e:#}"));
    let wrote = old
        .import_canonical(&src, &Knobs::default(), None, &poem::Lowering::default())
        .unwrap();
    let laid = new
        .import_canonical(&src, &Knobs::default(), None, &poem::Lowering::default())
        .unwrap();

    // The artifact the stated form wrote: its head, and each plane the bytes
    // its contract carries.
    let path = dir.path().join("old.zt");
    let mut planes = vec![("head", vec![64, 16], ztensor::Leaf::BF16, vec![0; 2048])];
    for name in PLANES {
        let t = plane(&wrote, name);
        let Expr::Const { bytes, .. } = &t.expr else {
            panic!("{name} is stated: {:?}", t.expr)
        };
        assert_eq!(t.shape, Some(vec![N as i64]), "{name}");
        assert_eq!(&t.expr, &plane(&laid, name).expr, "{name}");
        let leaf = match t.encoding {
            Encoding::Raw(DType::F32) => ztensor::Leaf::F32,
            Encoding::Raw(DType::Bf16) => ztensor::Leaf::BF16,
            ref other => panic!("{name} is stated at {other:?}"),
        };
        planes.push((name, vec![N as u64], leaf, bytes.clone()));
    }
    planes.sort_by_key(|(name, ..)| *name);
    let mut writer = ztensor::Writer::create(&path).unwrap();
    for (name, shape, leaf, bytes) in planes {
        writer.add(name, shape, leaf, &bytes).unwrap();
    }
    writer.finish().unwrap();
    let artifact = ztensor::Source::open(&path).unwrap();
    let serves = new
        .import_own(
            &artifact,
            Platform::Cuda,
            &Knobs::default(),
            &poem::Lowering::default(),
            &[],
            1,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
    for name in PLANES {
        let t = plane(&serves, name);
        assert_eq!(t.expr, Expr::Src(name.to_string()), "{name}");
        assert_eq!(t.encoding, plane(&laid, name).encoding, "{name}");
    }
}

#[test]
fn a_table_not_the_one_read_is_refused_by_its_path() {
    let (mean, std) = seeded();
    let p = program(CONFIGURED_ENTRY, &[], &[]).unwrap();
    let scale = || Value::Float(0.476986);
    let with = |at: usize, v: f64| {
        let mut std = std.clone();
        std[at] = v;
        floats(&std)
    };
    let short = floats(&mean[..N - 1]);
    let texted = {
        let Value::Array(mut items) = floats(&mean) else {
            unreachable!()
        };
        items[3] = Value::Text("0.5".into());
        Value::Array(items)
    };
    for (config, path, found) in [
        (
            vae(vec![
                ("latents_std", floats(&std)),
                ("scaling_factor", scale()),
            ]),
            "`vae.latents_mean`",
            "as nothing",
        ),
        (
            stating(short, floats(&std), scale()),
            "`vae.latents_mean`",
            "as [",
        ),
        (
            stating(texted, floats(&std), scale()),
            "`vae.latents_mean`",
            "\"0.5\"",
        ),
        (
            stating(floats(&mean), with(5, f64::INFINITY), scale()),
            "`vae.latents_std`",
            "as [",
        ),
        (
            stating(floats(&mean), with(5, f64::NAN), scale()),
            "`vae.latents_std`",
            "as [",
        ),
        (
            stating(floats(&mean), with(7, 0.0), scale()),
            "`vae.latents_std`",
            "as [",
        ),
        (
            stating(floats(&mean), with(7, -1.0), scale()),
            "`vae.latents_std`",
            "as [",
        ),
    ] {
        let why = import(&p, config).unwrap_err();
        assert!(why.contains(path) && why.contains(found), "{why}");
        assert!(
            why.contains(&format!("reads {N} finite numbers there")),
            "{why}"
        );
        if path.contains("std") {
            assert!(why.contains("each past 0"), "{why}");
        }
    }
}

#[test]
fn a_scale_absent_or_another_is_refused_by_its_path() {
    let (mean, std) = seeded();
    let p = program(CONFIGURED_ENTRY, &[], &[]).unwrap();
    for (config, found) in [
        (
            vae(vec![
                ("latents_mean", floats(&mean)),
                ("latents_std", floats(&std)),
            ]),
            "as nothing",
        ),
        (
            stating(floats(&mean), floats(&std), Value::Float(0.18215)),
            "as 0.18215",
        ),
        (
            stating(floats(&mean), floats(&std), Value::Text("0.476986".into())),
            "as \"0.476986\"",
        ),
    ] {
        let why = import(&p, config).unwrap_err();
        assert!(
            why.contains("`vae.scaling_factor`")
                && why.contains(found)
                && why.contains("built for 0.476986"),
            "{why}"
        );
    }
}
