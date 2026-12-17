//! A read laying a weight's stored planes out anew (block factors gathered a
//! row each) states the dtype it yields (`b.reads_leaf(w, names, yields =
//! ...)`): served as stored, the weight is held at it, not at what its
//! stored tensors spell; and where the weight is held at it, a read landing
//! another dtype's planes is refused.

use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Platform, Precision};

const ROWS: u64 = 256;
const COLS: u64 = 256;

/// The program, its `proj` read by `push(proj)`.
fn entry(push: &str) -> String {
    format!(
        r#"
def forward(s, inputs):
    output("logits", s.proj(s.embed(inputs.tokens())))

def read(b, s):
    if not b.reads_weights:
        b.reads_leaf(s.embed, "embed.weight")
    else:
        b.read(s.embed, "embed.weight")
    # The factors of 128-square tiles, gathered a row each.
    b.reads_leaf(s.proj, "proj.weight", yields = dtype.e4m3g128)
    if b.reads_weights:
        {push}

def checkpoints(b, s):
    return [checkpoint("hf", recognizes = lambda ckpt: has("proj.weight"), extra = read)]

def model():
    return program(
    struct(embed = embed(64, {COLS}, dtype.bf16), proj = linear({COLS}, {ROWS})),
    forward,
    checkpoints = checkpoints,
)
"#
    )
}

const LAID: &str = r#"rows = [r // 128 for r in range(256)]
        b.extend([
            tensor(s.proj.name, src("proj.weight"), encoding(dtype.e4m3)),
            tensor(scales_name(s.proj.name), src("proj.weight_scale_inv").gather(0, rows), encoding(dtype.f32), shape = [256, 2]),
        ])"#;

const WIDENED: &str = r#"b.push(tensor(s.proj.name, src("proj.weight").cast(encoding(dtype.bf16)), encoding(dtype.bf16)))"#;

fn program(push: &str) -> Program {
    let entry = entry(push);
    Program::open(
        &Source::files([("m.poem", entry.as_str())]).unwrap(),
        "m.poem",
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
}

/// A release's e4m3 plane beside the f32 factors of its 128-square tiles.
fn release(dir: &std::path::Path) -> ztensor::Source {
    let path = dir.join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    let planes = [
        ("embed.weight", vec![64, COLS], ztensor::Leaf::BF16, 2),
        ("proj.weight", vec![ROWS, COLS], ztensor::Leaf::E4M3, 1),
        (
            "proj.weight_scale_inv",
            vec![ROWS / 128, COLS / 128],
            ztensor::Leaf::F32,
            4,
        ),
    ];
    for (name, shape, leaf, width) in planes {
        let bytes = vec![0u8; (shape.iter().product::<u64>() * width) as usize];
        writer.add(name, shape, leaf, &bytes).unwrap();
    }
    writer.finish().unwrap();
    ztensor::Source::open(&path).unwrap()
}

#[test]
fn a_weight_served_as_stored_is_held_at_the_dtype_its_read_yields() {
    let dir = tempfile::tempdir().unwrap();
    let src = release(dir.path());
    let stored = program(LAID).stored_precisions(&src).unwrap();
    // Its stored tensors spell 128-square tiles; its read lays a row each.
    assert_eq!(stored["proj"].dtype, Dtype::E4m3g128);
    // The table states its dtype, and holds it whatever is stored.
    assert!(!stored.contains_key("embed"), "{stored:?}");
    let knobs = Knobs {
        precisions: stored,
        ..Knobs::default()
    };
    program(LAID)
        .import(&src, Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_read_landing_another_dtype_than_it_states_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let src = release(dir.path());
    let mut knobs = Knobs::default();
    knobs
        .precisions
        .insert("proj".to_string(), Precision::of(Dtype::E4m3g128));
    let why = program(WIDENED)
        .import(&src, Platform::Cuda, &knobs)
        .unwrap_err()
        .to_string();
    assert!(why.contains("E4m3g128") && why.contains("Bf16"), "{why}");
    // Held otherwise than it states, the read is the weight's own to lay.
    let mut knobs = Knobs::default();
    knobs
        .precisions
        .insert("proj".to_string(), Precision::of(Dtype::Bf16));
    program(WIDENED)
        .import(&src, Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// Noted under its tensor's stem, the weight would be told nothing and held
/// at the compute dtype, its stored planes read as another's.
#[test]
fn a_read_noted_under_a_stem_of_its_tensors_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let src = release(dir.path());
    let entry = entry(LAID).replace(
        r#"b.reads_leaf(s.proj, "proj.weight", yields = dtype.e4m3g128)"#,
        r#"b.reads_leaf(s.proj, "proj") if not b.reads_weights else None"#,
    );
    let program = Program::open(
        &Source::files([("m.poem", entry.as_str())]).unwrap(),
        "m.poem",
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let why = format!("{:#}", program.stored_precisions(&src).unwrap_err());
    assert!(
        why.contains("`proj`") && why.contains("proj.weight"),
        "{why}"
    );
}
