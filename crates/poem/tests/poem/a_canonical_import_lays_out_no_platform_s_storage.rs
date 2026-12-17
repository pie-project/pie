//! A canonical import stores each weight as the program declares it, by the
//! path of its field: placed for no platform, tiled nowhere, whatever a
//! platform's lowering would lay out. A program imported to affine 4-bit
//! codes is read so whether a lowering tiles its projection or not.

use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Lowering, Platform};

const CHECKPOINTS: &str = include_str!("../../../../models/lib/checkpoints.poem");
const CODEC: &str = include_str!("../../../../models/lib/codec.poem");

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

def checkpoints(b, s):
    b.read(s.embed, "model.embed_tokens.weight")
    read_weight(b, s.head, "lm_head.weight")

MODEL = model(struct(embed = embed(64, 128), head = linear(128, 64)), forward, checkpoints = checkpoints)
"#;

fn release(dir: &std::path::Path) -> ztensor::Source {
    let path = dir.join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    for (name, shape) in [
        ("lm_head.weight", [64u64, 128]),
        ("model.embed_tokens.weight", [64, 128]),
    ] {
        let bytes = vec![0u8; (shape[0] * shape[1]) as usize * 2];
        writer
            .add(name, shape.to_vec(), ztensor::Leaf::BF16, &bytes)
            .unwrap();
    }
    writer.finish().unwrap();
    ztensor::Source::open(&path).unwrap()
}

#[test]
fn a_canonical_import_tiles_no_projection_a_lowering_tiles() {
    let source = Source::files([
        ("m.poem", ENTRY),
        ("lib/checkpoints.poem", CHECKPOINTS),
        ("lib/codec.poem", CODEC),
    ])
    .unwrap();
    let program = Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"));
    let dir = tempfile::tempdir().unwrap();
    let src = release(dir.path());
    let knobs = Knobs {
        weights: Some(Dtype::U4g64),
        ..Knobs::default()
    };
    let canonical = program
        .import_canonical(&src, &knobs, None)
        .unwrap_or_else(|e| panic!("{e:#}"));
    let head = canonical
        .tensors
        .iter()
        .find(|t| t.name.starts_with("head"))
        .unwrap_or_else(|| panic!("no head among {:?}", canonical.tensors))
        .name
        .clone();
    let tiling = Lowering {
        tiled: vec![head],
        ..Lowering::default()
    };
    let cuda = program
        .import_lowered(&src, Platform::Cuda, &knobs, &tiling)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_ne!(
        format!("{cuda:?}"),
        format!("{canonical:?}"),
        "CUDA's lowering tiles the head"
    );
    // A platform that places nothing, under no lowering, reads as the
    // canonical import does.
    let metal = program
        .import_lowered(&src, Platform::Metal, &knobs, &Lowering::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(format!("{metal:?}"), format!("{canonical:?}"));
}

const STATED: &str = r#"
def forward(s, inputs):
    output("logits", s.head(s.route(inputs.tokens())))

def checkpoints(b, s):
    b.read(s.head, "lm_head.weight")

MODEL = model(
    struct(
        route = embed(2, 2, dtype.bf16, values = [1.0, 0.0, 0.0, 1.0]),
        head = linear(2, 2),
    ),
    forward,
    checkpoints = checkpoints,
)
"#;

#[test]
fn a_weight_whose_values_the_program_states_is_declared_once_when_read_as_stored() {
    let source = Source::files([("m.poem", STATED)]).unwrap();
    let program = Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    for name in ["head", "route"] {
        writer
            .add(name, vec![2, 2], ztensor::Leaf::BF16, &[0u8; 8])
            .unwrap();
    }
    writer.finish().unwrap();
    let src = ztensor::Source::open(&path).unwrap();
    let own = program
        .import_own(
            &src,
            Platform::Cuda,
            &Knobs::default(),
            &Lowering::default(),
            1,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
    let mut names: Vec<&str> = own.tensors.iter().map(|t| t.name.as_str()).collect();
    names.sort_unstable();
    let declared = names.len();
    names.dedup();
    assert_eq!(
        names.len(),
        declared,
        "a tensor declared twice: {:?}",
        own.tensors
    );
    assert!(
        names.contains(&"route"),
        "the stated weight is declared: {names:?}"
    );
}
