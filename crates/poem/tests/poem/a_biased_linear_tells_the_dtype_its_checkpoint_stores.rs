//! A program serving a checkpoint as it is stored tells each weight's
//! precision from the tensors it reads (`Program::stored_precisions`): a
//! biased `linear`'s weight, held at `<path>.w`, as an unbiased one's. One
//! stored wider than the compute dtype is not told: the load reads it over.

use poem::star::{Program, Source};
use poem::{Dtype, Precision};

const ENTRY: &str = r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    output("logits", s.head(s.proj(x)))

def read(b, s):
    b.read(s.embed, "embed.weight")
    b.read(s.proj.w, "proj.weight")
    b.read(s.proj.bias, "proj.bias")
    b.read(s.head, "head.weight")

def model():
    return program(
    struct(
        embed = embed(64, 16),
        proj = linear(16, 16, bias = True),
        head = linear(16, 64),
    ),
    forward,
    checkpoints = lambda b, s: [checkpoint("hf", recognizes = lambda ckpt: has("embed.weight"), extra = read)],
)
"#;

fn checkpoint(dir: &std::path::Path, leaf: ztensor::Leaf, bytes: u64) -> ztensor::Source {
    let path = dir.join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    let mut tensors = vec![
        ("embed.weight", vec![64, 16]),
        ("head.weight", vec![64, 16]),
        ("proj.bias", vec![16]),
        ("proj.weight", vec![16, 16]),
    ];
    tensors.sort_unstable_by_key(|(name, _)| *name);
    for (name, shape) in tensors {
        let held: u64 = shape.iter().product();
        let data = vec![0u8; (held * bytes) as usize];
        writer.add(name, shape, leaf, &data).unwrap();
    }
    writer.finish().unwrap();
    ztensor::Source::open(&path).unwrap()
}

#[test]
fn a_biased_linear_s_weight_is_told_as_an_unbiased_one_s() {
    let program = Program::open(&Source::files([("m.poem", ENTRY)]).unwrap(), "m.poem").unwrap();
    for (leaf, bytes, told) in [
        (ztensor::Leaf::BF16, 2, Some(Precision::of(Dtype::Bf16))),
        (ztensor::Leaf::F32, 4, None),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let held = program
            .stored_precisions(&checkpoint(dir.path(), leaf, bytes))
            .unwrap();
        for name in ["embed", "head", "proj.w"] {
            assert_eq!(held.get(name), told.as_ref(), "{name}: {held:?}");
        }
        // Its bias states its dtype (the compute's): held so, whatever is stored.
        assert!(!held.contains_key("proj.bias"), "{held:?}");
    }
}
