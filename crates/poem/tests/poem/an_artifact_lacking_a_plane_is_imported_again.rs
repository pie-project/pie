//! An artifact holds each weight its program reads under the weight's own
//! name; one lacking a plane its program reads is refused by that plane's
//! name, asking for a new import. One whose NVFP4 weight states no scale
//! for its activations, served where they are quantized, is refused as what
//! no new import of the same release gives it.

use checkpoint::types::{TensorDecl, TensorId};
use poem::import::{encoding, grouped};
use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Lowering, Platform, Weight};

fn refusal(entry: &str, write: impl FnOnce(&std::path::Path)) -> String {
    let source = Source::files([("m.poem", entry)]).unwrap();
    let p = Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.zt");
    write(&path);
    let src = ztensor::Source::open(&path).unwrap();
    p.import_own(
        &src,
        Platform::Cuda,
        &Knobs::default(),
        &Lowering::default(),
        &[],
        1,
    )
    .unwrap_err()
    .to_string()
}

#[test]
fn a_plane_the_artifact_lacks_is_named_and_asks_for_an_import() {
    let entry = r#"
def model():
    return program(
    struct(head = linear(16, 64), scale = weight([16], dtype.f32)),
    lambda s, inputs: output("logits", s.head(inputs.tokens())),
)
"#;
    let why = refusal(entry, |path| {
        let mut writer = ztensor::Writer::create(path).unwrap();
        writer
            .add("head", vec![64, 16], ztensor::Leaf::BF16, &[0; 2048])
            .unwrap();
        writer.finish().unwrap();
    });
    assert_eq!(
        why,
        "this artifact holds no plane `scale`, which this program reads: import its \
         release again"
    );
}

#[test]
fn an_nvfp4_weight_stating_no_input_scale_where_its_activations_are_quantized_asks_for_none() {
    let entry = r#"
def model():
    return program(
    struct(head = linear(16, 64), w = weight([4, 64], dtype.nvfp4a4)),
    lambda s, inputs: output("logits", s.head(inputs.tokens())),
)
"#;
    let why = refusal(entry, |path| {
        let mut writer =
            checkpoint::file::write::Writer::create(path, &Default::default()).unwrap();
        writer
            .group("w", ["w", "w.scales", "w.global_scales"].map(String::from))
            .unwrap();
        let mut add = |name: &str, shape: &[i64], encoding, bytes: &[u8]| {
            let decl = TensorDecl {
                id: TensorId(0),
                name: name.to_string(),
                shape: shape.to_vec(),
                encoding,
                alignment: 1,
                visibility: Default::default(),
            };
            writer.add_tensor(&decl, bytes).unwrap();
        };
        add("head", &[64, 16], encoding(Dtype::Bf16), &[0; 2048]);
        let codes = grouped(&Weight::sym("w", [4, 64], Dtype::Nvfp4));
        add("w", &[4, 64], codes, &[0x21; 128]);
        add("w.scales", &[4, 4], encoding(Dtype::E4m3), &[0x38; 16]);
        let gains: Vec<u8> = (0..4).flat_map(|_| 0.5f32.to_le_bytes()).collect();
        add("w.global_scales", &[4], encoding(Dtype::F32), &gains);
        writer.finish().unwrap();
    });
    assert!(
        why.contains("holds no `w.input_scales`")
            && why.contains("quantizes those activations")
            && why.contains("a release that states their scales")
            && !why.contains("import its release again"),
        "{why}"
    );
}
