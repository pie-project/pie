//! An artifact whose weights hold two precisions is checked as a load serves
//! it: the deployment `served` composes of it is the one teacher-forced, not
//! one spelled again from its name, which spells a target of one dtype.
//!
//! Its own binary: it serves the process's one program.

#![cfg(feature = "cuda")]

use std::path::Path;

use checkpoint::file::write::Writer;
use checkpoint::layout::Records;
use poem_ir::Dtype;

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens()).cast(dtype.bf16)))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")

def model():
    return program(
    struct(embed = embed(64, 16), head = linear(16, 64)),
    forward,
    checkpoints = checkpoints,
)
"#;

fn arch(dir: &Path) -> runtime::arch::Arch {
    let lib = dir.join("lib");
    std::fs::create_dir_all(&lib).unwrap();
    std::fs::write(
        lib.join("checkpoints.poem"),
        include_str!("../../../importers/lib/codec.poem"),
    )
    .unwrap();
    let entry = dir.join("tiny_lm.poem");
    std::fs::write(&entry, ENTRY).unwrap();
    runtime::arch::Arch::new(entry.to_str().unwrap(), poem::Args::new())
}

/// A canonical artifact of `tiny_lm`: its embedding f32, its head bf16.
fn artifact(path: &Path) {
    let mut writer =
        Writer::create_serving(path, &Default::default(), Records::canonical()).unwrap();
    for (id, (name, shape, dtype)) in [
        ("embed", vec![64, 16], Dtype::F32),
        ("head", vec![64, 16], Dtype::Bf16),
    ]
    .into_iter()
    .enumerate()
    {
        let decl = checkpoint::types::TensorDecl {
            id: checkpoint::types::TensorId(id as u32),
            name: name.to_string(),
            shape: shape.clone(),
            encoding: checkpoint::types::Encoding::Raw(dtype),
            alignment: 256,
            visibility: checkpoint::types::Visibility::Public,
        };
        let bytes =
            shape.iter().product::<i64>() as usize * if dtype == Dtype::F32 { 4 } else { 2 };
        writer.add_tensor(&decl, &vec![0u8; bytes]).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn a_mixed_precision_artifact_is_checked_as_it_is_served() {
    let home = tempfile::tempdir().unwrap();
    let arch = arch(home.path());
    let path = home.path().join("tiny_lm.cuda.zt");
    artifact(&path);
    let served = tune::served(&path, &arch, "cuda").unwrap_or_else(|why| panic!("{why}"));
    assert_eq!(served.deploy.weights.len(), 2, "{}", served.deploy);
    let steps = tune::teacher_forced_logits(
        &path,
        &served,
        &[1, 2, 3],
        1,
        1,
        0,
        engine::Allowance::WHOLE,
        None,
        false,
        None,
    )
    .unwrap_or_else(|why| panic!("{why}"));
    assert_eq!(steps.len(), 3);
    assert!(
        steps
            .iter()
            .all(|s| s.vocab_size == 64 && s.top1_logit.is_finite())
    );
}
