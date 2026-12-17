use std::collections::BTreeMap;

use checkpoint::file::emit::{self, Object};
use checkpoint::layout::Records;
use poem_compiler::catalog::repository;

const MODEL: &str = "qwen35(size=d0p8b)-bf16-kv-bf16";

#[test]
fn an_artifact_serves_by_its_entry_and_a_raw_checkpoint_by_its_import() {
    let dir = std::env::temp_dir().join(format!("pie_contract_for_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let trace = poem_compiler::catalog::deployment(MODEL)
        .expect(MODEL)
        .trace(poem::Platform::Cerebras);

    let artifact = dir.join("artifact.zt");
    let norm = [0u8; 64];
    let objects = [Object::leaf("norm", vec![64], ztensor::Leaf::U8, &norm)];
    emit::write(
        &artifact,
        &Records::canonical().with_source("tiny.poem", &Default::default(), "digest"),
        &BTreeMap::new(),
        4096,
        &objects,
        |_, _, _| Ok(()),
    )
    .unwrap();
    let why = repository().contract_for(&trace, &artifact).unwrap_err();
    assert!(why.contains("program entry it was imported for"), "{why}");

    let raw = dir.join("raw.zt");
    let writer = ztensor::Writer::create(&raw).unwrap();
    writer.finish().unwrap();
    // A raw checkpoint is no artifact: the catalog maps it by an import
    // contract, which a program's target finds none of among the packages.
    let why = repository().contract_for(&trace, &raw).unwrap_err();
    assert!(!why.contains("program entry it was imported for"), "{why}");
    assert!(why.contains("cannot be mapped onto its params"), "{why}");
    let _ = std::fs::remove_dir_all(&dir);
}
