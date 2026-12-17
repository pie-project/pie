use poem_compiler::catalog::contract_for;

const MODEL: &str = "qwen35(size=d0p8b)-bf16-kv-bf16";

#[test]
fn a_checkpoint_is_mapped_by_its_target_s_import() {
    let dir = std::env::temp_dir().join(format!("pie_contract_for_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let trace = poem_compiler::catalog::deployment(MODEL)
        .expect(MODEL)
        .trace(poem::Platform::Cerebras);

    let raw = dir.join("raw.zt");
    let writer = ztensor::Writer::create(&raw).unwrap();
    writer.finish().unwrap();
    // The catalog maps a checkpoint by its program target's import
    // contract, which an empty one does not fit.
    let why = contract_for(&trace, &raw).unwrap_err();
    assert!(why.contains("does not fit"), "{why}");
    let _ = std::fs::remove_dir_all(&dir);
}
