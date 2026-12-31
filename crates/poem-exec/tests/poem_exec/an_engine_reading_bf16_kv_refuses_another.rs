//! An engine whose attention reads bf16 kv rows alone refuses a program told
//! to keep its kv otherwise, naming the cache and the argument that says so,
//! and loads the same program told nothing.

use poem_compiler::catalog::deployment;
use poem_ir::Platform;

#[test]
fn an_engine_reading_bf16_kv_refuses_another() {
    let refused = |name: &str| {
        let deployment = deployment(name).expect("the catalog holds it");
        engine::load::refuse_packed_kv("metal", &deployment.trace(Platform::Metal)).err()
    };
    for family in [
        "qwen3(size=0p6b)-bf16",
        "deepseek4(size=v4_flash,layers=3)-bf16",
    ] {
        let why = refused(&format!("{family}-kv-e4m3")).expect("an e4m3 kv is refused");
        let why = why.to_string();
        assert!(why.contains(".kv`") && why.contains("`kv_dtype`"), "{why}");
        assert!(refused(&format!("{family}-kv-bf16")).is_none(), "{family}");
    }
}
