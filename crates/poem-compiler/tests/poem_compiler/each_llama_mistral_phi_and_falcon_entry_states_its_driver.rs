//! Each Llama, Mistral, Phi and Falcon entry states the driver its turns run
//! by: a chat release the knobs its driver was tested with against that
//! release's own template (`drivers/<driver>/tests/golden/releases.json`),
//! a base release plain completions.

use std::path::Path;

use serde_json::{Value, json};

/// The driver and knobs `entry` states.
fn stated(entry: &str) -> (String, Value) {
    let source = poem::star::Source::dir(crate::equivalence::models());
    poem::star::Program::open(&source, &format!("{entry}.poem"))
        .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"))
        .driver()
        .unwrap_or_else(|| panic!("`{entry}` states no driver"))
}

/// The knobs `driver`'s goldens are recorded under for `release`.
fn tested(driver: &str, release: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../drivers/{driver}/tests/golden/releases.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let releases: Vec<Value> = serde_json::from_str(&text).unwrap();
    releases
        .iter()
        .find(|r| r["name"] == release)
        .unwrap_or_else(|| panic!("`{driver}` is tested against no `{release}`"))["driver_args"]
        .clone()
}

#[test]
fn a_chat_release_states_the_knobs_its_driver_is_tested_with() {
    for (entry, driver, release) in [
        ("llama2_7b_instruct", "inst", "llama2_7b_chat"),
        ("llama2_13b_instruct", "inst", "llama2_7b_chat"),
        ("llama2_70b_instruct", "inst", "llama2_7b_chat"),
        ("mistral_7b_v0p1_instruct", "inst", "mistral_7b_v0p1"),
        ("mistral_7b_v0p3_instruct", "inst", "mistral_7b_v0p3"),
        ("mixtral_8x7b_instruct", "inst", "mixtral_8x7b"),
        ("mixtral_8x22b", "inst", "mixtral_8x22b"),
        ("ministral_8b", "inst", "ministral_8b"),
        ("mistral_small_3p1_24b", "inst", "mistral_small_3p1_24b"),
        ("devstral_small_24b", "inst", "devstral_small_24b"),
        ("llama31_8b", "llama", "llama31_8b"),
        ("llama32_1b", "llama", "llama32_1b"),
        ("llama32_3b", "llama", "llama32_1b"),
        ("llama33_70b", "llama", "llama33_70b"),
        ("llama33_70b_mini_l4", "llama", "llama33_70b"),
        ("llama4_scout_17b_16e", "llama", "llama4_scout"),
        ("llama4_maverick_17b_128e", "llama", "llama4_maverick"),
        ("llama4_mini", "llama", "llama4_scout"),
        ("phi4_14b", "turns", "phi4"),
        ("phi4_mini_3p8b", "turns", "phi4_mini"),
        ("phi4_mini_sim", "turns", "phi4_mini"),
        ("falcon_7b_instruct", "turns", "falcon_7b_instruct"),
    ] {
        let want = (driver.to_string(), tested(driver, release));
        assert_eq!(stated(entry), want, "`{entry}`");
    }
    // A miniature opens on no system prompt of its own.
    assert_eq!(
        stated("mistral3_mini"),
        ("inst".into(), json!({"format": "v7"}))
    );
}

#[test]
fn a_base_release_states_completions_alone() {
    for (stop, entries) in [
        (
            "</s>",
            &[
                "llama1_7b",
                "llama1_13b",
                "llama1_30b",
                "llama1_65b",
                "llama1_mini",
                "llama2_7b",
                "llama2_13b",
                "llama2_70b",
                "llama2_mini",
                "mistral_7b_v0p1",
                "mistral_7b_v0p3",
                "mistral1_mini",
                "mixtral_8x7b",
                "mixtral_mini",
            ][..],
        ),
        (
            "<|endoftext|>",
            &[
                "falcon_7b",
                "falcon_40b",
                "falcon_11b",
                "falcon1_mini",
                "phi2_2p7b",
                "phi2_mini",
            ],
        ),
    ] {
        for entry in entries {
            let want = ("turns".to_string(), json!({ "stop": stop }));
            assert_eq!(stated(entry), want, "`{entry}`");
        }
    }
}
