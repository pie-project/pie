//! Each Gemma entry states its driver, and the knobs its release's goldens are
//! recorded under (the driver's `releases.json`): a deployment is served the
//! prompt its release's template writes. DiffusionGemma, which the gemma
//! driver does not serve, states no driver.

use serde_json::Value;

/// The `driver_args` the gemma driver holds `release`'s goldens to.
fn golden(release: &str) -> Value {
    let path = crate::equivalence::models().join("../drivers/gemma/tests/golden/releases.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let rows: Vec<Value> = serde_json::from_str(&text).unwrap();
    let row = rows.iter().find(|r| r["name"] == release);
    row.unwrap_or_else(|| panic!("no `{release}`"))["driver_args"].clone()
}

#[test]
fn every_gemma_entry_states_its_chat_template() {
    let source = poem::star::Source::dir(crate::equivalence::models());
    for (entry, release) in [
        ("gemma2_2b", Some("gemma2_2b")),
        ("gemma2_9b", Some("gemma2_9b")),
        ("gemma2_27b", Some("gemma2_27b")),
        ("gemma2_mini", Some("gemma2_2b")),
        ("gemma3_1b", Some("gemma3_1b")),
        ("gemma3_4b", Some("gemma3_4b")),
        ("gemma3_12b", Some("gemma3_12b")),
        ("gemma3_27b", Some("gemma3_27b")),
        ("gemma3_mini", Some("gemma3_4b")),
        ("gemma4_e2b", Some("gemma4_e2b")),
        ("gemma4_sim", Some("gemma4_e2b")),
        ("gemma4_e4b", Some("gemma4_e4b")),
        ("gemma4_e4b_mini_l1", Some("gemma4_e4b")),
        ("gemma4_e4b_mini_l6", Some("gemma4_e4b")),
        ("gemma4_e4b_mini_l24", Some("gemma4_e4b")),
        ("gemma4_e4b_mini_l30", Some("gemma4_e4b")),
        ("gemma4_e4b_mini_l36", Some("gemma4_e4b")),
        ("gemma4_12b", Some("gemma4_12b")),
        ("gemma4_26b_a4b", Some("gemma4_26b_a4b")),
        ("gemma4_26b_a4b_mini_e64", Some("gemma4_26b_a4b")),
        ("gemma4_31b", Some("gemma4_31b")),
        ("gemma4_31b_mini_l30", Some("gemma4_31b")),
        ("gemma4_diffusion_26b_a4b", None),
    ] {
        let program = poem::star::Program::open(&source, &format!("{entry}.poem"))
            .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"));
        assert_eq!(
            program
                .driver()
                .map(|(driver, args)| (driver.to_string(), args)),
            release.map(|release| ("gemma".to_string(), golden(release))),
            "`{entry}`"
        );
    }
}
