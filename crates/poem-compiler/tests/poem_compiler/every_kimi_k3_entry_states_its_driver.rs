//! Each Kimi-K3 entry states its driver, and the knobs its release's goldens
//! are recorded under (the driver's `releases.json`): a deployment is served
//! the prompt its release's encoder writes. A fixture of no release states no
//! driver.

use serde_json::Value;

/// The `driver_args` the kimi driver holds `release`'s goldens to.
fn golden(release: &str) -> Value {
    let path = crate::equivalence::models().join("../drivers/kimi/tests/golden/releases.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let rows: Vec<Value> = serde_json::from_str(&text).unwrap();
    let row = rows.iter().find(|r| r["name"] == release);
    row.unwrap_or_else(|| panic!("no `{release}`"))["driver_args"].clone()
}

#[test]
fn every_kimi_k3_entry_states_its_driver() {
    let source = poem::star::Source::dir(crate::equivalence::models());
    for (entry, release) in [
        ("kimi_k3_2p8t", Some("kimi_k3")),
        ("kimi_k3_l4", Some("kimi_k3")),
        ("kimi_k3_mini", Some("kimi_k3")),
        ("kimi_k31_pro", Some("kimi_k31_pro")),
        ("kimi_k31_pro_mini", Some("kimi_k31_pro")),
        ("kimi_k3_fixture", None),
        ("kimi_k3_tiny", None),
    ] {
        let program = poem::star::Program::open(&source, &format!("{entry}.poem"))
            .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"));
        assert_eq!(
            program
                .driver()
                .map(|(driver, args)| (driver.to_string(), args)),
            release.map(|release| ("kimi".to_string(), golden(release))),
            "`{entry}`"
        );
    }
}
