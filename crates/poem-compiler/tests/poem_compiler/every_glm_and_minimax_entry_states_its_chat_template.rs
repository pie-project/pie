//! Each GLM and MiniMax entry states its driver, and the knobs its release's
//! goldens are recorded under (the driver's `releases.json`): a deployment is
//! served the prompt its release's template writes. An entry whose release's
//! template was not read states no driver.

use serde_json::Value;

/// The `driver_args` the driver `driver` holds `release`'s goldens to.
fn golden(driver: &str, release: &str) -> Value {
    let path = crate::equivalence::models()
        .join(format!("../drivers/{driver}/tests/golden/releases.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let rows: Vec<Value> = serde_json::from_str(&text).unwrap();
    let row = rows.iter().find(|r| r["name"] == release);
    row.unwrap_or_else(|| panic!("no `{release}`"))["driver_args"].clone()
}

#[test]
fn every_glm_and_minimax_entry_states_its_chat_template() {
    let source = poem::star::Source::dir(crate::equivalence::models());
    for (entry, stated) in [
        ("glm45", Some(("glm", "glm_4p5"))),
        ("glm45_air", Some(("glm", "glm_4p5_air"))),
        ("glm45_air_mini", Some(("glm", "glm_4p5_air"))),
        ("glm46", Some(("glm", "glm_4p6"))),
        ("glm47", Some(("glm", "glm_4p7"))),
        ("glm47_mini", Some(("glm", "glm_4p7"))),
        ("glm53", Some(("glm", "glm_5p3"))),
        ("glm53_mini", Some(("glm", "glm_5p3"))),
        ("glm53_flash", Some(("glm", "glm_5p3_flash"))),
        ("glm53_flash_mini", Some(("glm", "glm_5p3_flash"))),
        ("glm5_a12b", None),
        ("minimax_m25", Some(("minimax", "minimax_m2p5"))),
        ("minimax_m25_mini", Some(("minimax", "minimax_m2p5"))),
        ("minimax_m27", Some(("minimax", "minimax_m2p7"))),
        ("minimax_m3_lm", Some(("minimax", "minimax_m3"))),
        ("minimax_m3_mini", Some(("minimax", "minimax_m3"))),
        ("minimax_m31_flash", Some(("minimax", "minimax_m3p1_flash"))),
        (
            "minimax_m31_flash_mini",
            Some(("minimax", "minimax_m3p1_flash")),
        ),
    ] {
        let program = poem::star::Program::open(&source, &format!("{entry}.poem"))
            .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"));
        let is = program.driver();
        assert_eq!(
            is.map(|(driver, args)| (driver.to_string(), args)),
            stated.map(|(driver, release)| (driver.to_string(), golden(driver, release))),
            "`{entry}`"
        );
    }
}
