//! Each DeepSeek-V3, R1 and V3.2 entry states the deepseek driver and how its
//! release's prompt ends: V3's opens no thinking block, R1's opens one, and
//! V3.2's follows the request, its tool syntax one the driver does not write.
//! A synthetic miniature, of no tokenizer, states no driver.

use serde_json::json;

#[test]
fn every_deepseek3_entry_states_its_chat_template() {
    let source = poem::star::Source::dir(crate::equivalence::models());
    for (entry, knobs) in [
        (
            "deepseek_v3",
            Some(json!({"think_cue": "none", "tools": "v3"})),
        ),
        (
            "deepseek_r1",
            Some(json!({"think_cue": "open", "tools": "v3"})),
        ),
        (
            "deepseek_v3p2",
            Some(json!({"think_cue": "switch", "think_default": true, "tools": "none"})),
        ),
        ("deepseek_v3_mini", None),
        ("deepseek_v3p2_mini", None),
    ] {
        let program = poem::star::Program::open(&source, &format!("{entry}.poem"))
            .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"));
        let stated = program.driver();
        assert_eq!(
            stated.map(|(driver, args)| (driver.to_string(), args)),
            knobs.map(|k| ("deepseek".to_string(), k)),
            "`{entry}`"
        );
    }
}
