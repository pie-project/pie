//! Each Qwen 3.5-family entry states the chatml driver and the knobs of its
//! family's chat template (`model(..., driver_args = ...)`), as the older
//! package's templates were: Qwen 3.5's and 3.6's XML tools and a cue
//! opening `<think>`; interleaved thinking (Ornith 1.5, Qwen3.8-Max) keeps
//! each turn's thinking; Qwen3.8 27B's adds XML tools and a reasoning-effort
//! instruction; Qwen3-Next's opens no thinking block.

use serde_json::json;

#[test]
fn every_qwen35_entry_states_its_chat_template() {
    let qwen35 = json!({"preserve_thinking": false, "xml_tools": true, "reasoning_effort": false, "think_cue": true});
    let interleaved = json!({"preserve_thinking": true, "xml_tools": false, "reasoning_effort": false, "think_cue": true});
    let qwen38 = json!({"preserve_thinking": true, "xml_tools": true, "reasoning_effort": true, "think_cue": true});
    let next = json!({"preserve_thinking": false, "xml_tools": false, "reasoning_effort": false, "think_cue": false});
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let source = poem::star::Source::dir(&models);
    for (entry, knobs) in [
        ("qwen35_tiny", &qwen35),
        ("qwen35_d0p8b", &qwen35),
        ("qwen35_d2b", &qwen35),
        ("qwen35_d3b", &qwen35),
        ("qwen35_d4b", &qwen35),
        ("qwen35_d9b", &qwen35),
        ("qwen35_a3b", &qwen35),
        ("qwen35_122b_a10b", &qwen35),
        ("qwen35_122b_a10b_mini", &qwen35),
        ("qwen35_397b_a17b", &qwen35),
        ("qwen36_27b", &qwen35),
        ("qwen36_27b_mini", &qwen35),
        ("qwen36_35b_a3b", &qwen35),
        ("qwen36_35b_a3b_mini", &qwen35),
        ("qwen36_35b_a3b_mini64", &qwen35),
        ("ornith15_397b", &interleaved),
        ("ornith15_397b_mini", &interleaved),
        ("qwen38_max", &interleaved),
        ("qwen38_max_mini", &interleaved),
        ("qwen38_27b", &qwen38),
        ("qwen38_27b_mini", &qwen38),
        ("qwen3_next_80b_a3b", &next),
        ("qwen3_next_80b_a3b_mini", &next),
    ] {
        let program = poem::star::Program::open(&source, &format!("{entry}.poem"))
            .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"));
        let (driver, args) = program
            .driver()
            .unwrap_or_else(|| panic!("`{entry}` states no driver"));
        assert_eq!(driver, "chatml", "`{entry}`");
        assert_eq!(&args, knobs, "`{entry}`");
    }
}
