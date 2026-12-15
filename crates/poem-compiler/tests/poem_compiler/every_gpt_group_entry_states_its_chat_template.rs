//! Each GPT-group entry states its driver, and the knobs its release's
//! goldens are recorded under (the driver's `releases.json`): a deployment is
//! served the prompt its release's template writes.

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

fn states(entry: &str, driver: &str, args: &Value) {
    let source = poem::star::Source::dir(crate::equivalence::models());
    let program = poem::star::Program::open(&source, &format!("{entry}.poem"))
        .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"));
    let (stated, knobs) = program
        .driver()
        .unwrap_or_else(|| panic!("`{entry}` states none"));
    assert_eq!((stated.as_str(), &knobs), (driver, args), "`{entry}`");
}

#[test]
fn every_gpt_oss_entry_states_its_chat_template() {
    for (entry, release) in [
        ("gpt_oss_20b", "gpt_oss_20b"),
        ("gpt_oss_20b_mini", "gpt_oss_20b"),
        ("gpt_oss_120b", "gpt_oss_120b"),
        ("gpt_oss_120b_mini_e64", "gpt_oss_120b"),
    ] {
        states(entry, "harmony", &golden("harmony", release));
    }
}

#[test]
fn every_nemotron_entry_states_its_chat_template() {
    for (entry, release) in [
        ("nemotron_h_super", "nemotron3_super"),
        ("nemotron_h_super_mini", "nemotron3_super"),
        ("nemotron_h_ultra", "nemotron3_ultra"),
        ("nemotron_h_ultra_mini", "nemotron3_ultra"),
        ("nemotron_h_nano", "nemotron3_nano"),
        ("nemotron_h_nano_mini", "nemotron3_nano"),
        ("nemotron_h_nano_4b", "nemotron3_nano_4b"),
        ("nemotron_h_nano_4b_mini", "nemotron3_nano_4b"),
    ] {
        states(entry, "nemotron", &golden("nemotron", release));
    }
}

#[test]
fn every_lfm_entry_states_its_chat_template() {
    for (entry, release) in [
        ("lfm2_moe_8b_a1b", "lfm2_8b"),
        ("lfm2_moe_24b_a2b", "lfm2p5_24b"),
        ("lfm2_moe_24b_a2b_mini", "lfm2p5_24b"),
        ("lfm3_1p7b", "lfm3_1p7b"),
        ("lfm3_1p7b_mini", "lfm3_1p7b"),
    ] {
        states(entry, "lfm", &golden("lfm", release));
    }
}

#[test]
fn every_mimo_entry_states_its_chat_template() {
    for (entry, release) in [
        ("mimo2_flash", "mimo_v26_flash_rl"),
        ("mimo2_flash_l6", "mimo_v26_flash_rl"),
        ("mimo2_flash_mini", "mimo_v26_flash_rl"),
        ("mimo2_pro", "mimo_v26_pro_rl"),
        ("mimo2_pro_mini", "mimo_v26_pro_rl"),
    ] {
        states(entry, "mimo", &golden("mimo", release));
    }
}

/// Base models: no chat template, so completions alone.
#[test]
fn every_gpt2_and_gpt_neox_entry_states_that_it_has_no_chat_template() {
    for entry in [
        "gpt2_large",
        "gpt2_medium",
        "gpt2_mini",
        "gpt2_small",
        "gpt2_xl",
        "gpt_neox_20b",
        "gpt_neox_mini",
        "gpt_neox_pythia_12b",
        "gpt_neox_pythia_1b",
        "gpt_neox_pythia_2p8b",
        "gpt_neox_pythia_410m",
        "gpt_neox_pythia_6p9b",
        "gpt_neox_pythia_70m",
    ] {
        states(
            entry,
            "turns",
            &serde_json::json!({"stop": "<|endoftext|>"}),
        );
    }
}
