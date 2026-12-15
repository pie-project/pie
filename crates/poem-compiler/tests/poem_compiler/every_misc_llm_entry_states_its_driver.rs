//! Each entry of the smaller LLM families states the driver its turns run by
//! and the knobs its release's chat template calls for (each driver's
//! `tests/golden` holds it to those templates). A synthetic miniature, of no
//! tokenizer, states no driver.

use serde_json::{Value, json};

#[test]
fn every_misc_llm_entry_states_its_driver() {
    // What the chatml driver is held to its template with.
    let nanbeige: Value = serde_json::from_str(include_str!(
        "../../../../drivers/chatml/tests/golden/nanbeige/releases.json"
    ))
    .unwrap();
    let models = crate::equivalence::models();
    let source = poem::star::Source::dir(&models);
    let mut seen = 0;
    for file in std::fs::read_dir(&models).unwrap() {
        let name = file.unwrap().file_name().into_string().unwrap();
        let Some(entry) = name.strip_suffix(".poem") else {
            continue;
        };
        let invoke = |format: &str| Some(("invoke", json!({"format": format})));
        let want: Option<(&str, Value)> = match entry {
            // Older packages.
            "inkling" | "inkling2" | "dots3_note" | "ernie5" | "gigachat4" | "minicpm5"
            | "hunyuan4" | "ergo" | "infix" | "nanbeige4" => continue,
            "ernie55_flash_mini" | "gigachat4_mini" | "ergo_mini" | "infix_v1_mini" => None,
            e if e.starts_with("inkling2_") => Some(("inkling", json!({"format": "inkling2"}))),
            e if e.starts_with("inkling_") => Some(("inkling", json!({"format": "inkling"}))),
            e if e.starts_with("dots3_note_") => invoke("dots"),
            e if e.starts_with("ernie55_") => invoke("ernie"),
            e if e.starts_with("gigachat4_") => invoke("gigachat"),
            e if e.starts_with("minicpm5_") => invoke("minicpm"),
            e if e.starts_with("hy4_") => Some(("hunyuan", json!({}))),
            e if e.starts_with("ergo_") => Some(("ergo", json!({}))),
            // A base model.
            e if e.starts_with("infix_") => {
                Some(("turns", json!({"stop": "<｜end▁of▁sentence｜>"})))
            }
            e if e.starts_with("nanbeige43_") => {
                Some(("chatml", nanbeige[0]["driver_args"].clone()))
            }
            _ => continue,
        };
        let program = poem::star::Program::open(&source, &name)
            .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"));
        assert_eq!(
            program.driver(),
            want.map(|(driver, args)| (driver.to_string(), args)),
            "`{entry}`"
        );
        seen += 1;
    }
    assert_eq!(seen, 24, "an entry is added or gone: say what drives it");
}
