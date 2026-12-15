//! Each entry of the smaller LLM families states the driver its turns run by
//! and the knobs its release's chat template calls for (each driver's
//! `tests/golden` holds it to those templates).

use serde_json::{Value, json};

#[test]
fn every_misc_llm_entry_states_its_driver() {
    let models = crate::equivalence::models();
    let source = poem::star::Source::dir(&models);
    let mut seen = 0;
    for file in std::fs::read_dir(&models).unwrap() {
        let name = file.unwrap().file_name().into_string().unwrap();
        let Some(entry) = name.strip_suffix(".poem") else {
            continue;
        };
        let (driver, args): (&str, Value) = match entry {
            // Older packages.
            "inkling" | "inkling2" => continue,
            e if e.starts_with("inkling2_") => ("inkling", json!({"format": "inkling2"})),
            e if e.starts_with("inkling_") => ("inkling", json!({"format": "inkling"})),
            _ => continue,
        };
        let program = poem::star::Program::open(&source, &name)
            .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"));
        assert_eq!(
            program.driver(),
            Some((driver.to_string(), args)),
            "`{entry}`"
        );
        seen += 1;
    }
    assert_eq!(seen, 7, "an entry is added or gone: say what drives it");
}
