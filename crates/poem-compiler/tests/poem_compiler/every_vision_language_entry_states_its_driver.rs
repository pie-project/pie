//! Each entry of the vision-language families states the driver its turns
//! run by and the knobs its release's chat template calls for, with the
//! markers a still is framed by. A family whose stills are not yet read as
//! its release reads them states neither, so no picture is served wrong.

use poem::star::{Knobs, Media, Program, Source};
use serde_json::json;

#[test]
fn every_vision_language_entry_states_its_driver() {
    let paddle = json!({"open": "<|begin_of_sentence|>", "system": "{}\n", "user": "User: {}\n",
                        "assistant": "Assistant:\n{}</s>", "cue": "Assistant:\n",
                        "stop": "</s>", "pictures": "first"});
    let qwen3 = json!({"thinks": false, "tools": "json", "reasoning_effort": false,
                       "trims": false, "later_systems": false});
    let qwen25 = json!({"thinks": false, "tools": "none", "reasoning_effort": false,
                        "trims": false, "default_system": "You are a helpful assistant."});
    let models = crate::equivalence::models();
    let source = Source::dir(&models);
    let mut seen = 0;
    for file in std::fs::read_dir(&models).unwrap() {
        let name = file.unwrap().file_name().into_string().unwrap();
        let Some(entry) = name.strip_suffix(".poem") else {
            continue;
        };
        let of = |family: &str| {
            // The bare name is the older package.
            (entry.strip_prefix(family)).is_some_and(|size| size.starts_with('_'))
        };
        let want = if of("qwen3_vl") {
            Some(("chatml", qwen3.clone()))
        } else if of("qwen25_vl") {
            Some(("chatml", qwen25.clone()))
        } else if of("paddleocr_vl") {
            Some(("turns", paddle.clone()))
        } else if [
            "florence2",
            "granite_docling",
            "moondream2",
            "unlimited_ocr",
            "unlimited_svg",
            "smolvla",
            "pi0",
        ]
        .iter()
        .any(|family| of(family))
        {
            None
        } else {
            continue;
        };
        let program = Program::open(&source, &name).unwrap_or_else(|e| panic!("`{entry}`: {e:#}"));
        let marked = program.media(&Knobs::default()).values().any(|m| match m {
            Media::Image(image) => image.markers.is_some(),
        });
        assert_eq!(marked, want.is_some(), "`{entry}`'s markers");
        assert_eq!(
            program.driver(),
            want.map(|(driver, args)| (driver.to_string(), args)),
            "`{entry}`"
        );
        seen += 1;
    }
    assert_eq!(seen, 27, "an entry is added or gone: say what drives it");
}
