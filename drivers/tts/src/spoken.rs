//! A text as it is spoken: its numbers, dates, money, units and the like
//! written out in words, as the release of a model that reads them so does
//! first. `zonos.wasm` alone holds what writes them.

use std::collections::BTreeMap;

use inferlet::Result;
use serde::Deserialize;
use serde_json::Value;

/// What the model's meta states of it (`text.spoken`): the languages a request
/// may name, each by the grammar that writes it, and the one of a request that
/// names none.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Spoken {
    pub language: String,
    pub languages: BTreeMap<String, String>,
}

/// What `meta` states, none where its release reads a text as it is written.
///
/// # Errors
///
/// It does not read, or this driver writes nothing out.
pub fn stated(meta: &Value) -> Result<Option<Spoken>> {
    let Some(spoken) = meta.pointer("/text/spoken") else {
        return Ok(None);
    };
    if !cfg!(feature = "spoken") {
        return Err(
            "this model reads its text written out as it is spoken, which this driver \
                    does not do: name `zonos.wasm`"
                .into(),
        );
    }
    Spoken::deserialize(spoken)
        .map(Some)
        .map_err(|why| format!("the model's `text.spoken`: {why}"))
}

/// Lines that between them ask most of what a grammar reads by.
#[cfg(feature = "spoken")]
const ASKING: [&str; 6] = [
    "The harbour was quiet that morning, and nobody had yet noticed the red boat.",
    "Dr. Smith paid $1,250.75 on March 3rd, 2026 at 4:30 PM: about 12% more than in 1999.",
    "It took 3.5 kg of tea, 1/2 cup of milk & 20-25 minutes at 180°C, i.e. 2 x 3 = 6.",
    "Call +1 (555) 010-0199 or write to ann@example.com, see https://example.com/a?b=1.",
    "**Chapter IV**: the 2nd half of v2.10, 16:9 or 3:2, 5'11\", #1 in the U.S. 😀",
    "- one\n- two\n\n`code`, \u{201c}quotes\u{201d} \u{2014} and NASA's 1990s…",
];

impl Spoken {
    /// Makes ready what writes the own language's texts, which its first text
    /// would build, over a second of it: `scripts/build-drivers.sh` asks for it
    /// by the driver's `passes` and lays what it made into `zonos.wasm`.
    pub fn ready(&self) {
        #[cfg(feature = "spoken")]
        if let Ok(grammar) = self.grammar(None) {
            for line in ASKING {
                _ = written(line, grammar, std::iter::empty());
            }
        }
    }

    /// The grammar of the language `asked`, by its code (`en_us`, `en-US`) or
    /// its grammar's (`en`); of the model's own where none is.
    ///
    /// # Errors
    ///
    /// A language it does not speak: those it does.
    pub fn grammar(&self, asked: Option<&str>) -> Result<&str> {
        let named = asked.unwrap_or(&self.language).to_ascii_lowercase();
        let named = named.replace('-', "_");
        (self.languages.get(&named))
            .or_else(|| self.languages.values().find(|grammar| **grammar == named))
            .map(String::as_str)
            .ok_or_else(|| {
                let speaks: Vec<&str> = self.languages.keys().map(String::as_str).collect();
                format!(
                    "this model is not told the language `{named}`: it speaks {}",
                    speaks.join(", ")
                )
            })
    }
}

/// `text` written out by `grammar`, but for what it spells of `marks`, which
/// stay as they are.
#[must_use]
pub fn written<'m>(text: &str, grammar: &str, marks: impl Iterator<Item = &'m String>) -> String {
    // (what stands between these two is kept as it is typed)
    const KEPT: [char; 2] = ['\u{e000}', '\u{e001}'];
    let mut held = text.replace(KEPT, "");
    for mark in marks {
        held = held.replace(mark.as_str(), &format!("{}{mark}{}", KEPT[0], KEPT[1]));
    }
    #[cfg(feature = "spoken")]
    let held = zyphra_textnorm::normalize(&held, grammar);
    #[cfg(not(feature = "spoken"))]
    let _ = grammar;
    held.replace(KEPT, "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_that_reads_speech_is_not_served_without_what_writes_it() {
        assert_eq!(stated(&serde_json::json!({"text": {}})), Ok(None));
        let spoken = serde_json::json!({
            "language": "en_us", "languages": {"en_us": "en", "en_gb": "en", "cmn": "zh"},
        });
        let read = stated(&serde_json::json!({"text": {"spoken": spoken.clone()}}));
        if cfg!(feature = "spoken") {
            assert!(read.is_ok());
        } else {
            assert!(read.unwrap_err().contains("name `zonos.wasm`"));
        }
        let spoken = Spoken::deserialize(spoken).unwrap();
        assert_eq!(spoken.grammar(None), Ok("en"));
        assert_eq!(spoken.grammar(Some("EN-GB")), Ok("en"));
        assert_eq!(spoken.grammar(Some("zh")), Ok("zh"));
        assert!(
            spoken
                .grammar(Some("xx"))
                .unwrap_err()
                .contains("cmn, en_gb")
        );
    }

    #[cfg(feature = "spoken")]
    #[test]
    fn a_text_is_written_out_but_for_its_marks() {
        let marks = ["[speaker:1]".to_string()];
        let said = |text: &str, by: &str| written(text, by, marks.iter());
        assert_eq!(
            said("It costs $5.32. [speaker:1] Ok", "en"),
            "It costs five dollars thirty two cents. [speaker:1] Ok"
        );
        assert_eq!(said("Am 3. Oktober", "de"), "Am dritten Oktober");
    }
}
