//! The most tokens one pass of a transcript writes, as the model's release
//! caps its own decoding: a model states it as `meta.transcribe.cap`, and a
//! model that decodes and states none is refused at bind.

use serde::Deserialize;

/// A release's cap on the tokens one pass writes.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Cap {
    /// At most this many tokens past the prompt.
    Most(usize),
    /// At most this many tokens a second of the audio a pass hears, its
    /// prompt counted among them: a sequence of the whole part of
    /// `seconds` × the rate.
    ASecond(f64),
}

impl Cap {
    /// The most tokens past a prompt of `prompt` tokens a pass over
    /// `seconds` of audio writes.
    #[must_use]
    pub fn tokens(self, seconds: f64, prompt: usize) -> usize {
        match self {
            Cap::Most(n) => n,
            Cap::ASecond(rate) => ((seconds * rate).floor() as usize).saturating_sub(prompt),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cap_a_second_counts_its_prompt() {
        let cap: Cap = serde_json::from_str(r#"{"a_second": 6.5}"#).unwrap();
        // 46.07 s: a sequence of 299, one of them the prompt's.
        assert_eq!(cap.tokens(737_120.0 / 16_000.0, 1), 298);
        assert_eq!(cap.tokens(0.1, 1), 0);
    }

    #[test]
    fn a_fixed_cap_is_the_tokens_past_the_prompt() {
        let cap: Cap = serde_json::from_str(r#"{"most": 224}"#).unwrap();
        assert_eq!(cap.tokens(30.0, 4), 224);
    }

    #[test]
    fn a_cap_of_neither_kind_is_refused() {
        assert!(serde_json::from_str::<Cap>(r#"{"tokens": 3}"#).is_err());
    }
}
