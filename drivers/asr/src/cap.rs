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

    /// The whole seconds of audio one pass may hear for its sequence to
    /// fit `room` tokens, where the audio is `per_second` rows of the
    /// sequence a second beside `fixed` tokens of prompt, and the
    /// transcript writes as this cap lets it.
    #[must_use]
    pub fn seconds_within(self, room: usize, fixed: usize, per_second: usize) -> usize {
        let per_second = per_second.max(1);
        match self {
            Cap::Most(n) => room.saturating_sub(fixed + n) / per_second,
            // The cap counts the whole sequence: it is past the prompt
            // only where `seconds` × the rate is.
            Cap::ASecond(rate) => {
                (room.saturating_sub(fixed) / per_second).min((room as f64 / rate) as usize)
            }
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
    fn a_pass_within_its_context_leaves_room_for_its_transcript() {
        // qwen3_asr: 4096 tokens, 13 audio rows a second, 512 to write and
        // 40 of prompt: (4096 - 552) / 13.
        assert_eq!(Cap::Most(512).seconds_within(4096, 40, 13), 272);
        // A cap a second counts the prompt: 4096 / 6.5 bounds it first.
        assert_eq!(Cap::ASecond(6.5).seconds_within(4096, 1, 1), 630);
        assert_eq!(Cap::Most(512).seconds_within(500, 40, 13), 0);
    }

    #[test]
    fn a_cap_of_neither_kind_is_refused() {
        assert!(serde_json::from_str::<Cap>(r#"{"tokens": 3}"#).is_err());
    }
}
