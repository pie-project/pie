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
    /// At most `a_second` tokens past the prompt a second of the audio a
    /// pass hears, `least` of any: more than speech is written in, so a long
    /// piece is heard once.
    Grows { least: usize, a_second: usize },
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
            Cap::Grows { least, a_second } => {
                least.max((seconds * a_second as f64).ceil() as usize)
            }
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
            Cap::Grows { least, a_second } => (room.saturating_sub(fixed + least) / per_second)
                .min(room.saturating_sub(fixed) / (per_second + a_second)),
            // The cap counts the whole sequence: it is past the prompt
            // only where `seconds` × the rate is.
            Cap::ASecond(rate) => {
                (room.saturating_sub(fixed) / per_second).min((room as f64 / rate) as usize)
            }
        }
    }

    /// The longest piece, in whole seconds, of a clip of `clip_rows` audio
    /// rows to hear within a `room`-token context beside a prompt of
    /// `prompt` tokens, the audio `per_second` rows a second: as
    /// [`seconds_within`](Cap::seconds_within) says with a second's rows
    /// spare and a slot past the transcript, where that is
    /// [`SHORTEST`](crate::cut::SHORTEST) seconds or more. Where it is
    /// less (a long prompt), a clip that fits beside its prompt with a slot
    /// and a token to spare is heard whole (none: no bound), its
    /// transcript what room is left, rather than in slivers; one that does
    /// not is refused, naming the context, the prompt's tokens and the
    /// longest prompt that leaves pieces of [`SHORTEST`](crate::cut::SHORTEST)
    /// seconds: pieces of a second or a few would cut most words in two.
    pub fn seconds_beside(
        self,
        room: usize,
        prompt: usize,
        per_second: usize,
        clip_rows: usize,
    ) -> Result<Option<usize>, String> {
        let seconds = self.seconds_within(room, prompt + 1 + per_second, per_second);
        if seconds as f64 >= crate::cut::SHORTEST {
            return Ok(Some(seconds));
        }
        if prompt + clip_rows + 2 <= room {
            return Ok(None);
        }
        let shortest = crate::cut::SHORTEST as usize;
        let room_for = (0..prompt)
            .rev()
            .find(|&p| self.seconds_within(room, p + 1 + per_second, per_second) >= shortest);
        let shorter = match room_for {
            Some(p) => {
                format!("a prompt of at most {p} tokens leaves room for pieces of {shortest} s")
            }
            None => format!("no prompt leaves room for pieces of {shortest} s"),
        };
        Err(format!(
            "the prompt is {prompt} tokens and the clip {clip_rows} audio rows, past the \
             {room}-token context this model serves, and beside the prompt a piece of it \
             would be {seconds} s: {shorter}"
        ))
    }
}

/// The most tokens a pass past `prompt` tokens writes within a
/// `room`-token context (none set: 0), `most` where it fits, and a slot
/// past them.
#[must_use]
pub fn within(most: usize, room: usize, prompt: usize) -> usize {
    if room == 0 {
        return most;
    }
    most.min(room.saturating_sub(prompt + 1))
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
        // One that grows with the audio takes 13 + 8 rows a second, past the
        // 512 a short piece may write: (4096 - 40) / 21.
        let grows: Cap =
            serde_json::from_str(r#"{"grows": {"least": 512, "a_second": 8}}"#).unwrap();
        assert_eq!(grows.seconds_within(4096, 40, 13), 193);
        assert_eq!(grows.tokens(193.0, 40), 1544);
        assert_eq!(grows.tokens(30.0, 40), 512);
    }

    #[test]
    fn a_long_prompt_leaves_a_short_clip_what_room_is_left() {
        // qwen3_asr at a 4096-token context, a prompt of 3550 tokens and a
        // 3 s clip (39 rows): no piece fits beside a 512-token transcript,
        // but the clip fits whole and writes into the 506 left.
        assert_eq!(Cap::Most(512).seconds_beside(4096, 3550, 13, 39), Ok(None));
        assert_eq!(Cap::Most(512).seconds_beside(4096, 3580, 13, 39), Ok(None));
        // A 69 s clip past the room beside that prompt: not 69 pieces of a
        // second each, but refused, naming the context and the prompt that
        // leaves 10 s pieces: (4096 - 1 - 13 - 512 - 130).
        let refused = Cap::Most(512)
            .seconds_beside(4096, 3550, 13, 900)
            .unwrap_err();
        assert!(refused.contains("4096-token context"), "{refused}");
        assert!(refused.contains("prompt is 3550 tokens"), "{refused}");
        assert!(refused.contains("at most 3440 tokens"), "{refused}");
        assert_eq!(Cap::Most(512).seconds_within(4096, 3440 + 1 + 13, 13), 10);
        assert_eq!(within(512, 4096, 3550 + 39), 506);
        // Stopped at that room, short of the release's cap: a cut, never a
        // whole transcript.
        assert!(crate::transcriber::capped(
            506,
            within(512, 4096, 3550 + 39),
            None
        ));
        assert!(crate::transcriber::capped(
            80,
            within(512, 4096, 4015),
            Some(512)
        ));
        // Room for a cut beside the whole cap: the bound, as before.
        assert_eq!(
            Cap::Most(512).seconds_beside(4096, 39, 13, 39),
            Ok(Some(271))
        );
        // No room even for the clip: refused, naming the room.
        let refused = Cap::Most(512)
            .seconds_beside(4096, 4060, 13, 39)
            .unwrap_err();
        assert!(refused.contains("4096-token context"), "{refused}");
        assert_eq!(within(512, 0, 9000), 512);
    }

    #[test]
    fn a_cap_of_neither_kind_is_refused() {
        assert!(serde_json::from_str::<Cap>(r#"{"tokens": 3}"#).is_err());
    }
}
