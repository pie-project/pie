//! OpenAI's speech request, `/v1/audio/speech`'s JSON body: `model`,
//! `input`, `voice`, `response_format`, `speed`, `instructions` and
//! `stream_format`, and, not OpenAI's, `language` (the language spoken,
//! where the model is told one), `seed` (the seed of its draws, as a
//! response's `x-seed` answered it, to speak it again), `seconds` (how long
//! the speech is wished to last, for a model told so), `normalize` (`false`
//! speaks a text as it is given, for a model whose release cleans one),
//! `phonemes` (`true` where `input` is those a model reads, not text),
//! `early_end` (`true` ends speech however soon, as the release of a model held
//! from that does, and says a long text whole) and `context` (the turns spoken before,
//! for a model that goes on from them).
//! A field OpenAI documents and this driver cannot honour is refused by name;
//! a key it does not know is passed over, as on every route.

use compat::ApiError;
use serde::Deserialize;

/// The encoding the audio is sent in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// A WAV file of 16-bit PCM.
    Wav,
    /// Raw 16-bit little-endian PCM, mono, 24 kHz.
    Pcm,
}

/// A speech request.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechRequest {
    pub model: Option<String>,
    pub input: String,
    /// The voice it names; until one is taken for it, none where it names none.
    pub voice: String,
    /// Whether `voice` was taken for it, which names none.
    pub unnamed: bool,
    pub encoding: Encoding,
    pub language: Option<String>,
    /// How much faster than as the model speaks, from 0.25 to 4 (1 unless
    /// the request says): a model that cannot honour it refuses it.
    pub speed: f64,
    pub seed: Option<u64>,
    /// The seconds it is wished to last: a model that is told no length
    /// refuses them.
    pub seconds: Option<f32>,
    /// Whether the text is cleaned before it is spoken, where a model's
    /// release cleans one (it is unless the request says): a model whose
    /// release does not refuses it.
    pub normalize: Option<bool>,
    /// Whether `input` is phonemes, not text: a model that reads none refuses
    /// them.
    pub phonemes: bool,
    /// Whether speech may end too soon to have said its text, for a model whose
    /// program holds it from that (it may not unless the request says): any
    /// other refuses it.
    pub early_end: Option<bool>,
    /// How it is to be said: a model that reads none refuses them.
    pub instructions: Option<String>,
    /// The turns spoken before, the first first: a model that hears none
    /// refuses them.
    pub context: Vec<Spoken>,
}

/// Whose a turn of a conversation is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

/// A turn spoken before the request's: whose voice, or, for a model that
/// answers a user, whose turn, what it says and its audio (a base64 sound
/// file).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spoken {
    #[serde(default)]
    pub voice: String,
    pub role: Option<Role>,
    pub text: String,
    pub audio: String,
}

/// The most characters `input` holds, as OpenAI's.
pub const MAX_INPUT: usize = 4096;

#[derive(Deserialize)]
struct Wire {
    model: Option<String>,
    input: Option<String>,
    voice: Option<serde_json::Value>,
    response_format: Option<String>,
    speed: Option<f64>,
    instructions: Option<String>,
    stream_format: Option<String>,
    language: Option<String>,
    seed: Option<u64>,
    seconds: Option<f64>,
    normalize: Option<bool>,
    early_end: Option<bool>,
    #[serde(default)]
    phonemes: bool,
    #[serde(default)]
    context: Vec<Spoken>,
}

/// The request in `body`.
pub fn parse(body: &[u8]) -> Result<SpeechRequest, ApiError> {
    let ask = opening(body)?;
    if ask.input.trim().is_empty() {
        return Err(ApiError::openai(
            "the request says no `input`",
            Some("input"),
        ));
    }
    Ok(ask)
}

/// The request in `body`, whose text may be still to come: its `input` then
/// says nothing yet.
pub fn opening(body: &[u8]) -> Result<SpeechRequest, ApiError> {
    let wire: Wire = serde_json::from_slice(body).map_err(|why| {
        ApiError::openai(format!("the body is not a speech request: {why}"), None)
    })?;
    let input = wire.input.unwrap_or_default();
    if input.chars().count() > MAX_INPUT {
        return Err(ApiError::openai(
            format!("`input` is longer than {MAX_INPUT} characters"),
            Some("input"),
        ));
    }
    let voice = match wire.voice {
        Some(serde_json::Value::String(v)) if !v.trim().is_empty() => v.trim().to_string(),
        Some(serde_json::Value::Object(_)) => {
            return Err(ApiError::openai(
                "a custom voice is not read here: name one of the model's",
                Some("voice"),
            ));
        }
        _ => String::new(),
    };
    // OpenAI's default is mp3, which is not encoded here: unsaid, a WAV.
    let encoding = match wire.response_format.as_deref() {
        None | Some("wav") => Encoding::Wav,
        Some("pcm") => Encoding::Pcm,
        Some(other @ ("mp3" | "opus" | "aac" | "flac")) => {
            return Err(ApiError::openai(
                format!("`{other}` is not encoded here: ask for wav or pcm"),
                Some("response_format"),
            ));
        }
        Some(other) => {
            return Err(ApiError::openai(
                format!(
                    "`{other}` is no response_format: it is one of mp3, opus, aac, flac, wav and pcm"
                ),
                Some("response_format"),
            ));
        }
    };
    let speed = wire.speed.unwrap_or(1.0);
    compat::numbers::held("speed", speed, &(0.25..=4.0))
        .map_err(|why| ApiError::openai(why, Some("speed")))?;
    let refuse = |why| ApiError::openai(why, Some("seconds"));
    let seconds = (wire.seconds)
        .map(|x| compat::numbers::held("seconds", x, &(0.0..=compat::numbers::LARGEST)))
        .transpose()
        .map_err(refuse)?;
    if seconds == Some(0.0) {
        return Err(refuse("`seconds` must be more than 0".to_string()));
    }
    match wire.stream_format.as_deref() {
        None | Some("audio") => {}
        Some("sse") => {
            return Err(ApiError::openai(
                "the audio is streamed as itself: stream_format sse is not sent here",
                Some("stream_format"),
            ));
        }
        Some(other) => {
            return Err(ApiError::openai(
                format!("`{other}` is no stream_format: it is audio or sse"),
                Some("stream_format"),
            ));
        }
    }
    Ok(SpeechRequest {
        model: wire.model,
        input,
        unnamed: voice.is_empty(),
        voice,
        encoding,
        language: wire.language.filter(|l| !l.trim().is_empty()),
        speed,
        seed: wire.seed,
        seconds,
        normalize: wire.normalize,
        phonemes: wire.phonemes,
        early_end: wire.early_end,
        instructions: wire.instructions.filter(|i| !i.trim().is_empty()),
        context: wire.context,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(body: &str) -> Result<SpeechRequest, ApiError> {
        parse(body.as_bytes())
    }

    #[test]
    fn what_cannot_be_honoured_is_refused_by_name() {
        let param = |body: &str| {
            let error = parsed(body).unwrap_err();
            error.param().unwrap_or_default().to_string()
        };
        assert_eq!(param(r#"{"voice": "ryan"}"#), "input");
        assert_eq!(param(r#"{"input": " ", "voice": "ryan"}"#), "input");
        let unnamed = parsed(r#"{"input": "Hi"}"#).unwrap();
        assert!(unnamed.unnamed && unnamed.voice.is_empty());
        assert_eq!(param(r#"{"input": "Hi", "voice": {"id": "v1"}}"#), "voice");
        assert_eq!(
            param(r#"{"input": "Hi", "voice": "ryan", "response_format": "mp3"}"#),
            "response_format"
        );
        assert_eq!(
            param(r#"{"input": "Hi", "voice": "ryan", "response_format": "ogg"}"#),
            "response_format"
        );
        assert_eq!(
            param(r#"{"input": "Hi", "voice": "ryan", "speed": 9}"#),
            "speed"
        );
        assert_eq!(
            param(r#"{"input": "Hi", "voice": "ryan", "seconds": 0}"#),
            "seconds"
        );
        assert_eq!(
            param(r#"{"input": "Hi", "voice": "ryan", "stream_format": "sse"}"#),
            "stream_format"
        );
        let long = format!(
            r#"{{"input": "{}", "voice": "ryan"}}"#,
            "a".repeat(MAX_INPUT + 1)
        );
        assert_eq!(param(&long), "input");
        assert_eq!(parsed("not json").unwrap_err().status, 400);
        // An earlier turn says whose it is, what it says and its audio.
        let turn = |context: &str| {
            parsed(&format!(
                r#"{{"input": "Hi", "voice": "0", "context": [{context}]}}"#
            ))
        };
        let heard = turn(r#"{"voice": "1", "text": "Hello.", "audio": "UklG"}"#).unwrap();
        assert_eq!(heard.context[0].voice, "1");
        assert!(turn(r#"{"voice": "1", "text": "Hello."}"#).is_err());
    }

    #[test]
    fn a_seed_is_read_to_speak_a_request_again() {
        let ask = parsed(r#"{"input": "Hi", "voice": "ryan", "seed": 18446744073709551615}"#);
        assert_eq!(ask.unwrap().seed, Some(u64::MAX));
        assert_eq!(
            parsed(r#"{"input": "Hi", "voice": "ryan"}"#).unwrap().seed,
            None
        );
        assert_eq!(
            parsed(r#"{"input": "Hi", "voice": "ryan", "seed": -1}"#)
                .unwrap_err()
                .status,
            400
        );
    }
}
