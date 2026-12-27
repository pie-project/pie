//! OpenAI's speech request, `/v1/audio/speech`'s JSON body: `model`,
//! `input`, `voice`, `response_format`, `speed`, `instructions` and
//! `stream_format`, and, not OpenAI's, `language` (the language spoken,
//! where the model is told one), `seed` (the seed of its draws, as a
//! response's `x-seed` answered it, to speak it again) and `context` (the
//! turns spoken before, for a model that goes on from them). A field
//! OpenAI documents and this driver cannot honour is refused by name; a key
//! it does not know is passed over, as on every route.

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
    pub voice: String,
    pub encoding: Encoding,
    pub language: Option<String>,
    /// How much faster than as the model speaks, from 0.25 to 4 (1 unless
    /// the request says): a model that cannot honour it refuses it.
    pub speed: f64,
    pub seed: Option<u64>,
    /// How it is to be said: a model that reads none refuses them.
    pub instructions: Option<String>,
    /// The turns spoken before, the first first: a model that hears none
    /// refuses them.
    pub context: Vec<Spoken>,
}

/// A turn spoken before the request's: whose voice, what it says and its
/// audio (a base64 WAV).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spoken {
    pub voice: String,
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
    #[serde(default)]
    context: Vec<Spoken>,
}

/// The request in `body`.
pub fn parse(body: &[u8]) -> Result<SpeechRequest, ApiError> {
    let wire: Wire = serde_json::from_slice(body).map_err(|why| {
        ApiError::openai(format!("the body is not a speech request: {why}"), None)
    })?;
    let input = wire
        .input
        .filter(|i| !i.trim().is_empty())
        .ok_or_else(|| ApiError::openai("the request says no `input`", Some("input")))?;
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
        _ => {
            return Err(ApiError::openai(
                "the request names no `voice`",
                Some("voice"),
            ));
        }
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
    if !(0.25..=4.0).contains(&speed) {
        return Err(ApiError::openai(
            format!("speed {speed} is not from 0.25 to 4"),
            Some("speed"),
        ));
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
        voice,
        encoding,
        language: wire.language.filter(|l| !l.trim().is_empty()),
        speed,
        seed: wire.seed,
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
        assert_eq!(param(r#"{"input": "Hi"}"#), "voice");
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
