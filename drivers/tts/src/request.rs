//! OpenAI's speech request, `/v1/audio/speech`'s JSON body: `model`,
//! `input`, `voice`, `response_format`, `speed`, `instructions` and
//! `stream_format`, and `language` (not OpenAI's: the language spoken,
//! where the model is told one). A field OpenAI documents and this driver
//! cannot honour is refused by name, never ignored.

use compat::OpenAiError;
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
}

/// The request in `body`.
pub fn parse(body: &[u8]) -> Result<SpeechRequest, OpenAiError> {
    let wire: Wire = serde_json::from_slice(body).map_err(|why| {
        OpenAiError::invalid(format!("the body is not a speech request: {why}"), None)
    })?;
    let input = wire
        .input
        .filter(|i| !i.trim().is_empty())
        .ok_or_else(|| OpenAiError::invalid("the request says no `input`", Some("input")))?;
    if input.chars().count() > MAX_INPUT {
        return Err(OpenAiError::invalid(
            format!("`input` is longer than {MAX_INPUT} characters"),
            Some("input"),
        ));
    }
    let voice = match wire.voice {
        Some(serde_json::Value::String(v)) if !v.trim().is_empty() => v.trim().to_string(),
        Some(serde_json::Value::Object(_)) => {
            return Err(OpenAiError::invalid(
                "a custom voice is not read here: name one of the model's",
                Some("voice"),
            ));
        }
        _ => {
            return Err(OpenAiError::invalid(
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
            return Err(OpenAiError::invalid(
                format!("`{other}` is not encoded here: ask for wav or pcm"),
                Some("response_format"),
            ));
        }
        Some(other) => {
            return Err(OpenAiError::invalid(
                format!(
                    "`{other}` is no response_format: it is one of mp3, opus, aac, flac, wav and pcm"
                ),
                Some("response_format"),
            ));
        }
    };
    match wire.speed {
        None => {}
        Some(1.0) => {}
        Some(s) if (0.25..=4.0).contains(&s) => {
            return Err(OpenAiError::invalid(
                format!("speed {s} is not spoken here: only 1"),
                Some("speed"),
            ));
        }
        Some(s) => {
            return Err(OpenAiError::invalid(
                format!("speed {s} is not from 0.25 to 4"),
                Some("speed"),
            ));
        }
    }
    if wire
        .instructions
        .as_deref()
        .is_some_and(|i| !i.trim().is_empty())
    {
        return Err(OpenAiError::invalid(
            "instructions are not read by this model",
            Some("instructions"),
        ));
    }
    match wire.stream_format.as_deref() {
        None | Some("audio") => {}
        Some("sse") => {
            return Err(OpenAiError::invalid(
                "the audio is streamed as itself: stream_format sse is not sent here",
                Some("stream_format"),
            ));
        }
        Some(other) => {
            return Err(OpenAiError::invalid(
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(body: &str) -> Result<SpeechRequest, OpenAiError> {
        parse(body.as_bytes())
    }

    #[test]
    fn a_whole_request_reads_every_field() {
        let req = parsed(
            r#"{"model": "tts-1", "input": "Hello.", "voice": "ryan", "response_format": "pcm", "speed": 1, "stream_format": "audio", "language": "en"}"#,
        )
        .unwrap();
        assert_eq!(
            req,
            SpeechRequest {
                model: Some("tts-1".into()),
                input: "Hello.".into(),
                voice: "ryan".into(),
                encoding: Encoding::Pcm,
                language: Some("en".into()),
            }
        );
    }

    #[test]
    fn unsaid_the_audio_is_a_wav() {
        let req = parsed(r#"{"input": "Hi", "voice": "alloy"}"#).unwrap();
        assert_eq!(req.encoding, Encoding::Wav);
        assert_eq!((req.model, req.language), (None, None));
    }

    #[test]
    fn what_cannot_be_honoured_is_refused_by_name() {
        let param = |body: &str| parsed(body).unwrap_err().param;
        assert_eq!(param(r#"{"voice": "ryan"}"#), Some("input"));
        assert_eq!(param(r#"{"input": " ", "voice": "ryan"}"#), Some("input"));
        assert_eq!(param(r#"{"input": "Hi"}"#), Some("voice"));
        assert_eq!(
            param(r#"{"input": "Hi", "voice": {"id": "v1"}}"#),
            Some("voice")
        );
        assert_eq!(
            param(r#"{"input": "Hi", "voice": "ryan", "response_format": "mp3"}"#),
            Some("response_format")
        );
        assert_eq!(
            param(r#"{"input": "Hi", "voice": "ryan", "response_format": "ogg"}"#),
            Some("response_format")
        );
        assert_eq!(
            param(r#"{"input": "Hi", "voice": "ryan", "speed": 1.5}"#),
            Some("speed")
        );
        assert_eq!(
            param(r#"{"input": "Hi", "voice": "ryan", "speed": 9}"#),
            Some("speed")
        );
        assert_eq!(
            param(r#"{"input": "Hi", "voice": "ryan", "instructions": "whisper"}"#),
            Some("instructions")
        );
        assert_eq!(
            param(r#"{"input": "Hi", "voice": "ryan", "stream_format": "sse"}"#),
            Some("stream_format")
        );
        let long = format!(
            r#"{{"input": "{}", "voice": "ryan"}}"#,
            "a".repeat(MAX_INPUT + 1)
        );
        assert_eq!(param(&long), Some("input"));
        assert_eq!(parsed("not json").unwrap_err().status, 400);
    }
}
