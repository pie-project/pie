//! OpenAI's `/v1/audio/speech`: a text in, its sound out as a file's bytes,
//! whole (`wav`) or as they are made (`pcm`).
//!
//! Beyond OpenAI's fields a request may name the text's `language`, the
//! sampler's `seed` and its `temperature`. A format that takes an encoder
//! this host has none of is refused by name, as is what changes how the text
//! is said (`speed`, `instructions`): a reply never leaves out silently what
//! was asked for.

use serde_json::{Map, Value};

use crate::error::ApiError;

pub const SPEECH: &str = "/v1/audio/speech";

/// What the sound's bytes are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Format {
    /// A RIFF file of 16-bit samples.
    #[default]
    Wav,
    /// The samples alone, 16-bit little-endian, at the model's rate.
    Pcm,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpeechRequest {
    pub input: String,
    /// Who says it, as the request spells it; the model's own where unstated.
    pub voice: Option<String>,
    pub format: Format,
    pub language: Option<String>,
    pub seed: Option<u64>,
    pub temperature: Option<f32>,
}

fn invalid(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::openai(message, Some(param))
}

/// The field `name`, where it is stated and not null.
fn stated<'a>(body: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    body.get(name).filter(|v| !v.is_null())
}

fn text<'a>(body: &'a Map<String, Value>, name: &str) -> Result<Option<&'a str>, ApiError> {
    stated(body, name)
        .map(|v| {
            v.as_str()
                .ok_or_else(|| invalid(format!("`{name}` must be a string"), name))
        })
        .transpose()
}

pub fn parse(body: &Value) -> Result<SpeechRequest, ApiError> {
    let Some(body) = body.as_object() else {
        return Err(ApiError::openai("the body must be a JSON object", None));
    };
    let input = match text(body, "input")? {
        None => return Err(invalid("`input` is required", "input")),
        Some(input) if input.trim().is_empty() => return Err(invalid("`input` is empty", "input")),
        Some(input) => input.to_string(),
    };
    let format = match text(body, "response_format")? {
        None | Some("wav") => Format::Wav,
        Some("pcm") => Format::Pcm,
        Some(other) => {
            return Err(invalid(
                format!("`response_format` `{other}` is not served; ask for `wav` or `pcm`"),
                "response_format",
            ));
        }
    };
    if stated(body, "speed").is_some_and(|v| v.as_f64() != Some(1.0)) {
        return Err(invalid("`speed` other than 1 is not served", "speed"));
    }
    if text(body, "instructions")?.is_some_and(|said| !said.is_empty()) {
        return Err(invalid("`instructions` are not served", "instructions"));
    }
    match text(body, "stream_format")? {
        None | Some("audio") => {}
        Some(other) => {
            return Err(invalid(
                format!("`stream_format` `{other}` is not served; ask for `audio`"),
                "stream_format",
            ));
        }
    }
    let seed = stated(body, "seed")
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| invalid("`seed` must be a non-negative integer", "seed"))
        })
        .transpose()?;
    let temperature = stated(body, "temperature")
        .map(|v| {
            v.as_f64()
                .filter(|t| (0.0..=2.0).contains(t))
                .map(|t| t as f32)
                .ok_or_else(|| invalid("`temperature` must be a number from 0 to 2", "temperature"))
        })
        .transpose()?;
    Ok(SpeechRequest {
        input,
        voice: text(body, "voice")?.map(str::to_string),
        format,
        language: text(body, "language")?.map(str::to_string),
        seed,
        temperature,
    })
}

/// A 400 for a voice or a language (`param`) a model has none of, with those
/// it has.
#[must_use]
pub fn unknown<'a>(param: &str, asked: &str, known: impl IntoIterator<Item = &'a str>) -> ApiError {
    let known: Vec<&str> = known.into_iter().collect();
    invalid(
        format!("no {param} `{asked}`; this model has {}", known.join(", ")),
        param,
    )
}

/// A 400 for an `input` of `tokens` tokens where this deployment speaks at
/// most `most`.
#[must_use]
pub fn too_long(tokens: usize, most: usize) -> ApiError {
    invalid(
        format!(
            "`input` is {tokens} tokens and this deployment speaks at most {most} in one request"
        ),
        "input",
    )
}

/// `samples` in [-1, 1] as [`Format::Pcm`]'s bytes, rounded as a `wav`'s are.
#[must_use]
pub fn pcm(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_request_reads_with_its_defaults() {
        let plain = parse(&json!({"model": "m", "input": "Hi."})).unwrap();
        assert_eq!(
            plain,
            SpeechRequest {
                input: "Hi.".into(),
                voice: None,
                format: Format::Wav,
                language: None,
                seed: None,
                temperature: None,
            }
        );
        let all = parse(&json!({
            "input": "Hi.", "voice": "ryan", "response_format": "pcm", "speed": 1,
            "language": "english", "seed": 7, "temperature": 0, "stream_format": "audio",
        }))
        .unwrap();
        assert_eq!(all.voice.as_deref(), Some("ryan"));
        assert_eq!((all.format, all.seed), (Format::Pcm, Some(7)));
        assert_eq!(all.temperature, Some(0.0));
    }

    #[test]
    fn what_is_not_served_is_refused_by_name() {
        for (field, value) in [
            ("response_format", json!("mp3")),
            ("speed", json!(1.5)),
            ("instructions", json!("whisper")),
            ("stream_format", json!("sse")),
            ("seed", json!(-1)),
            ("temperature", json!(3)),
            ("voice", json!({"id": "voice_1"})),
        ] {
            let error = parse(&json!({"input": "Hi.", field: value})).unwrap_err();
            assert_eq!((error.status, &error.body["error"]["param"]), (400, &json!(field)));
        }
        assert!(parse(&json!({"input": " "})).is_err());
        assert!(parse(&json!({})).is_err());
        let mp3 = parse(&json!({"input": "Hi.", "response_format": "mp3"})).unwrap_err();
        let said = mp3.body["error"]["message"].as_str().unwrap();
        assert!(said.contains("wav") && said.contains("pcm"), "{said}");
    }

    #[test]
    fn samples_are_16_bit_little_endian() {
        assert_eq!(pcm(&[0.0, 1.0, -2.0]), [0, 0, 0xff, 0x7f, 0x01, 0x80]);
    }
}
