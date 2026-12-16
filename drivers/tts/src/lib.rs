//! The tts driver: OpenAI's `/v1/audio/speech` over a speech-synthesis
//! model.
//!
//! The request is read from its JSON ([`request`]), its voice found among
//! the model's speakers ([`voice`]), spoken by the model's program
//! ([`qwen3`], Qwen3-TTS, found by its readings and markers) and streamed
//! as it is decoded, chunked, in the asked encoding ([`encode`]). The
//! response opens with the first piece of audio, so a failure before it is
//! answered whole with its status. `serve` only moves these between the
//! request and the response.
//!
//! The route's args:
//! - `voices`: OpenAI voice names (or any) to the model's speakers, as
//!   `{"alloy": "serena"}`;
//! - `default_voice`: the speaker an OpenAI voice the map does not name
//!   speaks in (by default `ryan`);
//! - `max_frames`: the most frames (12.5 a second) a request speaks (by
//!   default 100, and 4 a character).

pub mod encode;
pub mod qwen3;
pub mod request;

use compat::OpenAiError;
use inferlet::serve::{BodyStream, Method};
use inferlet::{Request, Response};
use request::SpeechRequest;
use serde::Deserialize;
use std::collections::BTreeMap;

/// The route's args.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Args {
    pub voices: BTreeMap<String, String>,
    pub default_voice: Option<String>,
    pub max_frames: Option<usize>,
}

/// OpenAI's own voices, which a client names without knowing the model.
const OPENAI_VOICES: &[&str] = &[
    "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx", "sage",
    "shimmer", "verse",
];

/// The speaker `voice` names, by the route's map, the model's own names,
/// or (for one of OpenAI's) the route's default.
pub fn voice(voice: &str, args: &Args) -> Result<(u32, Option<u32>), OpenAiError> {
    let unknown = |name: &str| {
        OpenAiError::invalid(
            format!(
                "this model has no voice `{name}`: it speaks as {}",
                qwen3::SPEAKERS
                    .iter()
                    .map(|(n, _, _)| *n)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Some("voice"),
        )
    };
    let name = match args.voices.get(voice) {
        Some(mapped) => mapped.as_str(),
        None if qwen3::speaker(voice).is_some() => voice,
        None if OPENAI_VOICES.contains(&voice.to_ascii_lowercase().as_str()) => {
            args.default_voice.as_deref().unwrap_or("ryan")
        }
        None => return Err(unknown(voice)),
    };
    qwen3::speaker(name).ok_or_else(|| unknown(name))
}

/// The language token the request says, `Some(None)` for the model to find,
/// and whether it is Chinese (or found).
pub fn language(ask: &SpeechRequest) -> Result<(Option<u32>, bool), OpenAiError> {
    let name = ask.language.as_deref().unwrap_or("auto");
    let token = qwen3::language(name).ok_or_else(|| {
        OpenAiError::invalid(
            format!("this model is not told the language `{name}`"),
            Some("language"),
        )
    })?;
    let chinese = token.is_none() || qwen3::language("zh") == Some(token);
    Ok((token, chinese))
}

/// The most frames a request of `input` speaks.
pub fn max_frames(args: &Args, input: &str) -> usize {
    args.max_frames.unwrap_or(100 + 4 * input.chars().count())
}

#[inferlet::driver]
async fn serve(req: Request, args: Args) -> Result<Response, OpenAiError> {
    if !matches!(req.method, Method::Post) {
        return Err(OpenAiError {
            status: 405,
            message: "speech is a POST".into(),
            param: None,
        });
    }
    if !req.path.trim_end_matches('/').ends_with("/audio/speech") {
        return Err(OpenAiError {
            status: 404,
            message: format!(
                "`{}` is not served here: the tts driver serves /v1/audio/speech",
                req.path
            ),
            param: None,
        });
    }
    let ask = request::parse(&req.bytes())?;
    let speaker = voice(&ask.voice, &args)?;
    let (language, chinese) = language(&ask)?;
    let program = qwen3::Qwen3Tts::bind().map_err(|why| {
        OpenAiError::server(format!(
            "this model has no speech program the tts driver reads (Qwen3-TTS's): {why}"
        ))
    })?;
    let speech = qwen3::Speech {
        text: &ask.input,
        speaker,
        language,
        chinese,
        max_frames: max_frames(&args, &ask.input),
        seed: seed(),
    };
    let headers = [(
        "content-type".to_string(),
        encode::content_type(ask.encoding).to_string(),
    )];
    let mut stream: Option<BodyStream> = None;
    let mut sink = |piece: &[f32]| -> inferlet::Result<()> {
        if piece.is_empty() {
            return Ok(());
        }
        let body = match &stream {
            Some(body) => body,
            None => {
                let body = Response::stream(200, &headers)
                    .map_err(|_| "the host opens no stream".to_string())?;
                body.write(&encode::stream_head(ask.encoding, qwen3::RATE));
                stream.insert(body)
            }
        };
        body.write(&encode::pcm16(piece));
        Ok(())
    };
    program
        .speak(&speech, &mut sink)
        .await
        .map_err(OpenAiError::server)?;
    Ok(match stream {
        Some(body) => BodyStream::finish(body),
        // Nothing was said: a whole, empty clip.
        None => Response::bytes(
            200,
            &headers,
            &encode::whole(ask.encoding, qwen3::RATE, &[]),
        ),
    })
}

/// A seed for a request's draws.
fn seed() -> u64 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    now.as_nanos() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(language: Option<&str>) -> SpeechRequest {
        SpeechRequest {
            model: None,
            input: "Hi".into(),
            voice: "ryan".into(),
            encoding: request::Encoding::Wav,
            language: language.map(str::to_string),
        }
    }

    #[test]
    fn a_voice_is_the_routes_the_models_or_the_default() {
        let none = Args::default();
        assert_eq!(voice("Serena", &none).unwrap(), (3066, None));
        assert_eq!(
            voice("alloy", &none).unwrap(),
            qwen3::speaker("ryan").unwrap()
        );
        let args: Args = serde_json::from_str(
            r#"{"voices": {"alloy": "vivian", "bad": "nobody"}, "default_voice": "eric"}"#,
        )
        .unwrap();
        assert_eq!(voice("alloy", &args).unwrap(), (3065, None));
        assert_eq!(voice("echo", &args).unwrap(), (2875, Some(2062)));
        let unknown = voice("zork", &none).unwrap_err();
        assert_eq!(unknown.param, Some("voice"));
        assert!(unknown.message.contains("serena"));
        assert!(voice("bad", &args).unwrap_err().message.contains("nobody"));
    }

    #[test]
    fn a_language_is_told_or_found() {
        assert_eq!(language(&ask(None)).unwrap(), (None, true));
        assert_eq!(language(&ask(Some("en"))).unwrap(), (Some(2050), false));
        assert_eq!(language(&ask(Some("Chinese"))).unwrap(), (Some(2055), true));
        assert_eq!(
            language(&ask(Some("xx"))).unwrap_err().param,
            Some("language")
        );
    }

    #[test]
    fn a_request_speaks_by_its_length_unless_the_route_says() {
        assert_eq!(max_frames(&Args::default(), "Hello"), 120);
        let args: Args = serde_json::from_str(r#"{"max_frames": 10}"#).unwrap();
        assert_eq!(max_frames(&args, "Hello"), 10);
    }
}
