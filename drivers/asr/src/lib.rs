//! The asr driver: OpenAI's `/v1/audio/transcriptions` and
//! `/v1/audio/translations` over a speech-recognition model.
//!
//! The request is read from its form ([`request`]), its WAV file to 16 kHz
//! mono ([`audio`]), heard by the model's program ([`qwen3`], Qwen3-ASR,
//! found by its readings and markers) and answered in the request's
//! `response_format` ([`format`]), or streamed as `transcript.text.delta`
//! events where it asks. `serve` only moves these between the request and
//! the response.
//!
//! The route's args: `max_tokens`, the most a transcript writes (by default
//! 32, and 16 a second of audio).

pub mod audio;
pub mod format;
pub mod mel;
pub mod qwen3;
pub mod request;

use compat::ApiError;
use format::Transcript;
use inferlet::serve::Method;
use inferlet::{Request, Response};
use request::{Task, Transcription};
use serde::Deserialize;

/// The route's args.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Args {
    pub max_tokens: Option<usize>,
}

/// The most bytes of a form this driver copies in to read: OpenAI's own
/// limit on an audio upload, 25 MB.
pub const MAX_BODY: u64 = 25 * 1000 * 1000;

/// The task a request's `path` asks for.
pub fn task_of(path: &str) -> Result<Task, ApiError> {
    let path = path.trim_end_matches('/');
    if path.ends_with("/audio/transcriptions") {
        Ok(Task::Transcribe)
    } else if path.ends_with("/audio/translations") {
        Ok(Task::Translate)
    } else {
        Err(ApiError::openai(format!(
                "`{path}` is not served here: the asr driver serves /v1/audio/transcriptions and /v1/audio/translations"
            ), None).with_status(404))
    }
}

/// The most tokens a transcript of `seconds` of audio writes.
pub fn max_tokens(args: &Args, seconds: f64) -> usize {
    args.max_tokens
        .unwrap_or(32 + (seconds * 16.0).ceil() as usize)
}

#[inferlet::driver]
async fn serve(req: Request, args: Args) -> Result<Response, ApiError> {
    if !matches!(req.method, Method::Post) {
        return Err(ApiError::openai("a transcription is a POST", None).with_status(405));
    }
    let task = task_of(&req.path)?;
    let size = req.body.len();
    if size > MAX_BODY {
        return Err(ApiError::openai(
            format!("the form is {size} bytes, past the {MAX_BODY} this driver reads"),
            Some("file"),
        )
        .with_status(413));
    }
    let body = req.bytes();
    let content_type = req.header("content-type").unwrap_or_default();
    let ask = request::parse(task, content_type, &body)?;
    answer(&ask, &args).await
}

async fn answer(ask: &Transcription<'_>, args: &Args) -> Result<Response, ApiError> {
    let samples = audio::wav(ask.file, mel::RATE)?;
    let program = qwen3::Qwen3Asr::bind().map_err(|why| {
        ApiError::openai_server(format!(
            "this model has no speech program the asr driver reads (Qwen3-ASR's): {why}"
        ))
    })?;
    if ask.task == Task::Translate {
        return Err(ApiError::openai(
            "this model transcribes, and does not translate: send it to /v1/audio/transcriptions",
            Some("model"),
        ));
    }
    let language = match &ask.language {
        None => None,
        Some(code) => Some(qwen3::language(code).ok_or_else(|| {
            ApiError::openai(
                format!("this model does not know the language `{code}`"),
                Some("language"),
            )
        })?),
    };
    let duration = samples.len() as f64 / f64::from(mel::RATE);
    let sampling = qwen3::Sampling {
        temperature: ask.temperature,
        max_tokens: max_tokens(args, duration),
        seed: seed(),
    };
    let context = ask.prompt.as_deref().unwrap_or_default();

    let transcript = |heard: qwen3::Heard| Transcript {
        text: heard.text,
        language: heard.language,
        duration,
        tokens: heard.tokens,
        temperature: ask.temperature,
    };
    if ask.stream {
        let mut sse =
            Response::sse().map_err(|_| ApiError::openai_server("the host opens no stream"))?;
        let heard = program
            .transcribe(&samples, language, context, sampling, &mut |piece| {
                sse.send_json(None, &format::delta(piece));
            })
            .await
            .map_err(ApiError::openai_server)?;
        sse.send_json(None, &format::done(&transcript(heard)));
        return Ok(sse.finish());
    }
    let heard = program
        .transcribe(&samples, language, context, sampling, &mut |_| {})
        .await
        .map_err(ApiError::openai_server)?;
    let (content_type, body) = format::body(ask.task, ask.format, &transcript(heard));
    Ok(Response::bytes(
        200,
        &[("content-type".to_string(), content_type.to_string())],
        &body,
    ))
}

/// A seed for a request's draws.
fn seed() -> u32 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    (now.as_nanos() as u32) ^ (now.as_secs() as u32).rotate_left(16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_names_its_task() {
        assert_eq!(
            task_of("/v1/audio/transcriptions").unwrap(),
            Task::Transcribe
        );
        assert_eq!(task_of("/v1/audio/translations/").unwrap(), Task::Translate);
        assert_eq!(task_of("/v1/audio/speech").unwrap_err().status, 404);
    }

    #[test]
    fn a_transcript_writes_by_the_clip_unless_the_route_says() {
        assert_eq!(max_tokens(&Args::default(), 10.0), 192);
        let args: Args = serde_json::from_str(r#"{"max_tokens": 50}"#).unwrap();
        assert_eq!(max_tokens(&args, 10.0), 50);
        assert!(serde_json::from_str::<Args>(r#"{"max_token": 50}"#).is_err());
    }
}
