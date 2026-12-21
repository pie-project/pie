//! The asr driver: OpenAI's `/v1/audio/transcriptions` and
//! `/v1/audio/translations` over a speech-recognition model.
//!
//! The request is read from its form where the body is ([`request`]); its
//! file stays a slice of the body's blob, which the host decodes and hears
//! as the model states (`audio.decode`). The model's program
//! ([`transcriber`], found by its readings and its `meta`: a CTC head,
//! [`ctc`], or a transducer, [`transducer`], over the encoder's rows, a
//! decoder over them, [`attended`], or a language model they are spoken
//! into; each through the stem [`ear`] states) writes the transcript,
//! answered in the request's
//! `response_format` ([`format`]), or streamed as `transcript.text.delta` events where it asks. `serve`
//! only moves these between the request and the response. A clip past the
//! longest the model hears is heard a piece at a time ([`cut`]).
//!
//! The route's args: `max_tokens`, the most a transcript of a piece writes
//! (by default 32, and 16 a second of audio); `chunks_a_pass`, the log-mel
//! chunks one convolution pass takes (by default the model's
//! `meta.audio.chunks_a_pass`, else 1).

pub mod attended;
pub mod ctc;
pub mod cut;
pub mod ear;
pub mod format;
pub mod request;
pub mod transcriber;
pub mod transducer;

use compat::ApiError;
use format::Transcript;
use inferlet::media::Audio;
use inferlet::serve::Method;
use inferlet::{Request, Response};
use request::{Task, Transcription};
use serde::Deserialize;

/// The route's args.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Args {
    pub max_tokens: Option<usize>,
    pub chunks_a_pass: Option<usize>,
}

/// The most bytes of a form this driver takes: OpenAI's own limit on an
/// audio upload, 25 MB.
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
            format!("the form is {size} bytes, past the {MAX_BODY} this driver takes"),
            Some("file"),
        )
        .with_status(413));
    }
    let content_type = req.header("content-type").unwrap_or_default();
    let ask = request::parse(task, content_type, &req.body)?;
    let file = ask.file.blob(&req.body)?;
    answer(&ask, &file, &args).await
}

async fn answer(
    ask: &Transcription,
    file: &inferlet::serve::Blob,
    args: &Args,
) -> Result<Response, ApiError> {
    let program = transcriber::Transcriber::bind(args.chunks_a_pass).map_err(|why| {
        ApiError::openai_server(format!(
            "this model has no speech program the asr driver reads: {why}"
        ))
    })?;
    let clip = Audio::decode(file).map_err(|why| ApiError::openai(why, Some("file")))?;
    if ask.task == Task::Translate {
        return Err(ApiError::openai(
            "this model transcribes, and does not translate: send it to /v1/audio/transcriptions",
            Some("model"),
        ));
    }
    let language = match &ask.language {
        // A model told no language hears what it hears.
        Some(_) if !program.takes_language() => None,
        None => None,
        Some(code) => Some(program.language(code).ok_or_else(|| {
            ApiError::openai(
                format!("this model does not know the language `{code}`"),
                Some("language"),
            )
        })?),
    };
    // A clip past what one pass of this deployment hears is the request's
    // to shorten: a 400 naming both bounds, before any of it is heard.
    if let Some(why) = program.past(&clip) {
        return Err(ApiError::openai(why, Some("file")));
    }
    let duration = clip.seconds();
    let seed = seed();
    let context = ask.prompt.as_deref().unwrap_or_default();

    let language = language.as_deref();
    let transcript = |heard: transcriber::Heard| Transcript {
        text: heard.text,
        language: heard.language,
        duration,
        tokens: heard.tokens,
        temperature: ask.temperature,
    };
    // Each piece of the clip heard on its own, the whole where it is one.
    let hear = async |on_text: &mut dyn FnMut(&str)| -> Result<transcriber::Heard, String> {
        let pieces = match cut::Span::bound()? {
            Some(span) => span.pieces(clip.length() as usize, |start, len| {
                clip.samples(start as u32, len as u32)
            })?,
            None => std::iter::once(0..clip.length() as usize).collect(),
        };
        if pieces.len() == 1 {
            let sampling = transcriber::Sampling {
                temperature: ask.temperature,
                max_tokens: max_tokens(args, duration),
                seed,
            };
            return program
                .transcribe(&clip, language, context, sampling, on_text)
                .await;
        }
        let mut all = transcriber::Heard {
            language: None,
            text: String::new(),
            tokens: Vec::new(),
        };
        for span in &pieces {
            let piece = clip.piece(span.start as u32, span.len() as u32)?;
            let sampling = transcriber::Sampling {
                temperature: ask.temperature,
                max_tokens: max_tokens(args, piece.seconds()),
                seed,
            };
            // A piece's transcript follows the last's past a space.
            let mut lead = !all.text.is_empty();
            let heard = program
                .transcribe(&piece, language, context, sampling, &mut |text| {
                    if std::mem::take(&mut lead) {
                        on_text(" ");
                    }
                    on_text(text);
                })
                .await?;
            if !heard.text.is_empty() {
                if !all.text.is_empty() {
                    all.text.push(' ');
                }
                all.text.push_str(&heard.text);
            }
            all.language = all.language.or(heard.language);
            all.tokens.extend(heard.tokens);
        }
        Ok(all)
    };
    if ask.stream {
        let mut sse =
            Response::sse().map_err(|_| ApiError::openai_server("the host opens no stream"))?;
        let heard = hear(&mut |piece| {
            sse.send_json(None, &format::delta(piece));
        })
        .await
        .map_err(ApiError::openai_server)?;
        sse.send_json(None, &format::done(&transcript(heard)));
        return Ok(sse.finish());
    }
    let heard = hear(&mut |_| {}).await.map_err(ApiError::openai_server)?;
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
    fn a_transcript_writes_by_the_clip_unless_the_route_says() {
        assert_eq!(max_tokens(&Args::default(), 10.0), 192);
        let args: Args = serde_json::from_str(r#"{"max_tokens": 50}"#).unwrap();
        assert_eq!(max_tokens(&args, 10.0), 50);
        assert!(serde_json::from_str::<Args>(r#"{"max_token": 50}"#).is_err());
    }
}
