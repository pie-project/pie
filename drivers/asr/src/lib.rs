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
//! The route's args: `max_tokens`, the most a pass of a transcript writes
//! (by default the model's `meta.transcribe.cap`); `chunks_a_pass`, the log-mel
//! chunks one convolution pass takes (by default the model's
//! `meta.audio.chunks_a_pass`, else 1).

pub mod attended;
pub mod cap;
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
use std::collections::VecDeque;
use std::ops::Range;
use transcriber::Heard;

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
    let hear = async |live: bool, on_text: &mut dyn FnMut(&str)| -> Result<Heard, String> {
        let whole = 0..clip.length() as usize;
        let span = cut::Span::bound(
            program.seated_seconds(&clip),
            program.context_seconds(context, language, args.max_tokens),
        )?;
        let read = |start: usize, len: usize| clip.samples(start as u32, len as u32);
        let pieces = match &span {
            Some(span) => span.pieces(whole.len(), read)?,
            None => vec![whole.clone()],
        };
        let sampling = transcriber::Sampling {
            temperature: ask.temperature,
            max_tokens: args.max_tokens,
            seed,
        };
        hear_all(
            pieces,
            live,
            async |piece: Range<usize>, say: &mut dyn FnMut(&str)| {
                if piece == whole {
                    return program
                        .transcribe(&clip, language, context, sampling, say)
                        .await;
                }
                let audio = clip.piece(piece.start as u32, piece.len() as u32)?;
                program
                    .transcribe(&audio, language, context, sampling, say)
                    .await
            },
            |piece, capped| match &span {
                Some(span) => span.halves(piece, capped, read),
                None => Ok(None),
            },
            on_text,
        )
        .await
    };
    if ask.stream {
        let mut sse =
            Response::sse().map_err(|_| ApiError::openai_server("the host opens no stream"))?;
        let heard = hear(true, &mut |piece| {
            sse.send_json(None, &format::delta(piece));
        })
        .await
        .map_err(ApiError::openai_server)?;
        if heard.capped {
            sse.send_json(None, &format::cut_short(heard.tokens.len()));
        } else {
            sse.send_json(None, &format::done(&transcript(heard)));
        }
        return Ok(sse.finish());
    }
    let heard = hear(false, &mut |_| {})
        .await
        .map_err(ApiError::openai_server)?;
    let (content_type, body) = format::body(ask.task, ask.format, &transcript(heard));
    Ok(Response::bytes(
        200,
        &[("content-type".to_string(), content_type.to_string())],
        &body,
    ))
}

/// The transcript of a clip heard as `pieces`, each by `transcribe`, its
/// text to `on_text`. A piece whose pass stopped for want of room is heard
/// again as the two `halves` of it, where there are two, so its text goes
/// out once it is finished. `live`, a clip heard in one piece (a stream of
/// it) sends its text as it is written instead; where that piece then
/// stops for want of room, what was sent stands, and the transcript says
/// it is `capped`. A stream of a clip in several pieces goes a piece at a
/// time.
async fn hear_all(
    pieces: Vec<Range<usize>>,
    live: bool,
    mut transcribe: impl AsyncFnMut(Range<usize>, &mut dyn FnMut(&str)) -> Result<Heard, String>,
    mut halves: impl FnMut(Range<usize>, bool) -> Result<Option<(Range<usize>, Range<usize>)>, String>,
    on_text: &mut dyn FnMut(&str),
) -> Result<Heard, String> {
    if live && let [piece] = &pieces[..] {
        return transcribe(piece.clone(), on_text).await;
    }
    let mut pending: VecDeque<_> = pieces.into();
    let mut all: Option<Heard> = None;
    while let Some(piece) = pending.pop_front() {
        let mut said = String::new();
        let heard = transcribe(piece.clone(), &mut |text| said.push_str(text)).await?;
        if let Some((first, second)) = halves(piece, heard.capped)? {
            pending.push_front(second);
            pending.push_front(first);
            continue;
        }
        let Some(all) = all.as_mut() else {
            on_text(&said);
            all = Some(heard);
            continue;
        };
        // A piece's transcript follows the last's past a space.
        if !said.is_empty() {
            if !all.text.is_empty() {
                on_text(" ");
            }
            on_text(&said);
        }
        if !heard.text.is_empty() {
            if !all.text.is_empty() {
                all.text.push(' ');
            }
            all.text.push_str(&heard.text);
        }
        all.language = all.language.take().or(heard.language);
        all.tokens.extend(heard.tokens);
        all.capped |= heard.capped;
    }
    all.ok_or_else(|| "a clip of no pieces".to_string())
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
    fn a_route_states_its_args_by_name() {
        assert_eq!(Args::default().max_tokens, None);
        let args: Args = serde_json::from_str(r#"{"max_tokens": 50}"#).unwrap();
        assert_eq!(args.max_tokens, Some(50));
        assert!(serde_json::from_str::<Args>(r#"{"max_token": 50}"#).is_err());
    }

    /// `future`'s output, where it is ready at its first poll (as a fake
    /// transcriber's is).
    fn ready<F: Future>(future: F) -> F::Output {
        let mut future = std::pin::pin!(future);
        let waker = std::task::Waker::noop();
        match future
            .as_mut()
            .poll(&mut std::task::Context::from_waker(waker))
        {
            std::task::Poll::Ready(out) => out,
            std::task::Poll::Pending => panic!("a fake transcriber is ready at once"),
        }
    }

    fn heard(text: &str, capped: bool) -> Heard {
        Heard {
            language: None,
            text: text.to_string(),
            tokens: vec![0; text.split(' ').count()],
            capped,
        }
    }

    /// What `hear_all` sends and hears of `pieces`, `live` or not, where a
    /// piece of 100 samples or more stops for want of room and halves.
    fn run(pieces: Vec<Range<usize>>, live: bool) -> (Vec<String>, Heard) {
        let log = std::cell::RefCell::new(Vec::new());
        let transcribe = async |piece: Range<usize>, say: &mut dyn FnMut(&str)| {
            let text = format!("w{}-{}", piece.start, piece.end);
            say(&text);
            log.borrow_mut().push(format!("end {text}"));
            Ok(heard(&text, piece.len() >= 100))
        };
        let halves = |piece: Range<usize>, capped: bool| {
            let middle = piece.start + piece.len() / 2;
            Ok((capped && piece.len() >= 100).then_some((piece.start..middle, middle..piece.end)))
        };
        let all = ready(hear_all(pieces, live, transcribe, halves, &mut |text| {
            log.borrow_mut().push(text.to_string())
        }))
        .unwrap();
        (log.into_inner(), all)
    }

    #[test]
    fn a_streamed_lone_clip_sends_its_text_before_its_pass_ends() {
        let (log, all) = run(std::iter::once(0..50).collect(), true);
        assert_eq!(log, ["w0-50", "end w0-50"]);
        assert!(!all.capped);
        // Stopped for want of room: what was sent stands, and says so.
        let (log, all) = run(std::iter::once(0..120).collect(), true);
        assert_eq!(log, ["w0-120", "end w0-120"]);
        assert!(all.capped);
    }

    #[test]
    fn a_piece_stopped_for_want_of_room_is_heard_again_in_halves() {
        // Not streamed: the lone clip's pass stopped short, so its halves
        // are heard, and only theirs is sent.
        let (log, all) = run(std::iter::once(0..120).collect(), false);
        assert_eq!(
            log,
            [
                "end w0-120",
                "end w0-60",
                "w0-60",
                "end w60-120",
                " ",
                "w60-120"
            ]
        );
        assert_eq!(all.text, "w0-60 w60-120");
        assert!(!all.capped);
        // A stream of several pieces goes a piece at a time, halved alike.
        let (log, all) = run(vec![0..40, 40..240], true);
        assert_eq!(all.text, "w0-40 w40-90 w90-140 w140-190 w190-240");
        assert_eq!(log.iter().filter(|l| !l.starts_with("end")).count(), 9);
    }
}
