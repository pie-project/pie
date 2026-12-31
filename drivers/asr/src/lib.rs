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
//! longest the model hears is heard a piece at a time ([`cut`]), or, where
//! its segments are asked of a model that times them, a window at a time
//! ([`windows`]). A model that says who speaks ([`speakers`]) numbers them
//! within a pass, so a clip past its longest is refused.
//!
//! The route's args: `max_tokens`, the most a pass of a transcript writes
//! (by default the model's `meta.transcribe.cap`); `chunks_a_pass`, the log-mel
//! chunks one convolution pass takes (at most the model's
//! `meta.audio.chunks_a_pass` and what its stem seats, else 1).

pub mod align;
pub mod attended;
pub mod cap;
pub mod ctc;
pub mod cut;
pub mod ear;
pub mod format;
pub mod request;
pub mod speakers;
pub mod transcriber;
pub mod transducer;
pub mod windows;

use compat::ApiError;
use format::Transcript;
use inferlet::media::Audio;
use inferlet::serve::Method;
use inferlet::{Request, Response};
use request::{Format, Task, Transcription};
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
    let body = compat::incoming::whole(&req).await?;
    let content_type = req.header("content-type").unwrap_or_default();
    let ask = request::parse(task, content_type, &body)?;
    let file = ask.file.blob(&body)?;
    compat::models::serve(ask.model.as_deref(), &serde_json::Value::Null)
        .map_err(ApiError::openai_no_model)?;
    answer(&ask, &file, &args).await
}

async fn answer(
    ask: &Transcription,
    file: &inferlet::serve::Blob,
    args: &Args,
) -> Result<Response, ApiError> {
    let program = transcriber::Transcriber::bind(args.chunks_a_pass).map_err(|why| {
        ApiError::openai_unservable(format!(
            "this model has no speech program the asr driver reads: {why}"
        ))
    })?;
    let clip = Audio::decode(file).map_err(|why| ApiError::openai(why, Some("file")))?;
    if ask.task == Task::Translate && !program.translates() {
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
    if ask.words && !program.times_words() {
        return Err(ApiError::openai(
            "this model times no words: only segment",
            Some("timestamp_granularities"),
        ));
    }
    if let Some(mode) = &ask.mode
        && !program.modes().contains(&mode.as_str())
    {
        let modes = match program.modes()[..] {
            [] => "it writes a transcript one way".to_string(),
            ref modes => format!("it is one of {}", modes.join(", ")),
        };
        return Err(ApiError::openai(
            format!("`{mode}` is no transcript_mode of this model: {modes}"),
            Some("transcript_mode"),
        ));
    }
    let wanted = transcriber::Wanted {
        mode: ask.mode.as_deref(),
        words: ask.words,
        segments: ask.segments && !matches!(ask.format, Format::Json | Format::Text),
        task: ask.task,
    };
    let duration = clip.seconds();
    let seed = seed();
    let context = ask.prompt.as_deref().unwrap_or_default();

    let language = language.as_deref();
    // The longest piece the context holds beside the prompt; a clip that
    // does not fit beside it at all is the prompt's to shorten.
    let context_bound = program
        .context_seconds(&clip, context, language, args.max_tokens)
        .map_err(|why| ApiError::openai(why, Some("prompt")))?;
    let longest = cut::Span::bound(program.seated_seconds(&clip), context_bound)
        .map_err(ApiError::openai_server)?
        .and_then(|span| span.limit());
    if let Some(longest) = longest.filter(|s| program.names_speakers() && duration > *s) {
        return Err(ApiError::openai(
            format!(
                "[context_length_exceeded] this model numbers a clip's speakers within one pass, \
                 and one pass here hears at most {longest:.0} s: the clip is {duration:.1} s"
            ),
            Some("file"),
        ));
    }
    let transcript = |heard: transcriber::Heard| Transcript {
        text: heard.text,
        language: heard.language,
        duration,
        tokens: heard.tokens,
        temperature: ask.temperature,
        segments: ask.segments,
        words: ask.words.then_some(heard.words),
        cues: heard.segments,
    };
    let a_second = f64::from(clip.length()) / duration.max(f64::MIN_POSITIVE);
    // Each piece of the clip heard on its own, the whole where it is one.
    let hear = async |live: bool, on_text: &mut dyn FnMut(&str)| -> Result<Hearing, String> {
        let whole = 0..clip.length() as usize;
        let span = cut::Span::bound(program.seated_seconds(&clip), context_bound)?;
        let read = |start: usize, len: usize| clip.samples(start as u32, len as u32);
        let pieces = match &span {
            _ if program.follows(wanted) => vec![whole.clone()],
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
                        .transcribe(&clip, language, context, wanted, sampling, say)
                        .await;
                }
                let audio = clip.piece(piece.start as u32, piece.len() as u32)?;
                let mut heard = program
                    .transcribe(&audio, language, context, wanted, sampling, say)
                    .await?;
                // Its words' times are of the whole clip.
                let before = piece.start as f64 / a_second;
                for word in &mut heard.words {
                    word.start += before;
                    word.end += before;
                }
                for segment in &mut heard.segments {
                    segment.seek += before;
                    segment.start += before;
                    segment.end += before;
                }
                Ok(heard)
            },
            |piece, capped| match &span {
                Some(span) if !program.names_speakers() => span.halves(piece, capped, read),
                _ => Ok(None),
            },
            on_text,
        )
        .await
    };
    // A piece kept short of its audio is said, on stderr (the worker's log,
    // under the request) and, where the headers are yet to go, in one.
    let said_cut = |cuts: &[Cut]| -> Option<String> {
        let value = format::cut(cuts, a_second)?;
        eprintln!("{}: {value}", format::CUT);
        Some(value)
    };
    if ask.stream {
        let mut sse =
            Response::sse().map_err(|_| ApiError::openai_server("the host opens no stream"))?;
        let heard = hear(true, &mut |piece| {
            sse.send_json(None, &format::delta(piece));
        })
        .await;
        // Failed once open: its status is out, so the stream ends with the
        // error's event ([`format::failed`]), never a whole answer.
        let hearing = match heard {
            Ok(hearing) => hearing,
            Err(why) => {
                let error = ApiError::openai_server(why);
                eprintln!("a streamed transcript failed: {}", error.message());
                sse.send_json(None, &format::failed(&error));
                return Ok(sse.finish());
            }
        };
        said_cut(&hearing.cuts);
        match kept_short(&hearing, a_second) {
            Some(event) => sse.send_json(None, &event),
            None => sse.send_json(None, &format::done(&transcript(hearing.heard))),
        }
        return Ok(sse.finish());
    }
    let hearing = hear(false, &mut |_| {})
        .await
        .map_err(ApiError::openai_server)?;
    let mut headers = Vec::new();
    if let Some(value) = said_cut(&hearing.cuts) {
        headers.push((format::CUT.to_string(), value));
    }
    let (content_type, body) = format::body(ask.task, ask.format, &transcript(hearing.heard));
    headers.push(("content-type".to_string(), content_type.to_string()));
    Ok(Response::bytes(200, &headers, &body))
}

/// The event a stream of `hearing` ends with in place of its transcript
/// where any piece of it was kept short of its audio, in one piece or
/// several; none where all of it was heard. Whether the same request
/// without streaming hears more is said: only a lone piece sent as it was
/// written, long enough to halve ([`cut::SHORTEST`] seconds of
/// `a_second` samples).
fn kept_short(hearing: &Hearing, a_second: f64) -> Option<serde_json::Value> {
    let said = format::cut(&hearing.cuts, a_second)?;
    if hearing.cuts.iter().all(|cut| cut.tokens == 0) {
        return Some(format::cut_short(
            &format!("{said}: too short a clip for this model to write a token"),
            false,
        ));
    }
    let again = hearing.live
        && matches!(&hearing.cuts[..], [cut] if cut.piece.len() as f64 >= cut::SHORTEST * a_second);
    Some(format::cut_short(&said, again))
}

/// A piece of a clip kept short of its audio: its pass stopped for want of
/// room after `tokens` tokens, and it was too short to halve (or, live,
/// its text already sent).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    pub piece: Range<usize>,
    pub tokens: usize,
}

/// A clip as [`hear_all`] heard it: its transcript, the pieces of it kept
/// short of their audio, and whether its text went out as it was written.
pub struct Hearing {
    pub heard: Heard,
    pub cuts: Vec<Cut>,
    pub live: bool,
}

/// The transcript of a clip heard as `pieces`, each by `transcribe`, its
/// text to `on_text`. A piece whose pass stopped for want of room is heard
/// again as the two `halves` of it, where there are two, so its text goes
/// out once it is finished. `live`, a clip heard in one piece (a stream of
/// it) sends its text as it is written instead; where that piece then
/// stops for want of room, what was sent stands, and it is among the
/// `cuts`, as is a piece too short to halve. A stream of a clip in several
/// pieces goes a piece at a time.
async fn hear_all(
    pieces: Vec<Range<usize>>,
    live: bool,
    mut transcribe: impl AsyncFnMut(Range<usize>, &mut dyn FnMut(&str)) -> Result<Heard, String>,
    mut halves: impl FnMut(Range<usize>, bool) -> Result<Option<(Range<usize>, Range<usize>)>, String>,
    on_text: &mut dyn FnMut(&str),
) -> Result<Hearing, String> {
    let cut = |piece: &Range<usize>, heard: &Heard| {
        heard.capped.then(|| Cut {
            piece: piece.clone(),
            tokens: heard.tokens.len(),
        })
    };
    if live && let [piece] = &pieces[..] {
        let heard = transcribe(piece.clone(), on_text).await?;
        return Ok(Hearing {
            cuts: cut(piece, &heard).into_iter().collect(),
            heard,
            live: true,
        });
    }
    let mut pending: VecDeque<_> = pieces.into();
    let mut all: Option<Heard> = None;
    let mut cuts = Vec::new();
    while let Some(piece) = pending.pop_front() {
        let mut said = String::new();
        let heard = transcribe(piece.clone(), &mut |text| said.push_str(text)).await?;
        if let Some((first, second)) = halves(piece.clone(), heard.capped)? {
            pending.push_front(second);
            pending.push_front(first);
            continue;
        }
        cuts.extend(cut(&piece, &heard));
        let Some(all) = all.as_mut() else {
            on_text(&said);
            all = Some(heard);
            continue;
        };
        if !said.is_empty() {
            on_text(between(&all.text, &said));
            on_text(&said);
        }
        if !heard.text.is_empty() {
            let space = between(&all.text, &heard.text);
            all.text.push_str(space);
            all.text.push_str(&heard.text);
        }
        all.words.extend(heard.words);
        all.segments.extend(heard.segments);
        all.language = all.language.take().or(heard.language);
        all.tokens.extend(heard.tokens);
        all.capped |= heard.capped;
    }
    Ok(Hearing {
        heard: all.ok_or("a clip of no pieces")?,
        cuts,
        live: false,
    })
}

/// What parts a piece's transcript from the one before it: a space, but
/// where there is none or its script writes none.
fn between(before: &str, after: &str) -> &'static str {
    let unspaced = |c: Option<char>| {
        c.is_some_and(|c| {
            align::unspaced(c) || matches!(c, '\u{3000}'..='\u{303f}' | '\u{ff00}'..='\u{ffef}')
        })
    };
    let joined = before.is_empty()
        || unspaced(before.chars().next_back()) && unspaced(after.trim_start().chars().next());
    if joined { "" } else { " " }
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
    fn a_stream_kept_short_in_any_piece_ends_with_its_cut() {
        let message = |event: Option<serde_json::Value>| {
            event.map(|e| e["error"]["message"].as_str().unwrap().to_string())
        };
        let hearing = |cuts: Vec<Cut>, live| Hearing {
            heard: heard("words", !cuts.is_empty()),
            cuts,
            live,
        };
        // 10 samples a second. Two pieces, the second kept short: the
        // stream does not end as if all were heard.
        let two = hearing(
            vec![Cut {
                piece: 60..90,
                tokens: 7,
            }],
            false,
        );
        let said = message(kept_short(&two, 10.0)).expect("a cut is sent");
        assert!(said.contains("start=6.00s length=3.00s tokens=7"), "{said}");
        assert!(!said.contains("without streaming"), "{said}");
        // A lone piece under 10 s is not halved without streaming either.
        let short = hearing(
            vec![Cut {
                piece: 0..3,
                tokens: 0,
            }],
            true,
        );
        let said = message(kept_short(&short, 10.0)).expect("a cut is sent");
        assert!(!said.contains("without streaming"), "{said}");
        assert!(said.contains("too short a clip for this model"), "{said}");
        // A lone piece of 10 s or more is.
        let long = hearing(
            vec![Cut {
                piece: 0..100,
                tokens: 90,
            }],
            true,
        );
        let said = message(kept_short(&long, 10.0)).expect("a cut is sent");
        assert!(said.contains("without streaming"), "{said}");
        // All heard: the transcript ends it.
        assert_eq!(kept_short(&hearing(Vec::new(), false), 10.0), None);
    }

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
            text: text.to_string(),
            tokens: vec![0; text.split(' ').count()],
            capped,
            ..Heard::default()
        }
    }

    /// What `hear_all` sends and hears of `pieces`, `live` or not, where a
    /// piece of 100 samples or more stops for want of room and halves.
    fn run(pieces: Vec<Range<usize>>, live: bool) -> (Vec<String>, Hearing) {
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

    /// A piece that fills its room however short is halved down to the
    /// shortest a piece is halved at, and no further: each kept as it is,
    /// and said to be cut.
    #[test]
    fn a_piece_that_always_stops_for_want_of_room_is_halved_to_the_shortest() {
        let span = cut::Span {
            rate: 10,
            largest: Some(30.0),
            seated: None,
            context: None,
        };
        let clip = vec![1.0f32; 300];
        let read = |start: usize, len: usize| Ok(clip[start..start + len].to_vec());
        let heard = std::cell::Cell::new(0);
        let transcribe = async |piece: Range<usize>, _: &mut dyn FnMut(&str)| {
            heard.set(heard.get() + 1);
            Ok(super::tests::heard(&format!("w{}", piece.start), true))
        };
        let halves = |piece, capped| span.halves(piece, capped, read);
        let all = ready(hear_all(
            std::iter::once(0..300).collect(),
            false,
            transcribe,
            halves,
            &mut |_| {},
        ))
        .unwrap();
        let shortest = (cut::SHORTEST * 10.0) as usize;
        let kept: Vec<_> = all.cuts.iter().map(|c| c.piece.clone()).collect();
        assert_eq!(kept, [0..75, 75..150, 150..225, 225..300]);
        assert!(
            kept.iter()
                .all(|p| p.len() < shortest && p.len() >= shortest / 2)
        );
        // 300 heard, its two halves, and their four.
        assert_eq!(heard.get(), 7);
    }

    #[test]
    fn a_streamed_lone_clip_sends_its_text_before_its_pass_ends() {
        let (log, all) = run(std::iter::once(0..50).collect(), true);
        assert_eq!(log, ["w0-50", "end w0-50"]);
        assert!(all.live && all.cuts.is_empty());
        // Stopped for want of room: what was sent stands, and says so.
        let (log, all) = run(std::iter::once(0..120).collect(), true);
        assert_eq!(log, ["w0-120", "end w0-120"]);
        assert_eq!(
            all.cuts,
            [Cut {
                piece: 0..120,
                tokens: 1
            }]
        );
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
        assert_eq!(all.heard.text, "w0-60 w60-120");
        assert!(all.cuts.is_empty() && !all.live);
        // A stream of several pieces goes a piece at a time, halved alike.
        let (log, all) = run(vec![0..40, 40..240], true);
        assert_eq!(all.heard.text, "w0-40 w40-90 w90-140 w140-190 w190-240");
        assert_eq!(log.iter().filter(|l| !l.starts_with("end")).count(), 9);
    }
}
