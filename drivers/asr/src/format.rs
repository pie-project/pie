//! A transcript as OpenAI answers it, in each `response_format`, and the
//! events of a streamed one.
//!
//! `srt`, `vtt` and `verbose_json` carry a cue for each segment the model
//! timed. The transcript of one that times none is one segment spanning the
//! clip: what is known, never an invented split.
//! `verbose_json` times each word too where it is asked and the model does
//! ([`crate::align`]).

use crate::align::Word;
use crate::request::{Format, Task};
use serde_json::json;

/// A run of a transcript, the seconds of the clip it is spoken from and to,
/// and how the model wrote it, where it says.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<u32>,
    /// The second its window opens at.
    pub seek: f64,
    pub temperature: f32,
    pub written: Option<Written>,
    /// Who speaks it, where the model says.
    pub speaker: Option<String>,
}

/// How likely and how repetitive a window's transcript is, and how likely
/// the window is to hold no speech.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Written {
    pub avg_logprob: f64,
    pub compression_ratio: f64,
    pub no_speech_prob: f64,
}

/// What the model heard.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transcript {
    pub text: String,
    /// The spoken language's English name, where the model states it.
    pub language: Option<String>,
    /// The clip's length, in seconds.
    pub duration: f64,
    /// The tokens of the text.
    pub tokens: Vec<u32>,
    /// The temperature it was sampled at.
    pub temperature: f32,
    /// Whether `verbose_json` states its segments.
    pub segments: bool,
    /// Its words' times, where they are asked.
    pub words: Option<Vec<Word>>,
    /// The segments the model timed.
    pub cues: Vec<Segment>,
}

impl Transcript {
    /// Its segments: those the model timed, else one spanning the clip.
    fn segments(&self) -> Vec<Segment> {
        if !self.cues.is_empty() || self.text.trim().is_empty() {
            return self.cues.clone();
        }
        vec![Segment {
            end: self.duration,
            text: self.text.clone(),
            tokens: self.tokens.clone(),
            temperature: self.temperature,
            ..Segment::default()
        }]
    }

    /// Its cues as a subtitle file writes them, `numbered` or not, the
    /// fraction of a second past `sep`.
    fn subtitles(&self, sep: char, numbered: bool) -> String {
        let mut out = String::new();
        for (i, cue) in self.segments().iter().enumerate() {
            if numbered {
                out.push_str(&format!("{}\n", i + 1));
            }
            let speaker = cue.speaker.as_ref().map(|s| format!("[{s}] "));
            out.push_str(&format!(
                "{} --> {}\n{}{}\n\n",
                timestamp(cue.start, sep),
                timestamp(cue.end, sep),
                speaker.unwrap_or_default(),
                // An arrow in the text would read as a cue's times.
                cue.text.trim().replace("-->", "->"),
            ));
        }
        out
    }
}

/// `seconds` as `HH:MM:SS<sep>mmm`.
fn timestamp(seconds: f64, sep: char) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    let (h, m, s, ms) = (ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000);
    format!("{h:02}:{m:02}:{s:02}{sep}{ms:03}")
}

/// The usage OpenAI states for audio billed by length.
fn usage(t: &Transcript) -> serde_json::Value {
    json!({"type": "duration", "seconds": t.duration.ceil() as u64})
}

/// The response body of `t` in `format`, and its content type.
pub fn body(task: Task, format: Format, t: &Transcript) -> (&'static str, Vec<u8>) {
    let text = t.text.trim();
    match format {
        Format::Json => (
            "application/json",
            json!({"text": text, "usage": usage(t)})
                .to_string()
                .into_bytes(),
        ),
        Format::Text => (
            "text/plain; charset=utf-8",
            format!("{text}\n").into_bytes(),
        ),
        Format::Srt => ("application/x-subrip", t.subtitles(',', true).into_bytes()),
        Format::Vtt => (
            "text/vtt; charset=utf-8",
            format!("WEBVTT\n\n{}", t.subtitles('.', false)).into_bytes(),
        ),
        Format::VerboseJson => {
            let language = match task {
                Task::Translate => Some("english".to_string()),
                Task::Transcribe => t.language.as_ref().map(|l| l.to_lowercase()),
            };
            let mut body = json!({
                "task": task.name(),
                "language": language,
                "duration": t.duration,
                "text": text,
            });
            // Whole hundredths of a second: past them is float noise.
            let hundredths = |s: f64| (s * 100.0).round() / 100.0;
            if let Some(words) = &t.words {
                body["words"] = (words.iter())
                    .map(|w| {
                        json!({
                            "word": w.word,
                            "start": hundredths(w.start),
                            "end": hundredths(w.end),
                        })
                    })
                    .collect();
            }
            if t.segments {
                body["segments"] = (t.segments().iter().enumerate())
                    .map(|(id, cue)| {
                        let mut segment = json!({
                            "id": id,
                            "seek": (cue.seek * 100.0).round() as u64,
                            "start": hundredths(cue.start),
                            "end": hundredths(cue.end),
                            "text": cue.text.trim(),
                            "tokens": cue.tokens,
                            "temperature": cue.temperature,
                        });
                        if let Some(speaker) = &cue.speaker {
                            segment["speaker"] = speaker.as_str().into();
                        }
                        if let Some(w) = &cue.written {
                            segment["avg_logprob"] = w.avg_logprob.into();
                            segment["compression_ratio"] = w.compression_ratio.into();
                            segment["no_speech_prob"] = w.no_speech_prob.into();
                        }
                        segment
                    })
                    .collect();
            }
            body["usage"] = usage(t);
            ("application/json", body.to_string().into_bytes())
        }
    }
}

/// A streamed transcript's next piece, a `transcript.text.delta` event.
pub fn delta(text: &str) -> serde_json::Value {
    json!({"type": "transcript.text.delta", "delta": text})
}

/// A streamed transcript's end, a `transcript.text.done` event.
pub fn done(t: &Transcript) -> serde_json::Value {
    json!({"type": "transcript.text.done", "text": t.text.trim(), "usage": usage(t)})
}

/// A stream that fails once open: the error's body as the stream's last
/// event, an `error` event as [`cut_short`] is, since its status went out
/// with the stream's first event; what failed, and whether another try may
/// land (an overloaded error), where a stream dropped says nothing.
pub fn failed(error: &compat::ApiError) -> serde_json::Value {
    json!({"type": "error", "error": error.body["error"]})
}

/// The header (and stderr line) saying a transcript was kept short of its
/// audio, one name for both.
pub const CUT: &str = "x-transcript-cut";

/// What [`CUT`] says of `cuts`, each piece's start and length in seconds
/// (`a_second` samples each) and its tokens; none where there are none.
pub fn cut(cuts: &[crate::Cut], a_second: f64) -> Option<String> {
    let said: Vec<String> = cuts
        .iter()
        .map(|c| {
            format!(
                "start={:.2}s length={:.2}s tokens={}",
                c.piece.start as f64 / a_second,
                c.piece.len() as f64 / a_second,
                c.tokens
            )
        })
        .collect();
    (!said.is_empty()).then(|| said.join("; "))
}

/// A streamed transcript kept short of its audio: `said`, what [`cut`]
/// says of its cuts; `again`, whether the same request without streaming
/// hears more of it (its one piece halved, where it is long enough).
pub fn cut_short(said: &str, again: bool) -> serde_json::Value {
    let again = if again {
        "; the same request without streaming hears that piece again in halves"
    } else {
        ""
    };
    json!({"type": "error", "error": {
        "type": "server_error",
        "code": "transcript_cut",
        "message": format!(
            "the transcript was kept short of its audio, a pass stopping at the most tokens \
             this model writes ({said}){again}"
        ),
    }})
}

/// The text a stream has yet to send: what `text` holds past `sent`, held
/// back while it ends inside a character (`U+FFFD` from a token cut mid
/// byte sequence) or past what was sent (a decode that changed its mind).
pub fn unsent<'t>(text: &'t str, sent: &str) -> Option<&'t str> {
    let rest = text.strip_prefix(sent)?;
    if rest.is_empty() || rest.ends_with('\u{fffd}') {
        return None;
    }
    Some(rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transcript_kept_short_says_where_and_at_how_many_tokens() {
        let cuts = [crate::Cut {
            piece: 16_000..136_000,
            tokens: 512,
        }];
        assert_eq!(
            cut(&cuts, 16_000.0).as_deref(),
            Some("start=1.00s length=7.50s tokens=512")
        );
        assert_eq!(cut(&[], 16_000.0), None);
    }

    fn heard() -> Transcript {
        Transcript {
            text: " Hello there.".into(),
            language: Some("English".into()),
            duration: 3725.5,
            tokens: vec![9707, 1052],
            ..Transcript::default()
        }
    }

    fn text(format: Format) -> String {
        String::from_utf8(body(Task::Transcribe, format, &heard()).1).unwrap()
    }

    #[test]
    fn subtitles_carry_the_models_cues_or_one_spanning_the_clip() {
        assert_eq!(
            text(Format::Srt),
            "1\n00:00:00,000 --> 01:02:05,500\nHello there.\n\n"
        );
        assert_eq!(
            text(Format::Vtt),
            "WEBVTT\n\n00:00:00.000 --> 01:02:05.500\nHello there.\n\n"
        );
        // A model that times its segments has a cue each.
        let cue = |start, end, text: &str| Segment {
            start,
            end,
            text: text.into(),
            ..Segment::default()
        };
        let timed = Transcript {
            cues: vec![cue(0.0, 2.5, " Hello there."), cue(2.5, 4.0, " a --> b")],
            ..heard()
        };
        assert_eq!(
            body(Task::Transcribe, Format::Srt, &timed).1,
            b"1\n00:00:00,000 --> 00:00:02,500\nHello there.\n\n\
              2\n00:00:02,500 --> 00:00:04,000\na -> b\n\n"
        );
        let silent = Transcript::default();
        assert_eq!(body(Task::Transcribe, Format::Srt, &silent).1, b"");
        assert_eq!(
            body(Task::Transcribe, Format::Vtt, &silent).1,
            b"WEBVTT\n\n"
        );
    }

    #[test]
    fn a_stream_sends_only_whole_characters_once() {
        assert_eq!(unsent("Hel", ""), Some("Hel"));
        assert_eq!(unsent("Hello", "Hel"), Some("lo"));
        assert_eq!(unsent("Hello", "Hello"), None);
        assert_eq!(unsent("caf\u{fffd}", "ca"), None);
        assert_eq!(unsent("Help", "Hello"), None);
        assert_eq!(delta("lo")["type"], "transcript.text.delta");
        assert_eq!(done(&heard())["text"], "Hello there.");
    }

    #[test]
    fn a_stream_that_fails_once_open_ends_with_its_error_event() {
        let error =
            compat::ApiError::openai_server("[tiers_full] the pool has no room for the clip");
        let event = failed(&error);
        assert_eq!(event["type"], "error");
        assert_eq!(event["error"], error.body["error"]);
    }
}
