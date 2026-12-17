//! OpenAI's transcription and translation requests, read from their
//! `multipart/form-data` bodies: `file`, `model`, `language` (transcriptions
//! only), `prompt`, `response_format`, `temperature`,
//! `timestamp_granularities[]` and `stream`. A field OpenAI documents and
//! this driver cannot honour is refused by name, never ignored.

use compat::ApiError;
use compat::multipart::{Form, Part, Source};

/// What the audio is turned into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    /// Text in the language spoken.
    Transcribe,
    /// English text.
    Translate,
}

impl Task {
    pub fn name(self) -> &'static str {
        match self {
            Task::Transcribe => "transcribe",
            Task::Translate => "translate",
        }
    }
}

/// `response_format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Json,
    Text,
    Srt,
    Vtt,
    VerboseJson,
}

impl Format {
    fn of(name: &str) -> Result<Format, ApiError> {
        Ok(match name {
            "json" => Format::Json,
            "text" => Format::Text,
            "srt" => Format::Srt,
            "vtt" => Format::Vtt,
            "verbose_json" => Format::VerboseJson,
            other => {
                return Err(ApiError::openai(
                    format!(
                        "`{other}` is no response_format: it is one of json, text, srt, vtt and verbose_json"
                    ),
                    Some("response_format"),
                ));
            }
        })
    }
}

/// A transcription or translation request.
#[derive(Clone, Debug, PartialEq)]
pub struct Transcription {
    pub task: Task,
    /// The audio file: where it sits in the request's body, never read in.
    pub file: Part,
    pub model: Option<String>,
    /// The spoken language as sent (ISO-639-1, as OpenAI asks, or a name).
    pub language: Option<String>,
    /// Text the transcript continues or whose spelling it follows.
    pub prompt: Option<String>,
    pub format: Format,
    pub temperature: f32,
    pub stream: bool,
}

/// The request of `task` in `body`, a form of `content_type`.
pub fn parse<S: Source + ?Sized>(
    task: Task,
    content_type: &str,
    body: &S,
) -> Result<Transcription, ApiError> {
    let form = Form::parse(content_type, body)?;
    let text = |name: &'static str| -> Result<Option<String>, ApiError> {
        Ok(form
            .text(name)
            .map_err(|e| ApiError::openai(e.0, Some(name)))?
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty()))
    };

    let file = form
        .part("file")
        .ok_or_else(|| ApiError::openai("the form sends no `file`", Some("file")))?;
    if file.len == 0 {
        return Err(ApiError::openai("the `file` is empty", Some("file")));
    }
    let format = match text("response_format")? {
        Some(name) => Format::of(&name)?,
        None => Format::Json,
    };
    let temperature = match text("temperature")? {
        None => 0.0,
        Some(t) => match t.parse::<f32>() {
            Ok(t) if (0.0..=1.0).contains(&t) => t,
            _ => {
                return Err(ApiError::openai(
                    format!("temperature `{t}` is not a number from 0 to 1"),
                    Some("temperature"),
                ));
            }
        },
    };
    let stream = match text("stream")?.as_deref() {
        None | Some("false") => false,
        Some("true") => true,
        Some(other) => {
            return Err(ApiError::openai(
                format!("stream `{other}` is neither true nor false"),
                Some("stream"),
            ));
        }
    };
    if stream && !matches!(format, Format::Json | Format::Text) {
        return Err(ApiError::openai(
            "a stream is sent as json or text deltas: srt, vtt and verbose_json are whole files",
            Some("stream"),
        ));
    }
    for granularity in form
        .all("timestamp_granularities[]")
        .chain(form.all("timestamp_granularities"))
    {
        let name = form
            .text_of(granularity)
            .map_err(|e| ApiError::openai(e.0, Some("timestamp_granularities")))?;
        match name.trim() {
            "segment" if format == Format::VerboseJson => {}
            "segment" | "word" if format != Format::VerboseJson => {
                return Err(ApiError::openai(
                    "timestamp_granularities asks for response_format verbose_json",
                    Some("timestamp_granularities"),
                ));
            }
            "word" => {
                return Err(ApiError::openai(
                    "word timestamps are not read here: only segment",
                    Some("timestamp_granularities"),
                ));
            }
            other => {
                return Err(ApiError::openai(
                    format!("`{other}` is no timestamp granularity: it is word or segment"),
                    Some("timestamp_granularities"),
                ));
            }
        }
    }
    Ok(Transcription {
        task,
        file: file.clone(),
        model: text("model")?,
        // A translation's language is English: what is spoken is found.
        language: match task {
            Task::Transcribe => text("language")?,
            Task::Translate => None,
        },
        prompt: text("prompt")?,
        format,
        temperature,
        stream,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TYPE: &str = "multipart/form-data; boundary=b";

    fn form(fields: &[(&str, &str)]) -> Vec<u8> {
        let mut out = String::new();
        for (name, value) in fields {
            if *name == "file" {
                out.push_str(&format!(
                    "--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n{value}\r\n"
                ));
            } else {
                out.push_str(&format!(
                    "--b\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
                ));
            }
        }
        out.push_str("--b--\r\n");
        out.into_bytes()
    }

    #[test]
    fn a_whole_transcription_request_reads_every_field() {
        let body = form(&[
            ("file", "RIFF"),
            ("model", "qwen3-asr"),
            ("language", "en"),
            ("prompt", "Pie, Inkling"),
            ("response_format", "verbose_json"),
            ("temperature", "0.2"),
            ("timestamp_granularities[]", "segment"),
        ]);
        let req = parse(Task::Transcribe, TYPE, body.as_slice()).unwrap();
        let file = &body[req.file.offset as usize..][..req.file.len as usize];
        assert_eq!(file, b"RIFF");
        assert_eq!(req.file.filename.as_deref(), Some("a.wav"));
        assert_eq!(req.model.as_deref(), Some("qwen3-asr"));
        assert_eq!(req.language.as_deref(), Some("en"));
        assert_eq!(req.prompt.as_deref(), Some("Pie, Inkling"));
        assert_eq!(req.format, Format::VerboseJson);
        assert_eq!(req.temperature, 0.2);
        assert!(!req.stream);
    }

    #[test]
    fn the_defaults_are_openais() {
        let body = form(&[("file", "x")]);
        let req = parse(Task::Transcribe, TYPE, body.as_slice()).unwrap();
        assert_eq!(req.format, Format::Json);
        assert_eq!(req.temperature, 0.0);
        assert_eq!((req.language, req.prompt, req.model), (None, None, None));
    }

    #[test]
    fn a_translation_takes_no_language() {
        let body = form(&[
            ("file", "x"),
            ("language", "fr"),
            ("response_format", "text"),
        ]);
        let req = parse(Task::Translate, TYPE, body.as_slice()).unwrap();
        assert_eq!(req.task, Task::Translate);
        assert_eq!(req.language, None);
        assert_eq!(req.format, Format::Text);
    }

    #[test]
    fn what_cannot_be_honoured_is_refused_by_name() {
        let refused = |fields: &[(&str, &str)]| {
            parse(Task::Transcribe, TYPE, form(fields).as_slice()).unwrap_err()
        };
        assert_eq!(refused(&[("model", "m")]).param(), Some("file"));
        assert_eq!(refused(&[("file", "")]).param(), Some("file"));
        assert_eq!(
            refused(&[("file", "x"), ("response_format", "mp3")]).param(),
            Some("response_format")
        );
        assert_eq!(
            refused(&[("file", "x"), ("temperature", "1.5")]).param(),
            Some("temperature")
        );
        assert_eq!(
            refused(&[("file", "x"), ("timestamp_granularities[]", "segment")]).param(),
            Some("timestamp_granularities")
        );
        let word = refused(&[
            ("file", "x"),
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
        ]);
        assert!(word.message().contains("word timestamps"));
        assert_eq!(
            refused(&[
                ("file", "x"),
                ("stream", "true"),
                ("response_format", "srt")
            ])
            .param(),
            Some("stream")
        );
        let not_a_form = parse(Task::Transcribe, "application/json", &b"{}"[..]).unwrap_err();
        assert_eq!(not_a_form.status, 400);
    }

    #[test]
    fn a_stream_of_text_is_taken() {
        let body = form(&[
            ("file", "x"),
            ("stream", "true"),
            ("response_format", "text"),
        ]);
        assert!(
            parse(Task::Transcribe, TYPE, body.as_slice())
                .unwrap()
                .stream
        );
    }
}
