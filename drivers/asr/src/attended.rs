//! A speech model whose decoder attends the encoder's rows, as its program
//! states it: a clip (its log-mel or its samples, as `audio.decode` hears
//! it) through `audio.conv`, those rows through `audio.encode`, and the
//! encoder's rows held as the memory every fire of the `decode` reading
//! reads beside its own tokens (the stream `memory`, one attention group of
//! two lanes). Everything of the family — how a clip lies in the stem's
//! grid, the stem's convolutions, the window a pass hears, the decoder's
//! prompt, its stops and languages — is the model's `meta`: `audio` and
//! `transcribe`.

use crate::format::unsent;
use crate::transcriber::{Heard, Lane, Sampling, after_convs, one};
use compat::seq2seq::{Attending, Pick, Readout};
use inferlet::eta::prelude::*;
use inferlet::media::Audio;
use inferlet::model;
use serde::Deserialize;
use std::collections::BTreeMap;

/// What the model's `meta` states of its hearing and its prompt.
#[derive(Clone, Debug, Deserialize)]
pub struct Meta {
    pub audio: Ear,
    pub transcribe: Prompting,
}

/// How a clip reaches the encoder.
#[derive(Clone, Debug, Deserialize)]
pub struct Ear {
    /// How a run of the clip lies in the stem's grid.
    #[serde(default)]
    pub grid: Grid,
    /// The stem's convolutions over the frames, each `[kernel, stride,
    /// padding]`.
    pub convs: Vec<[usize; 3]>,
    /// The frames one encoder pass hears, each window transcribed on its
    /// own; the whole clip where unstated.
    #[serde(default)]
    pub chunk: Option<usize>,
}

/// How a run of `len` frames of `mels` bands lies in the stem's grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Grid {
    /// A picture of bands by frames, one channel: `[mels, len, 1]`.
    #[default]
    Bands,
    /// A row of frames, the bands its channels: `[1, len, mels]`.
    Channels,
    /// The frames along the grid's depth, the bands its channels:
    /// `[len, 1, 1, mels]`.
    Depth,
}

impl Grid {
    /// Whether a run lies frame by frame, each frame's bands together.
    fn by_frame(self) -> bool {
        self != Grid::Bands
    }

    fn shape(self, mels: u32, len: u32) -> Vec<u32> {
        match self {
            Grid::Bands => vec![mels, len, 1],
            Grid::Channels => vec![1, len, mels],
            Grid::Depth => vec![len, 1, 1, mels],
        }
    }
}

/// The decoder's prompt, and how it answers.
#[derive(Clone, Debug, Deserialize)]
pub struct Prompting {
    /// The prompt's tokens, each one marker; `{language}` the language's.
    pub prompt: Vec<String>,
    /// The tokens that end the transcript.
    pub stops: Vec<String>,
    /// The languages it transcribes, by ISO-639 code.
    pub languages: BTreeMap<String, Spoken>,
    /// The language of a request that says none; where unstated, the model
    /// names it at the prompt's first `{language}`.
    #[serde(default)]
    pub default_language: Option<String>,
}

/// A language the model transcribes.
#[derive(Clone, Debug, Deserialize)]
pub struct Spoken {
    /// The marker it puts at `{language}` (none where empty).
    pub token: String,
    /// Its English name.
    pub name: String,
}

impl Prompting {
    /// The code of the language `code` (or name) names, if the model knows it.
    pub fn language(&self, code: &str) -> Option<&str> {
        let code = code.trim();
        self.languages
            .iter()
            .find(|(c, l)| c.eq_ignore_ascii_case(code) || l.name.eq_ignore_ascii_case(code))
            .map(|(c, _)| c.as_str())
    }
}

/// A prompt's token: a marker, or the language's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Piece {
    Token(u32),
    Language,
}

/// The bound model's transcriber: its readings, its meta and its markers.
pub struct Attended {
    pub meta: Meta,
    conv: Lane,
    encode: Lane,
    /// The decoder over the encoder's rows.
    decoder: Attending,
    prompt: Vec<Piece>,
    stops: Vec<u32>,
    /// Each language's marker, by its code.
    languages: BTreeMap<String, Option<u32>>,
}

impl Attended {
    /// The bound model's, where its readings hold a decoder over memory.
    pub fn bind() -> Result<Attended> {
        let decoder = Attending::of_decode()?;
        let meta: Meta = serde_json::from_value(model::meta_value()).map_err(|why| {
            format!("the model states no transcription in its meta (`audio`, `transcribe`): {why}")
        })?;
        let encode = Lane::of("audio.encode", None)?;
        let hidden = encode.width("hidden")?;
        if hidden != decoder.width() {
            return Err(format!(
                "the encoder writes {hidden} wide and the decoder's memory reads {} wide",
                decoder.width()
            ));
        }
        let spelling = &meta.transcribe;
        let prompt = spelling
            .prompt
            .iter()
            .map(|p| match p.as_str() {
                "{language}" => Ok(Piece::Language),
                marker => one(marker).map(Piece::Token),
            })
            .collect::<Result<_>>()?;
        let languages = spelling
            .languages
            .iter()
            .map(|(code, spoken)| {
                let marker = &spoken.token;
                let token = (!marker.is_empty()).then(|| one(marker)).transpose()?;
                Ok((code.clone(), token))
            })
            .collect::<Result<_>>()?;
        if let Some(code) = &spelling.default_language
            && spelling.language(code).is_none()
        {
            return Err(format!(
                "the model's default language `{code}` is none it names"
            ));
        }
        let stops: Vec<u32> = spelling
            .stops
            .iter()
            .map(|s| one(s))
            .collect::<Result<_>>()?;
        if stops.is_empty() {
            return Err(
                "the model's meta states no token that ends a transcript (`transcribe.stops`)"
                    .to_string(),
            );
        }
        Ok(Attended {
            conv: Lane::of("audio.conv", None)?,
            encode,
            decoder,
            prompt,
            stops,
            languages,
            meta,
        })
    }

    /// The encoder's rows for `len` frames of `clip` from `start`, and
    /// their count.
    async fn hear(
        &self,
        clip: &Audio,
        start: u32,
        len: u32,
        pipe: &Pipeline,
    ) -> Result<(Vec<f32>, u32)> {
        let ear = &self.meta.audio;
        let x = match ear.grid.shape(clip.mels(), len)[..] {
            [a, b, c] => Channel::seeded([a, b, c], dtype::f32),
            [a, b, c, d] => Channel::seeded([a, b, c, d], dtype::f32),
            _ => unreachable!("a grid is three or four axes"),
        };
        x.set_audio(clip, start, len, 1, ear.grid.by_frame())?;
        let steps = after_convs(&ear.convs, len as usize) as u32;
        if steps == 0 {
            return Err(format!(
                "the clip's {len} frames are fewer than the model's convolutions read"
            ));
        }
        let features = self
            .conv
            .run(model::InputAxis::Voxel, "features", x, steps, pipe)
            .await?;

        let input = self
            .encode
            .input(model::InputAxis::Row)
            .or_else(|_| self.encode.input(model::InputAxis::Voxel))?;
        let width = input.width;
        if features.len() != (steps * width) as usize {
            return Err(format!(
                "the stem writes {} values for {steps} rows the encoder reads {width} wide",
                features.len()
            ));
        }
        let x = match input.axis {
            model::InputAxis::Voxel => Channel::from_shaped([1, steps, width], features.as_slice()),
            _ => Channel::from_shaped([steps, width], features.as_slice()),
        };
        let hidden = self
            .encode
            .run(input.axis, "hidden", x, steps, pipe)
            .await?;
        Ok((hidden, steps))
    }

    /// The transcript of `clip`, its language by English name, in the
    /// language `language` names (its code or name) where the request says
    /// it. Each piece of the transcript goes to `on_text` as it is
    /// written.
    pub async fn transcribe(
        &self,
        clip: &Audio,
        language: Option<&str>,
        sampling: Sampling,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Heard> {
        let spelling = &self.meta.transcribe;
        let language = match language {
            Some(name) => Some(
                spelling
                    .language(name)
                    .ok_or_else(|| format!("this model does not know the language `{name}`"))?,
            ),
            None => spelling.default_language.as_deref(),
        };
        let frames = clip.frames();
        let chunk = self
            .meta
            .audio
            .chunk
            .map_or(frames, |c| c as u32)
            .clamp(1, frames);
        let pipe = Pipeline::new();
        let mut heard = Heard {
            language: language.map(str::to_string),
            text: String::new(),
            tokens: Vec::new(),
        };
        let mut sent = String::new();
        let mut start = 0;
        while start < frames {
            let len = chunk.min(frames - start);
            let (memory, _) = self.hear(clip, start, len, &pipe).await?;
            // Windows join as the model writes them: a token carries its
            // own leading space where its language spaces words.
            let lead = heard.text.clone();
            let (code, tokens) = self
                .decode(
                    &memory,
                    heard.language.as_deref(),
                    sampling,
                    &pipe,
                    &mut |raw| {
                        let text = format!("{lead}{raw}");
                        if let Some(piece) = unsent(text.trim_start(), &sent) {
                            on_text(piece);
                            sent.push_str(piece);
                        }
                    },
                )
                .await?;
            heard.language = heard.language.or(code);
            let text = model::decode(&tokens).map_err(|e| format!("decode: {e:?}"))?;
            heard.text.push_str(&text);
            heard.tokens.extend(tokens);
            start += len;
        }
        pipe.close();
        heard.text = heard.text.trim().to_string();
        // The language by its English name, as the transcript reports it.
        heard.language = heard
            .language
            .and_then(|code| spelling.languages.get(&code).map(|l| l.name.clone()));
        Ok(heard)
    }

    /// The transcript's tokens of one window, the encoder's rows `memory`,
    /// and the code of its language where the model named it. `on_text`
    /// hears the transcript so far after each token.
    async fn decode(
        &self,
        memory: &[f32],
        language: Option<&str>,
        sampling: Sampling,
        pipe: &Pipeline,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<(Option<String>, Vec<u32>)> {
        let marker = match language {
            Some(code) => Some(
                *self
                    .languages
                    .get(code)
                    .ok_or_else(|| format!("this model does not know the language `{code}`"))?,
            ),
            None => None,
        };
        let slots = self.prompt.len() as u32 + sampling.max_tokens as u32 + 1;
        let seated = self.decoder.seat(memory, slots, self.stops[0])?;

        // Where no language is said, the model names it at the first
        // `{language}`: the prompt up to it is fired first.
        let first = self.prompt.iter().position(|p| *p == Piece::Language);
        let (mut named, mut code, mut fired) = (marker.flatten(), None, 0);
        if let (None, Some(first)) = (marker, first) {
            let head = self.spoken(&self.prompt[..first], None);
            // The likeliest of the languages' markers, as the releases'
            // own language detection reads it.
            let logits: Vec<f32> = seated
                .fire(&head, Readout::Logits, pipe)?
                .take_host()
                .await?;
            let (said, next) = self
                .languages
                .iter()
                .filter_map(|(c, m)| m.map(|t| (c, t)))
                .filter(|&(_, t)| (t as usize) < logits.len())
                .max_by(|a, b| logits[a.1 as usize].total_cmp(&logits[b.1 as usize]))
                .ok_or("the model names no language by a marker it could write")?;
            code = Some(said.clone());
            named = Some(next);
            fired = first;
        }
        let prompt = self.spoken(&self.prompt[fired..], named);
        let pick = if sampling.temperature > 0.0 {
            Pick::Draw {
                temperature: sampling.temperature,
                seed: sampling.seed,
            }
        } else {
            Pick::Greedy
        };
        let out = seated
            .decode(
                &prompt,
                &self.stops,
                sampling.max_tokens,
                pick,
                pipe,
                &mut |out| {
                    if let Ok(raw) = model::decode(out) {
                        on_text(&raw);
                    }
                },
            )
            .await?;
        Ok((code, out))
    }

    /// The tokens of the prompt's `pieces`, `language` at each `{language}`
    /// (nothing where none).
    fn spoken(&self, pieces: &[Piece], language: Option<u32>) -> Vec<u32> {
        pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Token(t) => Some(*t),
                Piece::Language => language,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whisper's, as `models/whisper.poem` states it.
    fn whisper() -> Meta {
        serde_json::from_value(serde_json::json!({
            "audio": {"rate": 16000, "mels": 80, "n_fft": 400, "hop": 160, "pad_to": 480000,
                      "chunk": 3000, "grid": "channels", "convs": [[3, 1, 1], [3, 2, 1]]},
            "transcribe": {
                "prompt": ["<|startoftranscript|>", "{language}", "<|transcribe|>", "<|notimestamps|>"],
                "stops": ["<|endoftext|>"],
                "languages": {"en": {"token": "<|en|>", "name": "English"},
                              "fr": {"token": "<|fr|>", "name": "French"}},
            },
        }))
        .unwrap()
    }

    #[test]
    fn a_window_of_thirty_seconds_is_heard_as_1500_rows() {
        let ear = whisper().audio;
        assert_eq!(ear.grid, Grid::Channels);
        assert_eq!(ear.grid.shape(80, 3000), [1, 3000, 80]);
        assert_eq!(after_convs(&ear.convs, 3000), 1500);
        // Moonshine's stem over a second of samples.
        assert_eq!(
            after_convs(&[[127, 64, 0], [7, 3, 0], [3, 2, 0]], 16000),
            40
        );
        assert_eq!(after_convs(&[[127, 64, 0]], 100), 0);
    }

    #[test]
    fn a_language_is_found_by_its_code_or_name() {
        let p = whisper().transcribe;
        assert_eq!(p.language("EN"), Some("en"));
        assert_eq!(p.language("french"), Some("fr"));
        assert_eq!(p.language("de"), None);
        assert_eq!(p.default_language, None);
    }
}
