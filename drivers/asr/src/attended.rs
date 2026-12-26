//! A speech model whose decoder attends the encoder's rows, as its program
//! states it: a clip (its log-mel or its samples, as `audio.decode` hears
//! it) through `audio.conv`, those rows through `audio.encode`, and the
//! encoder's rows held as the memory every fire of the `decode` reading
//! reads beside its own tokens (the stream `memory`, one attention group of
//! two lanes). Everything of the family — how a clip lies in the stem's
//! grid, the stem's convolutions, the window a pass hears, the decoder's
//! prompt, its stops and languages — is the model's `meta`: `audio` and
//! `transcribe`.

use crate::align::{Aligner, Word};
use crate::ear::{Ear, rows_for};
use crate::format::unsent;
use crate::transcriber::{Heard, Sampling, Wanted};
use compat::seq2seq::{Attending, Pick, Readout};
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::media::Audio;
use inferlet::model;
use inferlet::tokenizer::{self, Tokenizer};
use serde::Deserialize;
use std::collections::BTreeMap;

/// What the model's `meta` states of its hearing and its prompt.
#[derive(Clone, Debug, Deserialize)]
pub struct Meta {
    pub audio: Ear,
    pub transcribe: Prompting,
    /// How it times a transcript's words, where it does.
    #[serde(default)]
    pub align: Option<serde_json::Value>,
}

/// The decoder's prompt, and how it answers.
#[derive(Clone, Debug, Deserialize)]
pub struct Prompting {
    /// The tokenizer of its transcripts, where the model names several.
    #[serde(default)]
    pub tokenizer: Option<String>,
    /// The prompt's tokens, each one marker or, where no text encodes to
    /// it, its id; `{language}` the language's, `{mode}` the mode's.
    pub prompt: Vec<Marker>,
    /// The tokens that end the transcript.
    pub stops: Vec<String>,
    /// The most tokens a window's transcript writes, as the release caps
    /// it.
    pub cap: crate::cap::Cap,
    /// The tokens the decoder's learned position table indexes, the
    /// prompt's among them, where it has one.
    #[serde(default)]
    pub positions: Option<usize>,
    /// The languages it transcribes, by ISO-639 code.
    pub languages: BTreeMap<String, Spoken>,
    /// The language of a request that says none; where unstated, the model
    /// names it at the prompt's first `{language}`.
    #[serde(default)]
    pub default_language: Option<String>,
    /// The marker at `{language}` of a request that says none, by which
    /// the model hears any and names none.
    #[serde(default)]
    pub any_language: Option<String>,
    /// The ways it writes a transcript, each its marker by its name, and
    /// that of a request that says none.
    #[serde(default)]
    pub modes: BTreeMap<String, String>,
    #[serde(default)]
    pub default_mode: Option<String>,
}

/// A token of the prompt as the model states it.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Marker {
    Id(u32),
    Text(String),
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

/// The one token the marker `text` encodes to.
fn one(tokens: &Tokenizer, text: &str) -> Result<u32> {
    match tokens.encode(text)[..] {
        [id] => Ok(id),
        ref ids => Err(format!("`{text}` encodes to {ids:?}, not one marker")),
    }
}

/// A prompt's token: a marker, the language's or the mode's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Piece {
    Token(u32),
    Language,
    Mode,
}

/// The bound model's transcriber: its readings, its meta and its markers.
pub struct Attended {
    pub meta: Meta,
    tokens: Tokenizer,
    conv: Lane,
    encode: Lane,
    /// The decoder over the encoder's rows.
    decoder: Attending,
    prompt: Vec<Piece>,
    stops: Vec<u32>,
    /// Each language's marker, by its code, and any's.
    languages: BTreeMap<String, Option<u32>>,
    any_language: Option<u32>,
    /// Each mode's marker, by its name.
    modes: BTreeMap<String, u32>,
    aligner: Option<Aligner>,
}

impl Attended {
    /// The bound model's, where its readings hold a decoder over memory.
    pub fn bind() -> Result<Attended> {
        let decoder = Attending::of_decode()?;
        let meta: Meta = serde_json::from_value(model::meta_value()?).map_err(|why| {
            format!("the model states no transcription in its meta (`audio`, `transcribe`): {why}")
        })?;
        let encode = Lane::of("audio.encode")?;
        let hidden = encode.width("hidden")?;
        if hidden != decoder.width() {
            return Err(format!(
                "the encoder writes {hidden} wide and the decoder's memory reads {} wide",
                decoder.width()
            ));
        }
        let spelling = &meta.transcribe;
        let tokens = match &spelling.tokenizer {
            None => tokenizer::only()?,
            Some(name) => tokenizer::get(name)
                .ok_or_else(|| format!("the model names no tokenizer `{name}`"))?,
        };
        let one = |text: &str| one(&tokens, text);
        let prompt: Vec<Piece> = spelling
            .prompt
            .iter()
            .map(|p| match p {
                Marker::Id(id) => Ok(Piece::Token(*id)),
                Marker::Text(text) => match text.as_str() {
                    "{language}" => Ok(Piece::Language),
                    "{mode}" => Ok(Piece::Mode),
                    marker => one(marker).map(Piece::Token),
                },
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
        let any_language = spelling.any_language.as_deref().map(one).transpose()?;
        let modes: BTreeMap<String, u32> = spelling
            .modes
            .iter()
            .map(|(name, marker)| Ok((name.clone(), one(marker)?)))
            .collect::<Result<_>>()?;
        if prompt.contains(&Piece::Mode)
            && !(spelling.default_mode.as_ref()).is_some_and(|mode| modes.contains_key(mode))
        {
            return Err(
                "the model's prompt takes a `{mode}`, and its meta states none a \
                        request means by none (`transcribe.modes`, `transcribe.default_mode`)"
                    .to_string(),
            );
        }
        let aligner = meta.align.clone().map(Aligner::bind).transpose()?;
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
            conv: Lane::of("audio.conv")?,
            encode,
            decoder,
            prompt,
            stops,
            languages,
            any_language,
            modes,
            aligner,
            tokens,
            meta,
        })
    }

    /// Whether the model times its transcripts' words.
    pub fn times_words(&self) -> bool {
        self.aligner.is_some()
    }

    /// The encoder's rows for `len` frames of `clip` from `start`, and
    /// where `scored` what the model times words by: each row's scores of
    /// the labels, and each frame's row for its word edges.
    async fn hear(
        &self,
        clip: &Audio,
        start: u32,
        len: u32,
        scored: bool,
        pipe: &Pipeline,
    ) -> Result<Vec<Vec<f32>>> {
        let ear = &self.meta.audio;
        let (features, rows) = ear.stem(&self.conv, clip, start, len, pipe).await?;
        let (axis, x) = rows_for(&self.encode, features, rows)?;
        let mut outputs = vec![("hidden", rows)];
        if scored {
            outputs.extend([("words", rows), ("near", rows)]);
        }
        let input = self.encode.input_on(axis)?;
        (self.encode)
            .fire(&[(input.name.as_str(), &x)], &outputs, pipe)
            .await
    }

    /// The words of one window's transcript `text`, `len` frames of `clip`
    /// from `start`, by what [`Self::hear`] heard of it.
    async fn words(
        &self,
        text: &str,
        language: Option<&str>,
        clip: &Audio,
        (start, len): (u32, u32),
        heard: &[Vec<f32>],
        pipe: &Pipeline,
    ) -> Result<Vec<Word>> {
        let Some(aligner) = &self.aligner else {
            return Err("this model times no words".to_string());
        };
        let second = self.meta.audio.frame_seconds();
        let mut words = aligner
            .time(
                text,
                &self.tokens,
                language,
                clip,
                (start, len),
                (&heard[1], &heard[2]),
                second,
                pipe,
            )
            .await?;
        for word in &mut words {
            word.start += f64::from(start) * second;
            word.end += f64::from(start) * second;
        }
        Ok(words)
    }

    /// The transcript of `clip`, its language by English name, in the
    /// language `language` names (its code or name) where the request says
    /// it, written and timed as `wanted`. Each piece of the transcript
    /// goes to `on_text` as it is written.
    pub async fn transcribe(
        &self,
        clip: &Audio,
        language: Option<&str>,
        wanted: Wanted<'_>,
        sampling: Sampling,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Heard> {
        let spelling = &self.meta.transcribe;
        let mode =
            match wanted.mode.or(spelling.default_mode.as_deref()) {
                None => None,
                Some(name) => Some(*self.modes.get(name).ok_or_else(|| {
                    format!("this model writes no transcript of the mode `{name}`")
                })?),
            };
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
            words: Vec::new(),
            capped: false,
        };
        let mut sent = String::new();
        let mut start = 0;
        while start < frames {
            let len = chunk.min(frames - start);
            let rows = self.hear(clip, start, len, wanted.words, &pipe).await?;
            let seconds = clip.seconds() * f64::from(len) / f64::from(frames);
            // Windows join as the model writes them: a token carries its
            // own leading space where its language spaces words.
            let lead = heard.text.clone();
            let (code, tokens, capped) = self
                .decode(
                    &rows[0],
                    heard.language.as_deref(),
                    mode,
                    seconds,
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
            heard.capped |= capped;
            let text = self
                .tokens
                .decode(&tokens)
                .map_err(|e| format!("decode: {e:?}"))?;
            if wanted.words {
                let language = heard.language.as_deref();
                let words = self
                    .words(&text, language, clip, (start, len), &rows, &pipe)
                    .await?;
                heard.words.extend(words);
            }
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
    /// the code of its language where the model named it, and whether it
    /// stopped for want of room ([`crate::transcriber::capped`]).
    /// `on_text` hears the transcript so far after each token.
    #[allow(clippy::too_many_arguments)]
    async fn decode(
        &self,
        memory: &[f32],
        language: Option<&str>,
        mode: Option<u32>,
        seconds: f64,
        sampling: Sampling,
        pipe: &Pipeline,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<(Option<String>, Vec<u32>, bool)> {
        // Any language's marker stands for a language not said.
        let marker = match language {
            Some(code) => Some(
                *self
                    .languages
                    .get(code)
                    .ok_or_else(|| format!("this model does not know the language `{code}`"))?,
            ),
            None => self.any_language.map(Some),
        };
        let asked = sampling
            .max_tokens
            .unwrap_or_else(|| self.meta.transcribe.cap.tokens(seconds, self.prompt.len()));
        // A lane holds the memory's rows before its tokens.
        let rows = memory.len() / self.decoder.width().max(1) as usize;
        let context = Some(model::max_sequence_tokens() as usize)
            .filter(|&c| c > 0)
            .map(|c| c.saturating_sub(rows));
        let most = most_tokens(
            asked,
            self.prompt.len(),
            context,
            self.meta.transcribe.positions,
        );
        let slots = self.prompt.len() as u32 + most as u32 + 1;
        let seated = self.decoder.seat(memory, slots, self.stops[0])?;

        // Where no language is said, the model names it at the first
        // `{language}`: the prompt up to it is fired first.
        let first = self.prompt.iter().position(|p| *p == Piece::Language);
        let (mut named, mut code, mut fired) = (marker.flatten(), None, 0);
        if let (None, Some(first)) = (marker, first) {
            let head = self.spoken(&self.prompt[..first], None, mode);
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
        let prompt = self.spoken(&self.prompt[fired..], named, mode);
        let pick = if sampling.temperature > 0.0 {
            Pick::Draw {
                temperature: sampling.temperature,
                seed: sampling.seed,
            }
        } else {
            Pick::Greedy
        };
        let out = seated
            .decode(&prompt, &self.stops, most, pick, pipe, &mut |out| {
                if let Ok(raw) = self.tokens.decode(out) {
                    on_text(&raw);
                }
            })
            .await?;
        let capped = crate::transcriber::capped(out.len(), most, sampling.max_tokens);
        Ok((code, out, capped))
    }

    /// The tokens of the prompt's `pieces`, `language` at each `{language}`
    /// and `mode` at each `{mode}` (nothing where none).
    fn spoken(&self, pieces: &[Piece], language: Option<u32>, mode: Option<u32>) -> Vec<u32> {
        pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Token(t) => Some(*t),
                Piece::Language => language,
                Piece::Mode => mode,
            })
            .collect()
    }
}

/// The most tokens a pass writes past a prompt of `prompt` tokens: what it
/// is asked (the route's, else its release's cap), within what the
/// engine's `context` leaves beside the prompt and the stop, and what the
/// decoder's learned position table (`positions`) leaves past the prompt.
fn most_tokens(
    asked: usize,
    prompt: usize,
    context: Option<usize>,
    positions: Option<usize>,
) -> usize {
    let within_context = context.map_or(asked, |c| c.saturating_sub(prompt + 1));
    let within_table = positions.map_or(asked, |p| p.saturating_sub(prompt));
    asked.min(within_context).min(within_table)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whisper on its context (1500) and table (448), its prompt 4 tokens:
    /// its release's 224, and a route's 1000 stopped where the table ends;
    /// Moonshine's (no table) where the context leaves.
    #[test]
    fn a_transcript_writes_within_its_context_and_its_position_table() {
        assert_eq!(most_tokens(224, 4, Some(1500), Some(448)), 224);
        assert_eq!(most_tokens(1000, 4, Some(1500), Some(448)), 444);
        assert_eq!(most_tokens(5000, 1, Some(2665), None), 2663);
        assert_eq!(most_tokens(50, 1, None, None), 50);
    }

    /// Whisper's, as `models/whisper.poem` states it.
    fn whisper_json() -> serde_json::Value {
        serde_json::json!({
            "audio": {"rate": 16000, "mels": 80, "n_fft": 400, "hop": 160, "pad_to": 480000,
                      "chunk": 3000, "grid": "channels", "convs": [[3, 1, 1], [3, 2, 1]]},
            "transcribe": {
                "prompt": ["<|startoftranscript|>", "{language}", "<|transcribe|>", "<|notimestamps|>"],
                "stops": ["<|endoftext|>"],
                "cap": {"most": 224},
                "languages": {"en": {"token": "<|en|>", "name": "English"},
                              "fr": {"token": "<|fr|>", "name": "French"}},
                "positions": 448,
            },
        })
    }

    fn whisper() -> Meta {
        serde_json::from_value(whisper_json()).unwrap()
    }

    #[test]
    fn a_model_that_states_no_cap_is_refused() {
        assert_eq!(whisper().transcribe.cap, crate::cap::Cap::Most(224));
        let mut meta = whisper_json();
        meta["transcribe"].as_object_mut().unwrap().remove("cap");
        let why = serde_json::from_value::<Meta>(meta)
            .unwrap_err()
            .to_string();
        assert!(why.contains("cap"), "{why}");
    }

    #[test]
    fn a_window_of_thirty_seconds_is_heard_as_1500_rows() {
        let ear = whisper().audio;
        assert_eq!(ear.grid, crate::ear::Grid::Channels);
        assert_eq!(ear.grid.shape(80, 3000), [1, 3000, 80]);
        assert_eq!(crate::ear::after_convs(&ear.convs, 3000), 1500);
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
