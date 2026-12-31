//! A speech LM then a flow-matching decoder, as Chatterbox speaks: the LM
//! reads the voice's conditioning rows and the text, and draws speech codes
//! under classifier-free guidance (a second sequence reads the text
//! unembedded); the codes, behind the voice's own prompt codes, are encoded
//! to a mel's mean, the mel is integrated from noise by Euler steps over the
//! model's `schedule` (each step's velocity guided against one read without
//! the mean, the speaker and the prompt's mel), and a vocoder turns the
//! mel past the prompt's into audio. Which readings play each part, the
//! voice's lengths, the codes' markers, the guidance and how each code is
//! drawn are the model's meta's ([`FlowMeta`]); the widths are its lanes'.

use crate::clip::seated;
use crate::kv::Kv;
use crate::print;
use crate::sample::{CodeSampling, Form, Rng, guide};
use crate::sampler::Sampling;
use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, most_read, one, prefill_cuts};
use inferlet::pieces::{Pieces, encode_marked};
use inferlet::vocoder::{SineSource, Stft};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use unicode_normalization::UnicodeNormalization;

/// The text's markers around its tokens, and how it is cleaned before.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SpeechText {
    pub start: String,
    pub stop: String,
    #[serde(default)]
    pub clean: TextCleaning,
}

/// How a text is cleaned before it is read: its replacements, in order,
/// whether its first letter is made capital, and how it ends as a sentence.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct TextCleaning {
    #[serde(default)]
    pub replace: Vec<(String, String)>,
    #[serde(default)]
    pub capitalize: bool,
    pub end: Option<SentenceEnd>,
    /// Then its letters made small, and each character taken apart (Unicode's
    /// NFKD).
    #[serde(default)]
    pub lowercase: bool,
    #[serde(default)]
    pub decompose: bool,
}

/// A sentence's end: `with` appended unless the text ends in one of
/// `unless`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SentenceEnd {
    pub with: String,
    pub unless: Vec<String>,
}

/// A language the model is told, its English name; what a text of it is
/// not given here; and whether its characters are spelled
/// ([`Spelling`]) or read ([`as_read`]).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Language {
    pub name: String,
    #[serde(default)]
    pub undone: Option<String>,
    #[serde(default)]
    pub spelled: bool,
    /// Whether its kanji are read as hiragana.
    #[serde(default)]
    pub kana: bool,
}

/// The file the driver ships of how Japanese is read.
pub const DICTIONARY: &str = "ipadic.bin";

/// Japanese `text` as it is read, its kanji hiragana: a word that begins as
/// one of the particles は and へ does is parted from what is before it.
async fn as_read(text: &str) -> Result<String> {
    if !text.contains(kana::is_kanji) {
        return Ok(text.to_string());
    }
    let packed = crate::shipped(DICTIONARY).await?;
    let words = kana::Dictionary::unpacked(&packed).map_err(|why| why.to_string())?;
    let mut out = String::new();
    for word in words.read(text) {
        if word.read != word.written && word.read.starts_with(['は', 'へ']) {
            out.push(' ');
        }
        out += &word.read;
    }
    Ok(out)
}

/// `read` ([`as_read`]) cleaned, the space kept that parts its first word.
fn parted(read: &str, by: &TextCleaning) -> String {
    let mut text = clean(read, by);
    if read.starts_with(' ') && !text.is_empty() {
        text.insert(0, ' ');
    }
    text
}

/// How the characters from code point `first` on are spelled: each one's code
/// among `codes`, a space between two, a letter or digit of it a marker (`key`,
/// `{}` it), then `end`'s.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Spelling {
    pub first: u32,
    pub codes: String,
    pub key: String,
    pub end: String,
}

impl Spelling {
    /// `text` in `pieces`, its characters that have a code spelled.
    fn spell(&self, text: &str, pieces: &mut Pieces) {
        let codes: Vec<&str> = self.codes.split(' ').collect();
        let mut plain = String::new();
        for c in text.chars() {
            let at = (c as u32).checked_sub(self.first);
            let Some(code) = at.and_then(|at| codes.get(at as usize)) else {
                plain.push(c);
                continue;
            };
            if !plain.is_empty() {
                pieces.data(&std::mem::take(&mut plain));
            }
            for key in code.chars() {
                pieces.control(&self.key.replace("{}", key.encode_utf8(&mut [0; 4])));
            }
            pieces.control(&self.end);
        }
        if !plain.is_empty() {
            pieces.data(&plain);
        }
    }
}

/// The speech LM: its reading and its conditioning's, its start and stop
/// codes (those from `codes` on are no speech), the text's markers, the
/// guidance weight and the form its release combines the logits in, the
/// most codes it says, those at its end left unheard and how each is drawn.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SpeechLm {
    pub lm: String,
    pub cond: String,
    pub start: u32,
    pub stop: u32,
    pub codes: u32,
    pub text: SpeechText,
    pub guidance: f32,
    pub form: Form,
    pub max_codes: usize,
    #[serde(default)]
    pub unheard: usize,
    pub sampling: CodeSampling,
}

/// The voice's reading, its LM prompt's codes, its decoder prompt's codes,
/// and the Perceiver's queries.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct VoiceMeta {
    pub reading: String,
    pub prompt: u32,
    pub flow_prompt: u32,
    pub queries: u32,
}

/// The decoder: its encoder's and velocity's readings, how it samples
/// (its Euler steps and their guidance, [`Sampling`]), and the mel frames
/// a code makes.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct FlowDecoder {
    pub encode: String,
    pub velocity: String,
    #[serde(flatten)]
    pub sampling: Sampling,
    pub frames_per_code: u32,
}

/// The vocoder: its F0's reading, its harmonic source's (and the sines F0
/// excites it with), and its decoder's over the mel and the source's STFT
/// frames (`source_frames` a mel frame) into the bins the host inverts
/// (`istft`); the samples a mel frame makes, and the audio's limit.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct VocoderMeta {
    pub f0: String,
    pub source: String,
    pub reading: String,
    pub sine: SineSource,
    pub istft: Stft,
    pub source_frames: usize,
    pub frame_samples: u32,
    pub limit: f32,
}

/// What a flow model's meta states ([`model::meta`]).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct FlowMeta {
    pub speech: SpeechLm,
    pub voice: VoiceMeta,
    pub flow: FlowDecoder,
    pub vocoder: VocoderMeta,
    pub rate: u32,
    /// The samples the audio's start fades in over, silent for their first
    /// half.
    pub fade_in: usize,
    /// The languages it is told, by their tags (none: it speaks English), and
    /// how it reads one whose characters are spelled.
    #[serde(default)]
    pub languages: BTreeMap<String, Language>,
    #[serde(default)]
    pub spelling: Option<Spelling>,
    /// How it hears a clip whose voice it speaks in, where it does.
    #[serde(default)]
    pub clip: Option<print::Clip>,
}

impl FlowMeta {
    /// The flow program `meta` states, or none where it states none.
    ///
    /// # Errors
    ///
    /// A `flow` meta whose keys are missing or unreadable.
    pub fn of(meta: &Value) -> Result<Option<FlowMeta>> {
        if meta.get("flow").is_none() {
            return Ok(None);
        }
        FlowMeta::deserialize(meta)
            .map(Some)
            .map_err(|why| format!("this model's flow meta: {why}"))
    }
}

/// The voice, as the model holds it or hears it in a clip.
struct Voice {
    /// The LM's conditioning rows: the speaker's, the Perceiver's, the
    /// exaggeration's.
    cond: Vec<f32>,
    flow_tokens: Vec<u32>,
    prompt_mel: Vec<f32>,
    speaker: Vec<f32>,
}

/// The code drawn off `cond` and `uncond`, guided by `weight`, `said` the
/// codes before it.
pub fn draw_code(
    cond: &[f32],
    uncond: &[f32],
    form: Form,
    weight: f32,
    said: &[u32],
    by: CodeSampling,
    unit: f64,
) -> u32 {
    by.draw(&mut guide(form, cond, uncond, weight), said, unit)
}

/// `text` cleaned as `clean` states: its runs of space one, each of its
/// replacements made in order, its first letter capital where it says so,
/// and ending as a sentence does where it states how.
pub fn clean(text: &str, clean: &TextCleaning) -> String {
    let mut out = text.split_whitespace().collect::<Vec<_>>().join(" ");
    for (from, to) in &clean.replace {
        out = out.replace(from.as_str(), to);
    }
    let mut chars = out.chars();
    if clean.capitalize
        && let Some(first) = chars.next()
        && first.is_lowercase()
    {
        out = first.to_uppercase().chain(chars).collect();
    }
    let mut out = out.trim_end_matches(' ').to_string();
    if let Some(end) = &clean.end
        && !end.unless.iter().any(|e| out.ends_with(e.as_str()))
    {
        out += &end.with;
    }
    if clean.lowercase {
        out = out.to_lowercase();
    }
    if clean.decompose {
        out = out.nfkd().collect();
    }
    out
}

/// The bound flow model's speech program.
pub struct Flow {
    pub meta: FlowMeta,
    voice: Lane,
    cond_ctx: Lane,
    cond_query: Lane,
    lm_ctx: Lane,
    lm_text: Lane,
    lm_speech: Lane,
    encode: Lane,
    velocity: Lane,
    f0: Lane,
    source: Lane,
    vocoder: Lane,
    text_start: u32,
    text_stop: u32,
}

impl Flow {
    /// The model's flow program, as `meta` states it.
    ///
    /// # Errors
    ///
    /// A reading `meta` names that the model lacks, or a marker it does not
    /// encode to one token.
    pub fn bind(meta: FlowMeta) -> Result<Flow> {
        let s = &meta.speech;
        Ok(Flow {
            voice: Lane::of(&meta.voice.reading)?,
            cond_ctx: Lane::on(&s.cond, Some("context"))?,
            cond_query: Lane::on(&s.cond, Some("speech"))?,
            lm_ctx: Lane::on(&s.lm, Some("context"))?,
            lm_text: Lane::on(&s.lm, Some("text"))?,
            lm_speech: Lane::on(&s.lm, Some("speech"))?,
            encode: Lane::of(&meta.flow.encode)?,
            velocity: Lane::of(&meta.flow.velocity)?,
            f0: Lane::of(&meta.vocoder.f0)?,
            source: Lane::of(&meta.vocoder.source)?,
            vocoder: Lane::of(&meta.vocoder.reading)?,
            text_start: one(&s.text.start)?,
            text_stop: one(&s.text.stop)?,
            meta,
        })
    }

    pub fn rate(&self) -> u32 {
        self.meta.rate
    }

    /// The tag of the language `name` (a tag or an English name).
    pub fn language(&self, name: &str) -> Option<&str> {
        (self.meta.languages.iter())
            .find(|(tag, l)| tag.eq_ignore_ascii_case(name) || l.name.eq_ignore_ascii_case(name))
            .map(|(tag, _)| tag.as_str())
    }

    /// `text`'s tokens between the text's markers, every character of it
    /// text, after the tag of its `language`, where it is told one.
    ///
    /// # Errors
    ///
    /// Nothing to say.
    pub async fn text(&self, text: &str, language: Option<&str>) -> Result<Vec<u32>> {
        let mut pieces = Pieces::new();
        let told = language.and_then(|tag| self.meta.languages.get(tag));
        let by = &self.meta.speech.text.clean;
        let text = match told.filter(|told| told.kana) {
            Some(_) => parted(&as_read(text.trim_start()).await?, by),
            None => clean(text, by),
        };
        if text.is_empty() {
            return Err("nothing to say".into());
        }
        if let Some(tag) = language {
            pieces.control(&format!("[{tag}]"));
        }
        match (&self.meta.spelling, told) {
            (Some(by), Some(told)) if told.spelled => by.spell(&text, &mut pieces),
            _ => {
                pieces.data(&text);
            }
        }
        let ids = pieces.try_encode(encode_marked)?.tokens;
        if ids.is_empty() {
            return Err("nothing to say".into());
        }
        let mut out = vec![self.text_start];
        out.extend(ids);
        out.push(self.text_stop);
        Ok(out)
    }

    /// The voice's tables, read out of the model.
    async fn voice(&self, pipe: &Pipeline) -> Result<Voice> {
        let v = &self.meta.voice;
        let rows = v.prompt.max(2 * v.flow_prompt);
        let names = [
            "lm_tokens",
            "flow_tokens",
            "prompt_mel",
            "speaker",
            "emotion",
            "flow_speaker",
        ];
        let mut tables = Vec::new();
        for name in names {
            tables.push((Vec::new(), self.voice.width(name)? as usize));
        }
        for cut in prefill_cuts(rows, most_read(&self.voice.decl)) {
            let count = cut.len() as u32;
            let pass = self.voice.pass()?;
            pass.release_on_drop();
            let index: Vec<i32> = cut.map(|row| row as i32).collect();
            let index = Channel::from_shaped([count, 1], index.as_slice());
            pass.input(0, "index", &index)?;
            let outs: Vec<Channel> = (tables.iter())
                .map(|(_, width)| Channel::new([count, *width as u32], dtype::f32))
                .collect();
            let chans = outs.clone();
            pass.epilogue(move || {
                for (ch, name) in chans.iter().zip(names) {
                    ch.put(intrinsics::output_rows(0, name, count));
                }
            });
            pass.submit(pipe).context("the voice's fire")?;
            for ((table, _), ch) in tables.iter_mut().zip(outs) {
                table.extend(ch.take_host::<Vec<f32>>().await?);
            }
        }
        let first = |t: &(Vec<f32>, usize)| t.0[..t.1].to_vec();
        let tokens = |t: &(Vec<f32>, usize), n: u32| -> Vec<u32> {
            t.0.iter()
                .take(n as usize)
                .map(|&x| x.round() as u32)
                .collect()
        };
        let prompt = tokens(&tables[0], v.prompt);
        let perceived = self.perceive(&prompt, pipe).await?;
        let mut cond = first(&tables[3]);
        cond.extend(perceived);
        cond.extend(first(&tables[4]));
        Ok(Voice {
            cond,
            flow_tokens: tokens(&tables[1], v.flow_prompt),
            prompt_mel: tables[2].0[..(2 * v.flow_prompt as usize) * tables[2].1].to_vec(),
            speaker: first(&tables[5]),
        })
    }

    /// The voice of the clip `samples`, as `clip` says it is heard, as
    /// exaggerated as the model's own.
    async fn heard(&self, clip: &print::Clip, samples: &[f32], pipe: &Pipeline) -> Result<Voice> {
        let own = self.voice(pipe).await?;
        let heard = clip.hear(samples, pipe).await?;
        let mut cond = heard.speaker;
        let width = cond.len();
        cond.extend(self.perceive(&heard.lm_tokens, pipe).await?);
        cond.extend(&own.cond[own.cond.len() - width..]);
        Ok(Voice {
            cond,
            flow_tokens: heard.flow_tokens,
            prompt_mel: heard.prompt_mel,
            speaker: heard.flow_speaker,
        })
    }

    /// The Perceiver's rows over the voice's `prompt` codes: its queries'
    /// lane beside the prompt's, in one attention group.
    async fn perceive(&self, prompt: &[u32], pipe: &Pipeline) -> Result<Vec<f32>> {
        let (p, q) = (prompt.len() as u32, self.meta.voice.queries);
        let pass = ForwardPass::new();
        pass.release_on_drop();
        self.cond_ctx.switch(&pass, 0)?;
        self.cond_query.switch(&pass, 1)?;
        let mut tokens: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        tokens.extend(std::iter::repeat_n(0, q as usize));
        pass.embed(
            &Channel::from_iter(tokens),
            &Channel::from([0u32, p, p + q]),
        )?;
        pass.group(0, 0)?;
        pass.group(1, 0)?;
        let at: Vec<i32> = (0..p as i32).collect();
        pass.input(0, "prompt_at", &Channel::from_shaped([p, 1], at.as_slice()))?;
        let query: Vec<i32> = (0..q as i32).collect();
        pass.input(1, "query", &Channel::from_shaped([q, 1], query.as_slice()))?;
        let width = self.cond_query.width("perceived")?;
        let out = Channel::new([q, width], dtype::f32);
        pass.epilogue(move || out.put(intrinsics::output_rows(1, "perceived", q)));
        pass.submit(pipe).context("the Perceiver's fire")?;
        out.take_host::<Vec<f32>>().await
    }

    /// The speech codes of `text` (its tokens, markers and all) in `voice`,
    /// at most `max_codes`, the stop and the start dropped.
    async fn codes(
        &self,
        voice: &Voice,
        text: &[u32],
        max_codes: usize,
        by: CodeSampling,
        rng: &mut Rng,
        pipe: &Pipeline,
    ) -> Result<Vec<u32>> {
        let s = &self.meta.speech;
        let cond_rows = (voice.cond.len() / self.lm_ctx.input("rows")?.width as usize) as u32;
        let n_text = text.len() as u32;
        // The two start rows the release prefills (the start code, then its
        // embedding again), both at speech position 0.
        let prefill = cond_rows + n_text + 2;
        let vocab = self.lm_speech.width("logits")?;
        let mut seqs = Vec::new();
        for keep in [1.0f32, 0.0] {
            let kv = Kv::new(self.lm_ctx.clone(), prefill + max_codes as u32 + 1)?;
            let most = inferlet::model::max_pass_rows();
            // The conditioning, then the text, each prefilled a fire at a
            // time, its last row read out.
            let width = self.lm_ctx.input("rows")?.width;
            for cut in prefill_cuts(cond_rows, most) {
                let count = cut.len() as u32;
                let (from, to) = (cut.start as usize, cut.end as usize);
                let ctx = kv.pass_of(
                    &self.lm_ctx,
                    &Channel::from_iter(vec![0i32; count as usize]),
                    count,
                    cut.start,
                    &[(
                        "rows",
                        &Channel::from_shaped(
                            [count, width],
                            &voice.cond[from * width as usize..to * width as usize],
                        ),
                    )],
                    &Channel::from([count - 1]),
                )?;
                let done = Channel::new([1], dtype::u32);
                ctx.epilogue(move || done.put(iota(1)));
                ctx.submit(pipe).context("the LM's conditioning")?;
            }
            for cut in prefill_cuts(n_text, most) {
                let count = cut.len() as u32;
                let (from, to) = (cut.start as usize, cut.end as usize);
                let at: Vec<i32> = (cut.start as i32..cut.end as i32).collect();
                let txt = kv.pass_of(
                    &self.lm_text,
                    &Channel::from_iter(text[from..to].iter().map(|&t| t as i32)),
                    count,
                    cond_rows + cut.start,
                    &[
                        ("text_at", &Channel::from_shaped([count, 1], at.as_slice())),
                        (
                            "keep",
                            &Channel::from_shaped(
                                [count, 1],
                                vec![keep; count as usize].as_slice(),
                            ),
                        ),
                    ],
                    &Channel::from([count - 1]),
                )?;
                let done = Channel::new([1], dtype::u32);
                txt.epilogue(move || done.put(iota(1)));
                txt.submit(pipe).context("the LM's text")?;
            }
            seqs.push(kv);
        }
        // Each sequence's next code's logits after `codes` at rows `from..`,
        // the first at speech position `at`.
        let step = |kv: &Kv, codes: &[u32], from: u32, at: &[i32]| -> Result<Channel> {
            let n = codes.len() as u32;
            let pass = kv.pass_of(
                &self.lm_speech,
                &Channel::from_iter(codes.iter().map(|&t| t as i32)),
                n,
                from,
                &[("speech_at", &Channel::from_shaped([n, 1], at))],
                &Channel::from([n - 1]),
            )?;
            let out = Channel::new([1, vocab], dtype::f32);
            pass.epilogue(move || out.put(reshape(intrinsics::output(0, "logits"), [1, vocab])));
            pass.submit(pipe).context("the LM's step")?;
            Ok(out)
        };
        let mut said = vec![s.start];
        let mut from = cond_rows + n_text;
        let mut fired: Vec<Channel> = seqs
            .iter()
            .map(|kv| step(kv, &[s.start, s.start], from, &[0, 0]))
            .collect::<Result<_>>()?;
        from += 2;
        let mut codes = Vec::new();
        for i in 0..max_codes {
            let uncond = fired
                .pop()
                .expect("two sequences")
                .take_host::<Vec<f32>>()
                .await?;
            let cond = fired
                .pop()
                .expect("two sequences")
                .take_host::<Vec<f32>>()
                .await?;
            let code = draw_code(&cond, &uncond, s.form, s.guidance, &said, by, rng.unit());
            if code == s.stop {
                break;
            }
            said.push(code);
            codes.push(code);
            if i + 1 == max_codes {
                break;
            }
            for kv in seqs.iter_mut() {
                kv.grow(from + 1)?;
            }
            fired = seqs
                .iter()
                .map(|kv| step(kv, &[code], from, &[i as i32 + 1]))
                .collect::<Result<_>>()?;
            from += 1;
        }
        Ok(codes.into_iter().filter(|&c| c < s.codes).collect())
    }

    /// The mel of `codes` in `voice`, past the prompt's frames, `[frames][mels]`.
    async fn mel(
        &self,
        voice: &Voice,
        codes: &[u32],
        rng: &mut Rng,
        pipe: &Pipeline,
    ) -> Result<(Vec<f32>, usize)> {
        let f = &self.meta.flow;
        let tokens: Vec<i32> = voice
            .flow_tokens
            .iter()
            .chain(codes)
            .map(|&t| t as i32)
            .collect();
        let t = tokens.len() as u32;
        let frames = t * f.frames_per_code;
        let mu = self
            .encode
            .clip(t, &[("tokens", tokens.as_slice())], &[("mu", frames)], pipe)
            .await?
            .remove(0);
        let mels = mu.len() / frames as usize;

        let times = f.sampling.times(&Lane::of("schedule")?).await?;
        let n = frames as usize;
        let prompt = voice.prompt_mel.len() / mels;
        // What each frame reads beside its state: the guided lane its `mu`, the
        // speaker's row and the prompt's mel; the free one none of them.
        let speaker = voice.speaker[..mels].repeat(n);
        let mut beside = voice.prompt_mel.clone();
        beside.resize(n * mels, 0.0);
        let none = vec![0f32; n * mels];
        let held = f.sampling.dtype;
        let mut x: Vec<f32> = (0..n * mels).map(|_| held.round(rng.normal())).collect();
        for w in times.windows(2) {
            let (t0, dt) = (held.round(w[0]), w[1] - w[0]);
            let time = vec![t0; n];
            let lane = |mu: &[f32], speaker: &[f32], prompt: &[f32]| {
                let frame = [
                    ("mel", &x[..]),
                    ("mu", mu),
                    ("speaker", speaker),
                    ("prompt", prompt),
                    ("time", &time[..]),
                ];
                self.velocity_of(&frame, frames, pipe)
            };
            // Both fired before either is read; each pass held until its
            // velocity is, its channels released with it.
            let (pg, vg) = lane(&mu, &speaker, &beside)?;
            let (pu, vu) = lane(&none, &none, &none)?;
            let (vg, vu) = (
                vg.take_host::<Vec<f32>>().await?,
                vu.take_host::<Vec<f32>>().await?,
            );
            drop((pg, pu));
            f.sampling.step(&mut x, dt, &vg, &vu);
        }
        Ok((x[prompt * mels..].to_vec(), n - prompt))
    }

    /// The velocity of a clip of `frames` frames, each of its `inputs` a row
    /// a frame, fired: its pass, and the channel it lands in.
    fn velocity_of(
        &self,
        inputs: &[(&str, &[f32])],
        frames: u32,
        pipe: &Pipeline,
    ) -> Result<(ForwardPass, Channel)> {
        let mels = self.velocity.width("velocity")?;
        let pass = self.velocity.pass()?;
        pass.release_on_drop();
        for &(name, rows) in inputs {
            let shape = self.velocity.clip_shape(frames, name, rows.len())?;
            pass.input(0, name, &Channel::from_shaped(shape, rows))?;
        }
        let out = Channel::new([frames, mels], dtype::f32);
        pass.epilogue(move || out.put(intrinsics::output_rows(0, "velocity", frames)));
        pass.submit(pipe).context("the decoder's velocity")?;
        Ok((pass, out))
    }

    /// The most codes one clip of this load speaks, in the voice of a clip
    /// where `heard`, else the model's own: what is spoken is decoded beside
    /// the voice's prompt, all of it reading all of it.
    ///
    /// # Errors
    ///
    /// A reading the model has not.
    pub fn most_codes(&self, heard: bool) -> Result<usize> {
        let (flow, vocoder) = (&self.meta.flow, &self.meta.vocoder);
        let per = flow.frames_per_code as usize;
        let prompt = match self.meta.clip.as_ref().filter(|_| heard) {
            Some(clip) => {
                clip.prompt_mel
                    .frames(clip.flow_seconds * clip.prompt_mel.rate as usize)
                    / per
            }
            None => self.meta.voice.flow_prompt as usize,
        };
        let beside = seated(&flow.encode, 1)?.min(seated(&flow.velocity, 1)? / per);
        let source = seated(&vocoder.source, 1)? / vocoder.frame_samples as usize;
        let alone = seated(&vocoder.f0, 1)?
            .min(seated(&vocoder.reading, 1)?)
            .min(source);
        Ok(beside.saturating_sub(prompt).min(alone / per))
    }

    /// `text` spoken, in the voice of `clip` (its samples at the rate its
    /// prompt's mel is heard at) or the model's own, its audio handed to
    /// `sink` whole, mono samples at [`Flow::rate`] in [-1, 1]. Answers the
    /// codes spoken.
    pub async fn speak(
        &self,
        text: &[u32],
        clip: Option<(&print::Clip, &[f32])>,
        max_codes: usize,
        by: CodeSampling,
        seed: u64,
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<usize> {
        let pipe = Pipeline::new();
        let mut rng = Rng::new(seed);
        let voice = match clip {
            Some((clip, samples)) => self.heard(clip, samples, &pipe).await?,
            None => self.voice(&pipe).await?,
        };
        let codes = self
            .codes(&voice, text, max_codes, by, &mut rng, &pipe)
            .await?;
        let (mel, frames) = self.mel(&voice, &codes, &mut rng, &pipe).await?;
        let mut audio = self.vocode(&mel, frames, &mut rng, &pipe).await?;
        let heard = codes.len().saturating_sub(self.meta.speech.unheard).max(1);
        let a_code = self.meta.flow.frames_per_code * self.meta.vocoder.frame_samples;
        if self.meta.speech.unheard > 0 {
            audio.truncate(heard * a_code as usize);
        }
        pipe.close();
        let fade = self.meta.fade_in.min(audio.len());
        let half = fade / 2;
        for (i, s) in audio[..fade].iter_mut().enumerate() {
            *s *= if i < half {
                0.0
            } else {
                let k = (i - half) as f32 / (fade - half - 1).max(1) as f32;
                ((std::f32::consts::PI * (1.0 - k)).cos() + 1.0) / 2.0
            };
        }
        sink(&audio)?;
        Ok(codes.len())
    }

    /// The audio of `mel` (`frames` frames of it): its F0, the harmonic
    /// source F0 excites, that source's STFT beside the mel through the
    /// vocoder, and the bins it writes inverted, within the model's limit.
    async fn vocode(
        &self,
        mel: &[f32],
        frames: usize,
        rng: &mut Rng,
        pipe: &Pipeline,
    ) -> Result<Vec<f32>> {
        let v = &self.meta.vocoder;
        let n = frames as u32;
        let f0 = self
            .f0
            .clip(n, &[("mel", mel)], &[("f0", n)], pipe)
            .await?
            .remove(0);
        let per = v.frame_samples as usize;
        let samples = frames * per;
        let held: Vec<f32> = f0
            .iter()
            .flat_map(|&x| std::iter::repeat_n(x, per))
            .collect();
        let sines = v.sine.sines(&held, rng.bits());
        let excitation = self
            .source
            .clip(
                samples as u32,
                &[("sines", sines.as_slice())],
                &[("excitation", samples as u32)],
                pipe,
            )
            .await?
            .remove(0);
        self.decode(mel, frames, &excitation, pipe).await
    }

    /// The audio of `mel` (`frames` frames) excited by `excitation`.
    async fn decode(
        &self,
        mel: &[f32],
        frames: usize,
        excitation: &[f32],
        pipe: &Pipeline,
    ) -> Result<Vec<f32>> {
        let v = &self.meta.vocoder;
        let n = frames as u32;
        let samples = excitation.len();
        let spec = v.istft.forward(excitation);
        let (bins, sf) = (spec.bins, v.source_frames);
        if spec.frames != frames * sf + 1 {
            return Err(format!(
                "{samples} samples make {} STFT frames, not {sf} a frame and one",
                spec.frames
            ));
        }
        let re: Vec<f32> = spec
            .magnitude
            .iter()
            .zip(&spec.phase)
            .map(|(m, p)| m * p.cos())
            .collect();
        let im: Vec<f32> = spec
            .magnitude
            .iter()
            .zip(&spec.phase)
            .map(|(m, p)| m * p.sin())
            .collect();
        let mut source = Vec::with_capacity(frames * sf * 2 * bins);
        for q in 0..frames {
            for plane in [&re, &im] {
                for b in 0..bins {
                    for j in 0..sf {
                        source.push(plane[(1 + q * sf + j) * bins + b]);
                    }
                }
            }
        }
        let out = (frames * sf) as u32;
        let mut bins_out = self
            .vocoder
            .clip(
                n,
                &[("mel", mel), ("source", source.as_slice())],
                &[("magnitude", out), ("phase", out)],
                pipe,
            )
            .await?;
        let phase = bins_out.pop().unwrap_or_default();
        let magnitude = bins_out.pop().unwrap_or_default();
        // torch's frame 0, which the vocoder does not write: silent
        let mut mag = vec![0f32; bins];
        mag.extend(magnitude);
        let mut ph = vec![0f32; bins];
        ph.extend(phase);
        let wave = v.istft.inverse(frames * sf + 1, &mag, &ph);
        Ok(wave
            .into_iter()
            .map(|x| x.clamp(-v.limit, v.limit))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_speaks_by_flow_where_its_meta_states_one() {
        assert_eq!(
            FlowMeta::of(&serde_json::json!({"codec": {}})).unwrap(),
            None
        );
        let meta = serde_json::json!({
            "speech": {
                "lm": "t3", "cond": "t3.cond", "start": 6561, "stop": 6562, "codes": 6561,
                "text": {"start": "[START]", "stop": "[STOP]"}, "guidance": 0.5, "form": "push", "max_codes": 1000,
                "sampling": {"temperature": 0.8, "min_p": 0.05, "top_p": 1.0, "repetition_penalty": 1.2},
            },
            "voice": {"reading": "voice", "prompt": 150, "flow_prompt": 157, "queries": 32},
            "flow": {"encode": "enc", "velocity": "cfm", "steps": 10, "guidance": 0.7, "form": "blend", "dtype": "f32", "frames_per_code": 2},
            "vocoder": {
                "f0": "f0", "source": "src", "reading": "voc",
                "sine": {"rate": 24000, "harmonics": 9, "sine_amp": 0.1, "noise_std": 0.003, "voiced_threshold": 10.0},
                "istft": {"n_fft": 16, "hop": 4}, "source_frames": 120, "frame_samples": 480, "limit": 0.99,
            },
            "rate": 24000,
            "fade_in": 960,
        });
        let flow = FlowMeta::of(&meta).unwrap().unwrap();
        assert_eq!(
            (
                flow.flow.sampling.steps,
                flow.vocoder.istft.hop,
                flow.vocoder.sine.integrate
            ),
            (10, 4, 1)
        );
        let mut broken = meta.clone();
        broken["flow"].as_object_mut().unwrap().remove("steps");
        assert!(FlowMeta::of(&broken).is_err());
    }

    #[test]
    fn a_text_is_cleaned_as_its_meta_states() {
        let by: TextCleaning = serde_json::from_value(serde_json::json!({
            "replace": [["...", ", "], [":", ","]],
            "capitalize": true,
            "end": {"with": ".", "unless": [".", "!", "?", ","]},
        }))
        .unwrap();
        assert_eq!(clean("  hello   world", &by), "Hello world.");
        assert_eq!(clean("Wait: what?", &by), "Wait, what?");
        assert_eq!(clean("ok...", &by), "Ok,");
        assert_eq!(clean("  as  is", &TextCleaning::default()), "as is");
        assert_eq!(
            parted(" はつか です", &TextCleaning::default()),
            " はつか です"
        );
    }

    #[test]
    fn a_spelled_text_is_its_characters_keys_and_the_rest_as_it_is() {
        let by = Spelling {
            first: 0x4e00,
            codes: "m mn1".into(),
            key: "[{}]".into(),
            end: "[.]".into(),
        };
        let mut pieces = Pieces::new();
        by.spell("a\u{4e01}b", &mut pieces);
        let mut want = Pieces::new();
        want.data("a")
            .control("[m]")
            .control("[n]")
            .control("[1]")
            .control("[.]")
            .data("b");
        assert_eq!(format!("{pieces:?}"), format!("{want:?}"));
        let decomposed = TextCleaning {
            lowercase: true,
            decompose: true,
            ..TextCleaning::default()
        };
        assert_eq!(
            clean("É \u{d55c}", &decomposed),
            "e\u{301} \u{1112}\u{1161}\u{11ab}"
        );
    }

    #[test]
    fn a_code_is_guided_penalized_and_cut_by_min_p() {
        let by = CodeSampling {
            temperature: 1.0,
            min_p: 0.5,
            top_p: 1.0,
            repetition_penalty: 2.0,
            top_k: 0,
            repetition_window: 0,
            repetition_books: 0,
        };
        // Guided, code 1 leads; said before, it is halved below code 2.
        let cond = [0.0, 4.0, 3.0, -10.0];
        let uncond = [0.0, 2.0, 3.0, -10.0];
        assert_eq!(draw_code(&cond, &uncond, Form::Push, 0.5, &[], by, 0.0), 1);
        let greedy = CodeSampling {
            temperature: 0.0,
            ..by
        };
        assert_eq!(
            draw_code(&cond, &uncond, Form::Push, 0.5, &[1], greedy, 0.0),
            2
        );
        // min-p leaves only the codes near the likeliest.
        for u in [0.0, 0.5, 0.999] {
            assert!(draw_code(&cond, &uncond, Form::Push, 0.5, &[], by, u) == 1);
        }
    }
}
