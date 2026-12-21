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

use crate::kv::Kv;
use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, one};
use inferlet::pieces::{Pieces, encode_marked};
use inferlet::vocoder::{SineSource, Stft};
use serde::Deserialize;
use serde_json::Value;

/// How a speech code is drawn off the guided logits, as transformers'
/// processors draw it: the repetition penalty over the codes said (the
/// start among them), the temperature, then min-p and top-p.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct CodeSampling {
    pub temperature: f32,
    pub min_p: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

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
}

/// A sentence's end: `with` appended unless the text ends in one of
/// `unless`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SentenceEnd {
    pub with: String,
    pub unless: Vec<String>,
}

/// The speech LM: its reading and its conditioning's, its start and stop
/// codes (those from `codes` on are no speech), the text's markers, the
/// guidance weight, the most codes it says and how each is drawn.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SpeechLm {
    pub lm: String,
    pub cond: String,
    pub start: u32,
    pub stop: u32,
    pub codes: u32,
    pub text: SpeechText,
    pub guidance: f32,
    pub max_codes: usize,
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

/// The decoder: its encoder's and velocity's readings, its Euler steps and
/// their guidance, and the mel frames a code makes.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct FlowDecoder {
    pub encode: String,
    pub velocity: String,
    pub steps: u32,
    pub guidance: f32,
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

/// The voice, as the model holds it.
struct Voice {
    /// The LM's conditioning rows: the speaker's, the Perceiver's, the
    /// exaggeration's.
    cond: Vec<f32>,
    flow_tokens: Vec<u32>,
    prompt_mel: Vec<f32>,
    speaker: Vec<f32>,
}

/// A deterministic stream of draws.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f32 {
        let (a, b) = (self.unit(), self.unit());
        ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
    }
}

/// The code drawn off `cond` and `uncond`, guided by `weight`, `said` the
/// codes before it.
pub fn draw_code(
    cond: &[f32],
    uncond: &[f32],
    weight: f32,
    said: &[u32],
    by: CodeSampling,
    unit: f64,
) -> u32 {
    let mut logits: Vec<f32> = cond
        .iter()
        .zip(uncond)
        .map(|(&c, &u)| c + weight * (c - u))
        .collect();
    let mut seen = vec![false; logits.len()];
    for &code in said {
        if let Some(s) = seen.get_mut(code as usize) {
            *s = true;
        }
    }
    let penalty = by.repetition_penalty;
    for (l, _) in logits.iter_mut().zip(&seen).filter(|(_, s)| **s) {
        *l = if *l < 0.0 { *l * penalty } else { *l / penalty };
    }
    if by.temperature == 0.0 {
        return argmax(&logits);
    }
    for l in logits.iter_mut() {
        *l /= by.temperature;
    }
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f64> = logits.iter().map(|&l| f64::from(l - top).exp()).collect();
    // min-p: codes less likely than `min_p` of the likeliest are dropped.
    let floor = f64::from(by.min_p) * probs.iter().copied().fold(0.0, f64::max);
    for p in probs.iter_mut() {
        if *p < floor {
            *p = 0.0;
        }
    }
    // top-p: the likeliest codes holding `top_p` of the mass are kept.
    if by.top_p < 1.0 {
        let total: f64 = probs.iter().sum();
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[a].total_cmp(&probs[b]));
        let mut below = 0.0;
        for &i in &order {
            below += probs[i] / total;
            if below <= 1.0 - f64::from(by.top_p) {
                probs[i] = 0.0;
            } else {
                break;
            }
        }
    }
    let total: f64 = probs.iter().sum();
    let mut at = unit * total;
    for (i, &p) in probs.iter().enumerate() {
        if at < p {
            return i as u32;
        }
        at -= p;
    }
    argmax(&logits)
}

fn argmax(x: &[f32]) -> u32 {
    x.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0 as u32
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
    let out = out.trim_end_matches(' ').to_string();
    match &clean.end {
        Some(end) if !end.unless.iter().any(|e| out.ends_with(e.as_str())) => out + &end.with,
        _ => out,
    }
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

    /// `text`'s tokens between the text's markers, every character of it
    /// text.
    ///
    /// # Errors
    ///
    /// Nothing to say.
    pub fn text(&self, text: &str) -> Result<Vec<u32>> {
        let mut pieces = Pieces::new();
        pieces.data(&clean(text, &self.meta.speech.text.clean));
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
        let pass = self.voice.pass()?;
        pass.release_on_drop();
        let index: Vec<i32> = (0..rows as i32).collect();
        pass.input(
            0,
            "index",
            &Channel::from_shaped([rows, 1], index.as_slice()),
        )?;
        let names = [
            "lm_tokens",
            "flow_tokens",
            "prompt_mel",
            "speaker",
            "emotion",
            "flow_speaker",
        ];
        let mut outs = Vec::new();
        for name in names {
            let width = self.voice.width(name)?;
            outs.push((Channel::new([rows, width], dtype::f32), width));
        }
        let chans: Vec<Channel> = outs.iter().map(|(c, _)| *c).collect();
        pass.epilogue(move || {
            for (ch, name) in chans.iter().zip(names) {
                ch.put(intrinsics::output_rows(0, name, rows));
            }
        });
        pass.submit(pipe).context("the voice's fire")?;
        let mut tables = Vec::new();
        for (ch, width) in outs {
            tables.push((ch.take_host::<Vec<f32>>().await?, width as usize));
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
            let last = |n: u32| Channel::from([n - 1]);
            let zeros = vec![0i32; cond_rows as usize];
            let ctx = kv.pass_of(
                &self.lm_ctx,
                &Channel::from_iter(zeros),
                cond_rows,
                0,
                &[(
                    "rows",
                    &Channel::from_shaped(
                        [cond_rows, self.lm_ctx.input("rows")?.width],
                        voice.cond.as_slice(),
                    ),
                )],
                &last(cond_rows),
            )?;
            let done = Channel::new([1], dtype::u32);
            ctx.epilogue(move || done.put(iota(1)));
            ctx.submit(pipe).context("the LM's conditioning")?;
            let at: Vec<i32> = (0..n_text as i32).collect();
            let txt = kv.pass_of(
                &self.lm_text,
                &Channel::from_iter(text.iter().map(|&t| t as i32)),
                n_text,
                cond_rows,
                &[
                    ("text_at", &Channel::from_shaped([n_text, 1], at.as_slice())),
                    (
                        "keep",
                        &Channel::from_shaped([n_text, 1], vec![keep; n_text as usize].as_slice()),
                    ),
                ],
                &last(n_text),
            )?;
            let done = Channel::new([1], dtype::u32);
            txt.epilogue(move || done.put(iota(1)));
            txt.submit(pipe).context("the LM's text")?;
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
            let code = draw_code(&cond, &uncond, s.guidance, &said, by, rng.unit());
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

        let times = schedule(f.steps).await?;
        let n = frames as usize;
        let prompt = voice.prompt_mel.len() / mels;
        let width = self.velocity.input("features")?.width as usize;
        let mut x: Vec<f32> = (0..n * mels).map(|_| rng.normal()).collect();
        for w in times.windows(2) {
            let (t0, dt) = (w[0], w[1] - w[0]);
            let mut guided = vec![0f32; n * width];
            let mut free = vec![0f32; n * width];
            for r in 0..n {
                let (g, u) = (
                    &mut guided[r * width..][..width],
                    &mut free[r * width..][..width],
                );
                let xr = &x[r * mels..][..mels];
                g[..mels].copy_from_slice(xr);
                u[..mels].copy_from_slice(xr);
                g[mels..2 * mels].copy_from_slice(&mu[r * mels..][..mels]);
                g[2 * mels..3 * mels].copy_from_slice(&voice.speaker[..mels]);
                if r < prompt {
                    g[3 * mels..4 * mels].copy_from_slice(&voice.prompt_mel[r * mels..][..mels]);
                }
                g[4 * mels] = t0;
                u[4 * mels] = t0;
            }
            // Both fired before either is read; each pass held until its
            // velocity is, its channels released with it.
            let (pg, vg) = self.velocity_of(&guided, frames, pipe)?;
            let (pu, vu) = self.velocity_of(&free, frames, pipe)?;
            let (vg, vu) = (
                vg.take_host::<Vec<f32>>().await?,
                vu.take_host::<Vec<f32>>().await?,
            );
            drop((pg, pu));
            let cfg = f.guidance;
            for ((x, g), u) in x.iter_mut().zip(&vg).zip(&vu) {
                *x += dt * ((1.0 + cfg) * g - cfg * u);
            }
        }
        Ok((x[prompt * mels..].to_vec(), n - prompt))
    }

    /// The velocity of `features` (`frames` rows), fired: its pass, and the
    /// channel it lands in.
    fn velocity_of(
        &self,
        features: &[f32],
        frames: u32,
        pipe: &Pipeline,
    ) -> Result<(ForwardPass, Channel)> {
        let width = (features.len() / frames as usize) as u32;
        let mels = self.velocity.width("velocity")?;
        let pass = self.velocity.pass()?;
        pass.release_on_drop();
        pass.input(
            0,
            "features",
            &Channel::from_shaped([frames, 1, 1, width], features),
        )?;
        let out = Channel::new([frames, mels], dtype::f32);
        pass.epilogue(move || out.put(intrinsics::output_rows(0, "velocity", frames)));
        pass.submit(pipe).context("the decoder's velocity")?;
        Ok((pass, out))
    }

    /// `text` spoken, its audio handed to `sink` whole, mono samples at
    /// [`Flow::rate`] in [-1, 1]. Answers the codes spoken.
    pub async fn speak(
        &self,
        text: &[u32],
        max_codes: usize,
        by: CodeSampling,
        seed: u64,
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<usize> {
        let pipe = Pipeline::new();
        let mut rng = Rng::new(seed);
        let voice = self.voice(&pipe).await?;
        let codes = self
            .codes(&voice, text, max_codes, by, &mut rng, &pipe)
            .await?;
        let (mel, frames) = self.mel(&voice, &codes, &mut rng, &pipe).await?;
        let mut audio = self.vocode(&mel, frames, &mut rng, &pipe).await?;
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
        let sines = v.sine.sines(&held, rng.next());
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
        let mels = mel.len() / frames;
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
        let mut feats = Vec::with_capacity(frames * (mels + sf * 2 * bins));
        for q in 0..frames {
            feats.extend_from_slice(&mel[q * mels..][..mels]);
            for plane in [&re, &im] {
                for b in 0..bins {
                    for j in 0..sf {
                        feats.push(plane[(1 + q * sf + j) * bins + b]);
                    }
                }
            }
        }
        let out = (frames * sf) as u32;
        let mut bins_out = self
            .vocoder
            .clip(
                n,
                &[("features", feats.as_slice())],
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

/// The model's `schedule` for `steps` Euler steps: `steps + 1` times.
async fn schedule(steps: u32) -> Result<Vec<f32>> {
    let lane = Lane::of("schedule")?;
    let width = lane.width("t")?;
    if steps >= width {
        return Err(format!(
            "{steps} steps: the schedule holds at most {}",
            width - 1
        ));
    }
    let pass = lane.pass()?;
    pass.release_on_drop();
    pass.input(
        0,
        "steps",
        &Channel::from_shaped([1, 1], [steps as f32].as_slice()),
    )?;
    let out = Channel::new([1, width], dtype::f32);
    pass.epilogue(move || out.put(intrinsics::output_rows(0, "t", 1)));
    let pipe = Pipeline::new();
    pass.submit(&pipe)?;
    let row = out.take_host::<Vec<f32>>().await?;
    pipe.close();
    Ok(row[..=steps as usize].to_vec())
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
                "text": {"start": "[START]", "stop": "[STOP]"}, "guidance": 0.5, "max_codes": 1000,
                "sampling": {"temperature": 0.8, "min_p": 0.05, "top_p": 1.0, "repetition_penalty": 1.2},
            },
            "voice": {"reading": "voice", "prompt": 150, "flow_prompt": 157, "queries": 32},
            "flow": {"encode": "enc", "velocity": "cfm", "steps": 10, "guidance": 0.7, "frames_per_code": 2},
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
                flow.flow.steps,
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
    }

    #[test]
    fn a_code_is_guided_penalized_and_cut_by_min_p() {
        let by = CodeSampling {
            temperature: 1.0,
            min_p: 0.5,
            top_p: 1.0,
            repetition_penalty: 2.0,
        };
        // Guided, code 1 leads; said before, it is halved below code 2.
        let cond = [0.0, 4.0, 3.0, -10.0];
        let uncond = [0.0, 2.0, 3.0, -10.0];
        assert_eq!(draw_code(&cond, &uncond, 0.5, &[], by, 0.0), 1);
        let greedy = CodeSampling {
            temperature: 0.0,
            ..by
        };
        assert_eq!(draw_code(&cond, &uncond, 0.5, &[1], greedy, 0.0), 2);
        // min-p leaves only the codes near the likeliest.
        for u in [0.0, 0.5, 0.999] {
            assert!(draw_code(&cond, &uncond, 0.5, &[], by, u) == 1);
        }
    }
}
