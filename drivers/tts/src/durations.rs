//! A non-autoregressive speaker over phonemes, as StyleTTS2 (Kokoro)
//! speaks: every phoneme's duration predicted at once, the phonemes'
//! rows aligned to frames by them, and the frames' F0, energy and audio
//! decoded whole. The model states the path by its meta's `durations`
//! ([`Meta`]) and its readings:
//!
//! - `voice`: a token id (`voice · voice_rows + phonemes - 1`) to its style
//!   row `style` (the decoder's `style` columns, then the predictor's);
//! - `plbert`: the phonemes' tokens to `bert_hidden` and `text_embed` rows;
//! - `text_conv`: the embedded rows (`embedded`, voxels) to `text_conv`;
//! - `lstm.<name>`: `lstm_steps` steps of a BiLSTM, their rows side by side
//!   (`fwd_x`, `bwd_x`, the states `fwd_h`, `fwd_c`, `bwd_h`, `bwd_c`, f32,
//!   and `style` where it reads one), to each step's `h` (`fwd_y`, `bwd_y`)
//!   and the last states: `lstm.text` over `text_conv`'s rows, then
//!   `lstm.p0`, `lstm.p1`, .. each over the one before from `bert_hidden`,
//!   `lstm.dur` over the last of them and `lstm.shared` over its rows
//!   aligned to frames;
//! - `duration`: `lstm.dur`'s rows (`x`) to each phoneme's `durations`
//!   logits, whose sigmoids sum to its frames;
//! - `prosody`: the aligned `lstm.shared` rows beside the prosody style
//!   (`features`, voxels) to `f0` and `energy`, `f0_frames` a frame;
//! - `source`: a sample's harmonic sines ([`SineSource`] of F0) to one
//!   `excitation`;
//! - `vocoder`: a frame's packed row (`features`: the text encoder's
//!   aligned row, its F0 and energy, the decoder style, and the
//!   `source_frames` STFT frames of the excitation from the frame's first,
//!   torch's frame 0 left out, channel-major) to the STFT bins
//!   (`magnitude`, `phase`) of the audio's frames past the first, which
//!   [`Stft::inverse`] turns to `frame_samples` samples a frame.
//!
//! The model reads phonemes (`input: "phonemes"`): its tokenizer maps each,
//! between `bos` and `eos`. A request's text is written in them as the
//! release's G2P does ([`crate::said`], by the language of its voice), or the
//! request gives them itself.

use inferlet::eta::prelude::*;
use inferlet::model;
use inferlet::vocoder::{SineSource, Stft};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// What the model states of its speech (`meta.durations`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Meta {
    /// The audio's sample rate.
    pub rate: u32,
    /// What it is told: `phonemes`.
    pub input: String,
    /// The language a voice speaks, by its name's first letter, where a text of
    /// it is read ([`crate::said`]).
    #[serde(default)]
    pub languages: BTreeMap<char, String>,
    pub bos: u32,
    pub eos: u32,
    /// The most tokens (phonemes, `bos` and `eos`) a request reads.
    pub max_tokens: usize,
    /// The voices, by the order their style rows are stacked in.
    pub voices: Vec<String>,
    /// A voice's style rows, one by the phonemes' count.
    pub voice_rows: u32,
    pub default_voice: String,
    /// The rows a fire steps an LSTM over.
    pub lstm_steps: usize,
    /// A style's columns: the decoder's, then as many the predictor's.
    pub style: usize,
    /// The samples a frame decodes to.
    pub frame_samples: usize,
    /// The F0 and energy values a frame has.
    pub f0_frames: usize,
    /// The excitation's STFT frames a frame packs.
    pub source_frames: usize,
    pub source: SineSource,
    pub istft: Stft,
}

impl Meta {
    /// The path `meta` states, none if it states no `durations`.
    ///
    /// # Errors
    ///
    /// A `durations` read unreadably, or an `input` not phonemes.
    pub fn of(meta: &Value) -> Option<Result<Meta>> {
        let v = meta.get("durations")?;
        Some(
            Meta::deserialize(v)
                .map_err(|why| format!("this model's meta `durations`: {why}"))
                .and_then(|m| {
                    if m.input == "phonemes" {
                        Ok(m)
                    } else {
                        Err(format!(
                            "a `durations` input `{}` is not read here",
                            m.input
                        ))
                    }
                }),
        )
    }

    /// This as the load seats it: a clip reads no more tokens than its text's
    /// rows bind.
    ///
    /// # Errors
    ///
    /// The model has no lane its text is read by.
    pub fn seated(mut self) -> Result<Meta> {
        let conv = Lane::of("text_conv")?;
        let rows = conv.most().chain([model::max_pass_rows()]);
        self.max_tokens = held(self.max_tokens, rows);
        Ok(self)
    }

    /// The voice `name` names (case aside).
    pub fn voice(&self, name: &str) -> Option<usize> {
        self.voices
            .iter()
            .position(|v| v.eq_ignore_ascii_case(name))
    }
}

/// A reading's lane.
struct Lane {
    reading: String,
    decl: model::LaneDecl,
}

impl Lane {
    fn of(reading: &str) -> Result<Lane> {
        let decl = model::lane_of(&[("reading", reading)])
            .map_err(|why| format!("this model has no `{reading}` lane: {why}"))?;
        Ok(Lane {
            reading: reading.to_string(),
            decl,
        })
    }

    fn reads(&self, name: &str) -> bool {
        self.decl.inputs.iter().any(|i| i.name == name)
    }

    /// The rows a lane may bind of its voxel inputs: what each states, and
    /// what a pass of this reading seats.
    fn most(&self) -> impl Iterator<Item = u32> + '_ {
        let reading = [("reading".to_string(), self.reading.clone())];
        // (none stated is 0)
        let pass = model::max_pass_voxels(&reading)
            .ok()
            .filter(|&rows| rows > 0);
        let voxels = (self.decl.inputs.iter()).filter(|i| i.axis == model::InputAxis::Voxel);
        voxels
            .filter_map(|i| i.rows.and_then(model::RowCount::most))
            .chain(pass)
    }

    fn width(&self, name: &str) -> Result<usize> {
        self.decl
            .outputs
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.width as usize)
            .ok_or_else(|| {
                let names: Vec<&str> = self.decl.outputs.iter().map(|o| o.name.as_str()).collect();
                format!(
                    "the `{}` lane writes no `{name}`: it writes {}",
                    self.reading,
                    names.join(", ")
                )
            })
    }

    fn pass(&self) -> Result<ForwardPass> {
        let pass = ForwardPass::new();
        pass.switch(0, "reading", &self.reading)?;
        Ok(pass)
    }

    /// One fire over `tokens`' rows, `inputs` (`[rows, width]` each, row
    /// major) bound, each of `outputs` read out a row.
    async fn rows(
        &self,
        tokens: &[u32],
        inputs: &[(&str, &[f32])],
        outputs: &[&str],
        pipe: &Pipeline,
    ) -> Result<Vec<Vec<f32>>> {
        let n = tokens.len() as u32;
        let pass = self.pass()?;
        // A lane of no tokens counts its rows by its inputs'.
        if self.decl.embeds {
            pass.embed(
                &Channel::from_iter(tokens.iter().map(|&t| t as i32)),
                &Channel::from([0u32, n]),
            )?;
        }
        for (name, data) in inputs {
            let width = (data.len() / n as usize) as u32;
            pass.input(0, name, &Channel::from_shaped([n, width], *data))?;
        }
        if self.decl.state {
            pass.state(&[&WorkingSet::new()], StateGeometry::default())?;
        }
        // An output of the readout rows is read by them; any other is
        // one row a token, read whole.
        let read_out = |name: &str| {
            self.decl
                .outputs
                .iter()
                .any(|o| o.name == name && o.readout)
        };
        if outputs.iter().any(|name| read_out(name)) {
            pass.readout(&Channel::from_iter(0..n))?;
        }
        let mut outs = Vec::with_capacity(outputs.len());
        for name in outputs {
            let w = self.width(name)? as u32;
            outs.push((
                (*name).to_string(),
                w,
                read_out(name),
                Channel::new([n, w], dtype::f32),
            ));
        }
        let puts: Vec<(String, u32, bool, Channel)> = outs.clone();
        pass.epilogue(move || {
            for (name, w, readout, ch) in &puts {
                let rows = if *readout {
                    intrinsics::output(0, name)
                } else {
                    intrinsics::output_rows(0, name, n)
                };
                ch.put(reshape(rows, [n, *w]));
            }
        });
        pass.submit(pipe)
            .with_context(|| format!("the `{}` fire", self.reading))?;
        let mut got = Vec::with_capacity(outs.len());
        for (_, _, _, ch) in outs {
            got.push(ch.take_host::<Vec<f32>>().await?);
        }
        Ok(got)
    }

    /// One fire over a clip of `frames` frames, its voxel `inputs` bound
    /// (`frames` rows each), each of `outputs` read out as the rows it
    /// writes (by name, how many).
    async fn clip(
        &self,
        frames: u32,
        inputs: &[(&str, &[f32])],
        outputs: &[(&str, u32)],
        pipe: &Pipeline,
    ) -> Result<Vec<Vec<f32>>> {
        let pass = self.pass()?;
        for (name, data) in inputs {
            let width = (data.len() / frames as usize) as u32;
            pass.input(0, name, &Channel::from_shaped([frames, 1, 1, width], *data))?;
        }
        let mut outs = Vec::with_capacity(outputs.len());
        for (name, rows) in outputs {
            let w = self.width(name)? as u32;
            outs.push((
                (*name).to_string(),
                *rows,
                w,
                Channel::new([*rows, w], dtype::f32),
            ));
        }
        let puts = outs.clone();
        pass.epilogue(move || {
            for (name, rows, w, ch) in &puts {
                ch.put(reshape(
                    intrinsics::output_rows(0, name, *rows),
                    [*rows, *w],
                ));
            }
        });
        pass.submit(pipe)
            .with_context(|| format!("the `{}` fire", self.reading))?;
        let mut got = Vec::with_capacity(outs.len());
        for (_, _, _, ch) in outs {
            got.push(ch.take_host::<Vec<f32>>().await?);
        }
        Ok(got)
    }

    /// The BiLSTM over `xs` (`width` a row), `steps` rows a fire, `style`
    /// beside each row where the lane reads one: each row's forward state,
    /// then its backward. It is one pass sent as often as it takes, each fire
    /// leaving the next its rows and its states on the device.
    async fn bilstm(
        &self,
        xs: &[f32],
        width: usize,
        steps: usize,
        style: &[f32],
        pipe: &Pipeline,
    ) -> Result<Vec<f32>> {
        let t = xs.len() / width;
        let half = self.width("fwd_h")?;
        let fires = t.div_ceil(steps);
        let (row, wide) = ((steps * width) as u32, (steps * half) as u32);
        // (a run past the last, which the last fire leaves and none reads)
        let table =
            |back| Channel::from_shaped([fires as u32 + 1, row], runs(xs, width, steps, back));
        let tables = [table(false), table(true)];
        let first =
            |back| Channel::from_shaped([1, row], &runs(xs, width, steps, back)[..row as usize]);
        let rows = [first(false), first(true)];
        let zeros = vec![0f32; half];
        let states: [Channel; 4] =
            std::array::from_fn(|_| Channel::from_shaped([1, half as u32], zeros.as_slice()));
        let at = Channel::from([1u32]);
        let said: [Channel; 2] =
            std::array::from_fn(|_| Channel::new([1, wide], dtype::f32).capacity(AHEAD as u32));
        let pass = self.pass()?;
        pass.release_on_drop();
        for (name, rows) in ["fwd_x", "bwd_x"].iter().zip(&rows) {
            pass.input(0, name, rows)?;
        }
        for (name, state) in STATES.iter().zip(&states) {
            pass.input(0, name, state)?;
        }
        if self.reads("style") {
            let style = Channel::from_shaped([1, style.len() as u32], style);
            pass.input(0, "style", &style)?;
        }
        pass.epilogue(move || {
            let out = |name, width| reshape(intrinsics::output_rows(0, name, 1), [1, width]);
            for (name, said) in ["fwd_y", "bwd_y"].iter().zip(&said) {
                said.put(out(name, wide));
            }
            for (name, state) in STATES.iter().zip(&states) {
                state.put(out(name, half as u32));
            }
            let next = at.take();
            for (table, rows) in tables.iter().zip(&rows) {
                rows.put(reshape(gather(table.read(), &next), [1, row]));
            }
            at.put(&next + 1u32);
        });
        // (no more on their way than the channels hold)
        let mut out = vec![0f32; t * 2 * half];
        let (frame, mut sent) = (frame_size().min(AHEAD), 0);
        for (fire, from) in (0..t).step_by(steps).enumerate() {
            while sent < fires && sent + frame <= fire + AHEAD {
                let slots = vec![Some(&pass); frame.min(fires - sent)];
                submit_frame(pipe, &slots)
                    .with_context(|| format!("the `{}` fires", self.reading))?;
                sent += slots.len();
            }
            let forward: Vec<f32> = said[0].take_host().await?;
            let backward: Vec<f32> = said[1].take_host().await?;
            let rows = forward.chunks(half).zip(backward.chunks(half));
            for (at, (f, b)) in (from..t).zip(rows) {
                out[at * 2 * half..][..half].copy_from_slice(f);
                out[(t - 1 - at) * 2 * half + half..][..half].copy_from_slice(b);
            }
        }
        Ok(out)
    }
}

/// The most of an LSTM's fires on their way, whose rows its channels hold.
const AHEAD: usize = 32;
/// A BiLSTM's state, as its lane names it.
const STATES: [&str; 4] = ["fwd_h", "fwd_c", "bwd_h", "bwd_c"];

/// The rows of `xs` in runs of `steps` side by side, and a run more, `back`
/// from its last row on: zeros past its end, which either way come after every
/// row, so no state that is read has seen them.
fn runs(xs: &[f32], width: usize, steps: usize, back: bool) -> Vec<f32> {
    let t = xs.len() / width;
    let mut out = vec![0f32; (t.div_ceil(steps) + 1) * steps * width];
    for (row, out) in (0..t).zip(out.chunks_mut(width)) {
        let row = if back { t - 1 - row } else { row };
        out.copy_from_slice(&xs[row * width..][..width]);
    }
    out
}

/// Each row of `rows` (`width` a row) repeated as many times as `dur` says.
fn aligned(rows: &[f32], width: usize, dur: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(dur.iter().sum::<usize>() * width);
    for (i, &d) in dur.iter().enumerate() {
        for _ in 0..d {
            out.extend_from_slice(&rows[i * width..][..width]);
        }
    }
    out
}

/// The most tokens a clip of this load reads of the model's `most`: the fewest
/// rows an input of one a token binds.
fn held(most: usize, rows: impl IntoIterator<Item = u32>) -> usize {
    (rows.into_iter()).fold(most, |most, rows| most.min(rows as usize))
}

/// The most frames one clip holds: the fewest each bound allows, a bound
/// the rows (`most`) a voxel input binds of `per` rows a frame. None where
/// no input states one.
fn longest(bounds: impl IntoIterator<Item = (u32, usize)>) -> Option<usize> {
    bounds
        .into_iter()
        .map(|(most, per)| most as usize / per.max(1))
        .min()
}

/// Speech longer than one clip of this load holds: its audio's seconds and
/// the most one clip speaks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TooLong {
    pub seconds: f64,
    pub most: f64,
}

impl std::fmt::Display for TooLong {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "`input` speaks for {:.2} s, past the {:.2} s this load speaks in one clip",
            self.seconds, self.most
        )?;
        if self.most > 0.0 {
            f.write_str(": a shorter text or a higher speed fits")
        } else {
            f.write_str(": its clip holds no frame, so no text fits")
        }
    }
}

/// A phoneme's frames of its duration logits at `speed`: their sigmoids
/// summed, over the speed, rounded half to even (as `torch.round`), at
/// least one.
fn frames_of(logits: &[f32], speed: f32) -> usize {
    let sum: f32 = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).sum();
    ((sum / speed).round_ties_even() as usize).max(1)
}

/// The tokens `phonemes` reads as: each the tokenizer maps, between `bos`
/// and `eos`.
///
/// # Errors
///
/// No phoneme the model reads, or more than a clip holds.
pub fn tokens(meta: &Meta, phonemes: &str) -> Result<Vec<u32>> {
    let ids = model::encode(phonemes);
    if ids.is_empty() {
        return Err("`input` holds no phoneme this model reads".into());
    }
    let mut out = Vec::with_capacity(ids.len() + 2);
    out.push(meta.bos);
    out.extend(ids);
    out.push(meta.eos);
    if out.len() > meta.max_tokens {
        return Err(format!(
            "`input` reads as {} tokens, past the {} one clip of this load reads",
            out.len(),
            meta.max_tokens
        ));
    }
    Ok(out)
}

/// The audio of `phonemes` in voice `voice` (its index) at `speed` (each
/// phoneme's frames over it, as the release divides them), `seed` drawing the
/// source's phases and noise.
///
/// Speech its frames hold past one clip of this load is not spoken: its
/// [`TooLong`].
///
/// # Errors
///
/// A reading the model lacks, or a fire that fails.
pub async fn speak(
    meta: &Meta,
    phonemes: &str,
    voice: usize,
    speed: f64,
    seed: u64,
) -> Result<std::result::Result<Vec<f32>, TooLong>> {
    let pipe = Pipeline::new();
    let tokens = tokens(meta, phonemes)?;
    let n = tokens.len();
    let lane = Lane::of;

    // The style row for this many phonemes (the release's `pack[len - 1]`).
    let count = phonemes.chars().count().clamp(1, meta.voice_rows as usize);
    let row = voice as u32 * meta.voice_rows + count as u32 - 1;
    let style = lane("voice")?
        .rows(&[row], &[], &["style"], &pipe)
        .await?
        .remove(0);
    if style.len() != 2 * meta.style {
        return Err(format!(
            "a style row of {} columns, not twice {}",
            style.len(),
            meta.style
        ));
    }
    let (s_dec, s_pros) = style.split_at(meta.style);

    let mut text = lane("plbert")?
        .rows(&tokens, &[], &["bert_hidden", "text_embed"], &pipe)
        .await?;
    let embedded = text.pop().unwrap_or_default();
    let bert = text.pop().unwrap_or_default();
    let width = bert.len() / n;

    let conv = lane("text_conv")?;
    let t_conv = conv
        .clip(
            n as u32,
            &[("embedded", &embedded)],
            &[("text_conv", n as u32)],
            &pipe,
        )
        .await?
        .remove(0);
    let steps = meta.lstm_steps.max(1);
    let t_en = lane("lstm.text")?
        .bilstm(&t_conv, width, steps, &[], &pipe)
        .await?;

    let mut d = bert;
    for i in 0.. {
        let Ok(step) = Lane::of(&format!("lstm.p{i}")) else {
            break;
        };
        d = step.bilstm(&d, width, steps, s_pros, &pipe).await?;
    }
    let dur_rows = lane("lstm.dur")?
        .bilstm(&d, width, steps, s_pros, &pipe)
        .await?;
    let logits = lane("duration")?
        .rows(&vec![0; n], &[("x", &dur_rows)], &["durations"], &pipe)
        .await?
        .remove(0);
    let per = logits.len() / n;
    let dur: Vec<usize> = logits
        .chunks(per)
        .map(|logits| frames_of(logits, speed as f32))
        .collect();
    let frames: usize = dur.iter().sum();
    // A clip's frames bind the prosody's and vocoder's rows one a frame,
    // the source's a sample each.
    let (prosody, source, vocoder) = (lane("prosody")?, lane("source")?, lane("vocoder")?);
    let bounds = [(&prosody, 1), (&source, meta.frame_samples), (&vocoder, 1)]
        .into_iter()
        .flat_map(|(lane, per)| lane.most().map(move |most| (most, per)));
    if let Some(most) = longest(bounds)
        && frames > most
    {
        let seconds = |frames: usize| (frames * meta.frame_samples) as f64 / f64::from(meta.rate);
        return Ok(Err(TooLong {
            seconds: seconds(frames),
            most: seconds(most),
        }));
    }

    let shared_in = aligned(&d, width, &dur);
    let shared = lane("lstm.shared")?
        .bilstm(&shared_in, width, steps, s_pros, &pipe)
        .await?;
    let fr = meta.f0_frames;
    let mut pros = prosody
        .clip(
            frames as u32,
            &[("aligned", &shared), ("style", &s_pros.repeat(frames))],
            &[
                ("f0", (frames * fr) as u32),
                ("energy", (frames * fr) as u32),
            ],
            &pipe,
        )
        .await?;
    let energy = pros.pop().unwrap_or_default();
    let f0 = pros.pop().unwrap_or_default();

    // The source: F0 held over each value's samples, its sines merged, its
    // STFT the vocoder reads past torch's frame 0.
    let per_f0 = meta.frame_samples / fr;
    let samples = frames * meta.frame_samples;
    let f0_samples: Vec<f32> = f0
        .iter()
        .flat_map(|&v| std::iter::repeat_n(v, per_f0))
        .collect();
    let sines = meta.source.sines(&f0_samples, seed);
    let excitation = source
        .clip(
            samples as u32,
            &[("sines", &sines)],
            &[("excitation", samples as u32)],
            &pipe,
        )
        .await?
        .remove(0);
    let spec = meta.istft.forward(&excitation);
    let bins = spec.bins;
    let sf = meta.source_frames;
    if spec.frames != frames * sf + 1 {
        return Err(format!(
            "{samples} samples make {} STFT frames, not {} a frame and one",
            spec.frames, sf
        ));
    }

    let asr = aligned(&t_en, width, &dur);
    let mut source = Vec::with_capacity(frames * sf * 2 * bins);
    for q in 0..frames {
        for plane in [&spec.magnitude, &spec.phase] {
            for b in 0..bins {
                for j in 0..sf {
                    source.push(plane[(1 + q * sf + j) * bins + b]);
                }
            }
        }
    }
    let out_frames = (frames * sf) as u32;
    let mut bins_out = vocoder
        .clip(
            frames as u32,
            &[
                ("aligned", &asr),
                ("f0", &f0),
                ("energy", &energy),
                ("style", &s_dec.repeat(frames)),
                ("source", &source),
            ],
            &[("magnitude", out_frames), ("phase", out_frames)],
            &pipe,
        )
        .await?;
    let phase = bins_out.pop().unwrap_or_default();
    let magnitude = bins_out.pop().unwrap_or_default();
    // torch's frame 0, which the vocoder does not write: silent
    let mut mag = vec![0f32; bins];
    mag.extend(magnitude);
    let mut ph = vec![0f32; bins];
    ph.extend(phase);
    let wave = meta.istft.inverse(frames * sf + 1, &mag, &ph);
    Ok(Ok(wave.into_iter().map(|x| x.clamp(-1.0, 1.0)).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_past_the_rows_is_filled_up_after_them() {
        let rows = [1.0, 2.0, 3.0];
        assert_eq!(runs(&rows, 1, 2, false), [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]);
        assert_eq!(runs(&rows, 1, 2, true), [3.0, 2.0, 1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn a_phoneme_is_held_for_its_frames() {
        // sigmoids of 50 logits: 2.4 frames rounds to 2, none to 1
        let mut logits = vec![-20.0f32; 50];
        logits[0] = 20.0;
        logits[1] = 20.0;
        logits[2] = -0.405;
        assert_eq!(frames_of(&logits, 1.0), 2);
        assert_eq!(frames_of(&[-20.0; 50], 1.0), 1);
        assert_eq!(
            aligned(&[1.0, 2.0, 3.0, 4.0], 2, &[2, 1]),
            [1.0, 2.0, 1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn a_clip_reads_no_more_tokens_than_the_load_seats() {
        assert_eq!(held(512, [472, 4096]), 472);
        assert_eq!(held(512, [4096]), 512);
        assert_eq!(held(512, []), 512);
    }

    #[test]
    fn a_clip_holds_the_fewest_frames_its_inputs_bind() {
        // features a row a frame, sines 600 rows a frame: the sines bind
        assert_eq!(
            longest([(25_600, 1), (545_965, 600), (25_600, 1)]),
            Some(909)
        );
        assert_eq!(longest([(512, 1), (512, 600)]), Some(0));
        // an input stating no most bounds nothing
        assert_eq!(longest([]), None);
        let past = TooLong {
            seconds: 23.55,
            most: 22.7,
        };
        assert_eq!(
            past.to_string(),
            "`input` speaks for 23.55 s, past the 22.70 s this load speaks in one clip: a \
             shorter text or a higher speed fits"
        );
        let none = TooLong {
            seconds: 4.4,
            most: 0.0,
        };
        assert!(
            none.to_string()
                .ends_with("its clip holds no frame, so no text fits")
        );
    }

    #[test]
    fn a_model_states_its_path_by_its_meta() {
        let meta = serde_json::json!({"durations": {
            "rate": 24000, "input": "phonemes", "bos": 0, "eos": 0, "max_tokens": 512,
            "voices": ["af_heart", "am_adam"], "voice_rows": 510, "default_voice": "af_heart",
            "lstm_steps": 16, "style": 128, "frame_samples": 600, "f0_frames": 2, "source_frames": 120,
            "source": {"rate": 24000, "harmonics": 9, "integrate": 300, "sine_amp": 0.1,
                       "noise_std": 0.003, "voiced_threshold": 10.0},
            "istft": {"n_fft": 20, "hop": 5, "win_length": 20}}});
        let m = Meta::of(&meta).unwrap().unwrap();
        assert_eq!(m.voice("AM_ADAM"), Some(1));
        assert_eq!(m.istft.bins(), 11);
        assert!(Meta::of(&serde_json::json!({"codec": {}})).is_none());
    }

    #[test]
    fn a_phoneme_spoken_faster_is_held_for_fewer_frames() {
        // eight sigmoids of 1: eight frames, four at twice the speed
        let held = [20.0f32; 8];
        assert_eq!(frames_of(&held, 1.0), 8);
        assert_eq!(frames_of(&held, 2.0), 4);
        // 5 frames at speed 2 are 2.5, and 7 are 3.5: a tie goes to the even
        assert_eq!(frames_of(&[20.0f32; 5], 2.0), 2);
        assert_eq!(frames_of(&[20.0f32; 7], 2.0), 4);
    }
}
