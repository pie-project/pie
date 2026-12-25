//! What a speech model hears of a clip, to speak in its voice: the one row
//! its speaker is ([`Speaker`]), or the clip's waveform read by an encoder's
//! stages, each a reading over the clip's rows, into a latent a frame; those
//! read whole by one more (`frames`), and each group of frames made a row of
//! the speech model's prompt (`rows`: [`Staged`]).

use crate::kv::Kv;
use crate::mel::Fbank;
use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, one};
use inferlet::model::max_pass_rows;
use inferlet::vocoder::{Resample, Resampler};
use serde::Deserialize;

/// Where a clip's prompt holds what the clip says, and the rows heard of it.
pub const TRANSCRIPT: &str = "{transcript}";
pub const HEARD: &str = "{heard}";

/// One of the encoder's stages, and the rows after one that it reads.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Stage {
    pub reading: String,
    pub ahead: u32,
}

/// What the model's meta states of how it hears a clip: how it is read, the
/// speech model's `input` that takes the rows, and the `prompt` a clip
/// stands in.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Meta {
    pub input: String,
    pub prompt: Vec<String>,
    #[serde(flatten)]
    pub reads: Reads,
}

/// How a clip is read: into one row its speaker is, or a row every so many
/// frames.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Reads {
    Speaker { speaker: Speaker },
    Staged(Staged),
}

/// A clip read into the one row its speaker is: its filterbank, the first
/// `seconds` of it in frames a multiple of `stride`, read into a row and a
/// score of each channel a frame (`frames`), and the channels' mean and
/// deviation under those scores into the speaker (`voice`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Speaker {
    pub frames: String,
    pub voice: String,
    pub mel: Fbank,
    pub seconds: usize,
    pub stride: usize,
}

/// A clip read in stages: the readings, a row's frames (`group`), the
/// clip's rate to the encoder's, a frame's samples at the first of them, and
/// the clips it takes.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Staged {
    pub stages: Vec<Stage>,
    pub frames: String,
    pub rows: String,
    pub group: usize,
    pub frame_samples: usize,
    pub resample: Resample,
    pub least_seconds: f32,
    pub most_frames: usize,
}

/// A clip heard: what it says, and the speech model's rows of it, `width`
/// wide.
pub struct Heard {
    pub text: String,
    pub rows: Vec<f32>,
    pub width: usize,
}

impl Meta {
    /// Its readings.
    #[must_use]
    pub fn readings(&self) -> Vec<&str> {
        match &self.reads {
            Reads::Speaker { speaker } => vec![&speaker.frames, &speaker.voice],
            Reads::Staged(by) => (by.stages.iter().map(|stage| stage.reading.as_str()))
                .chain([by.frames.as_str(), by.rows.as_str()])
                .collect(),
        }
    }

    /// The rate it hears a clip at.
    #[must_use]
    pub const fn rate(&self) -> u32 {
        match &self.reads {
            Reads::Speaker { speaker } => speaker.mel.rate,
            Reads::Staged(by) => by.resample.from as u32,
        }
    }

    /// The samples, at [`Meta::rate`], of the shortest clip it hears and of
    /// the longest, where a pass holds `rows` (0 bounds none): the frames of
    /// a clip read in stages each read every other, so they ride one pass.
    #[must_use]
    pub fn bounds(&self, rows: u32) -> (usize, usize) {
        match &self.reads {
            Reads::Speaker { speaker } => {
                let mel = &speaker.mel;
                (mel.window + (speaker.stride - 1) * mel.hop, usize::MAX)
            }
            Reads::Staged(by) => {
                let least = by.least_seconds * by.resample.from as f32;
                let rows = if rows == 0 { usize::MAX } else { rows as usize };
                let most = by.most_frames.min(rows) * by.frame_samples;
                (least.ceil() as usize, most)
            }
        }
    }

    /// Why a clip of `samples` is none it hears, of its [`Meta::bounds`].
    #[must_use]
    pub fn refusal(&self, samples: usize, (least, most): (usize, usize)) -> Option<String> {
        let seconds = |samples: usize| samples as f32 / self.rate() as f32;
        let said = |bound: String| {
            let of = seconds(samples);
            Some(format!(
                "{of:.1} s long, and this deployment hears one of {bound}"
            ))
        };
        if samples < least {
            return said(format!("{:.2} s or more", seconds(least)));
        }
        if samples > most {
            // Rounded down: a clip as long as it says is heard.
            return said(format!(
                "at most {:.1} s",
                (seconds(most) * 10.0).floor() / 10.0
            ));
        }
        None
    }

    /// The clip `samples`, at [`Meta::rate`] and within [`Meta::bounds`], as
    /// the speech model reads it, `text` what it says.
    ///
    /// # Errors
    ///
    /// A clip too short, or a fire the runtime refuses.
    pub async fn hear(&self, samples: &[f32], text: &str) -> Result<Heard> {
        for marker in self.prompt.iter().filter(|part| !part.starts_with('{')) {
            one(marker)?;
        }
        let pipe = Pipeline::new();
        let (rows, width) = match &self.reads {
            Reads::Speaker { speaker } => speaker.hear(samples, &pipe).await?,
            Reads::Staged(by) => by.hear(samples, &pipe).await?,
        };
        pipe.close();
        Ok(Heard {
            text: text.to_string(),
            rows,
            width,
        })
    }
}

impl Speaker {
    /// The speaker of `samples`, and its width.
    async fn hear(&self, samples: &[f32], pipe: &Pipeline) -> Result<(Vec<f32>, usize)> {
        let most = self.seconds * self.mel.rate as usize;
        let (mel, frames) = self.mel.rows(&samples[..samples.len().min(most)]);
        let n = frames - frames % self.stride;
        if n == 0 {
            return Err(format!("the clip is {} samples: too few", samples.len()));
        }
        let lane = Lane::of(&self.frames)?;
        let width = lane.width("hidden")? as usize;
        // One picture, its frames its height.
        let (rows, bins) = (n as u32, self.mel.bins);
        let mel = Channel::from_shaped([1, rows, 1, bins as u32], &mel[..n * bins]);
        let outputs = [("hidden", rows), ("scores", rows)];
        let read = lane.fire(&[("mel", &mel)], &outputs, pipe).await?;
        let [hidden, scores] = &read[..] else {
            return Err(format!("`{}` answers no two outputs", self.frames));
        };
        let pooled = pooled(hidden, scores, width);
        let lane = Lane::of(&self.voice)?;
        let voice = lane
            .clip(1, &[("pooled", &pooled[..])], &[("hidden", 1)], pipe)
            .await?;
        Ok((voice.concat(), lane.width("hidden")? as usize))
    }
}

/// Each channel's mean, then each one's deviation, over the rows of `hidden`
/// (`width` wide) under the softmax of its `scores` over them.
fn pooled(hidden: &[f32], scores: &[f32], width: usize) -> Vec<f32> {
    let of = |held: &[f32], channel: usize| -> Vec<f64> {
        (held.iter().skip(channel).step_by(width))
            .map(|&x| f64::from(x))
            .collect()
    };
    let (mut means, mut deviations) = (Vec::new(), Vec::new());
    for channel in 0..width {
        let (rows, scores) = (of(hidden, channel), of(scores, channel));
        let top = scores.iter().copied().fold(f64::MIN, f64::max);
        let by: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
        let total: f64 = by.iter().sum();
        let over = |of: &dyn Fn(f64) -> f64| -> f64 {
            rows.iter().zip(&by).map(|(&x, by)| of(x) * by).sum::<f64>() / total
        };
        let mean = over(&|x| x);
        let variance = over(&|x| (x - mean).powi(2));
        means.push(mean as f32);
        deviations.push(variance.max(1e-7).sqrt() as f32);
    }
    means.extend(deviations);
    means
}

impl Staged {
    /// The rows heard of `samples`, and their width.
    async fn hear(&self, samples: &[f32], pipe: &Pipeline) -> Result<(Vec<f32>, usize)> {
        let frames = samples.len().div_ceil(self.frame_samples);
        let mut rows = self.resampled(samples, frames);
        for Stage { reading, ahead } in &self.stages {
            rows = whole(reading, &rows, *ahead, pipe).await?;
        }
        // A frame reads every other: they ride one pass.
        let ahead = frames as u32;
        let heard = whole(&self.frames, &rows, ahead, pipe).await?;
        let lane = Lane::of(&self.rows)?;
        let n = frames.div_ceil(self.group) as u32;
        let (mut latents, mut read) = (rows, heard);
        for (name, held) in [("latents", &mut latents), ("heard", &mut read)] {
            // The last row's frames past the clip's end are none.
            held.resize((n * lane.input(name)?.width) as usize, 0.0);
        }
        let inputs = [("latents", &latents[..]), ("heard", &read[..])];
        let rows = lane.clip(n, &inputs, &[("hidden", n)], pipe).await?;
        Ok((rows.concat(), lane.width("hidden")? as usize))
    }

    /// `samples` in whole `frames` at the encoder's rate, resampled between
    /// a silent frame and two.
    fn resampled(&self, samples: &[f32], frames: usize) -> Vec<f32> {
        let a_frame = self.frame_samples;
        let mut padded = vec![0.0; (frames + 3) * a_frame];
        padded[a_frame..][..samples.len()].copy_from_slice(samples);
        let mut resampler = Resampler::new(self.resample);
        let mut out = resampler.push(&padded);
        out.extend(resampler.finish());
        let a_frame = a_frame * self.resample.to / self.resample.from;
        out[a_frame..][..frames * a_frame].to_vec()
    }
}

/// The passes `rows` rows are read in, each at most `most` (0 bounds none),
/// where a row reads `ahead` after it: what each reads, and where what it
/// reads for good ends, the next one's first.
fn passes(rows: u32, most: u32, ahead: u32) -> Option<Vec<(u32, u32, u32)>> {
    let most = if most == 0 { rows } else { most };
    let mut out = Vec::new();
    let mut from = 0;
    while from < rows {
        let to = (from + most).min(rows);
        let held = if to == rows {
            rows
        } else {
            to.checked_sub(ahead)?
        };
        if held <= from {
            return None;
        }
        out.push((from, to, held));
        from = held;
    }
    Some(out)
}

/// What `reading` makes of a clip's `rows`, side by side, where a row reads
/// `ahead` after it: the rows a pass reads without all of those are read
/// again by the next, and only then kept.
async fn whole(reading: &str, rows: &[f32], ahead: u32, pipe: &Pipeline) -> Result<Vec<f32>> {
    let lane = Lane::of(reading)?;
    let [input] = &lane.decl.inputs[..] else {
        return Err(format!("the clip's `{reading}` takes no one input"));
    };
    let (name, wide) = (input.name.clone(), input.width);
    let width = lane.width("hidden")?;
    let n = (rows.len() / wide as usize) as u32;
    let passes = passes(n, max_pass_rows(), ahead).ok_or_else(|| {
        format!(
            "the clip is {n} rows of `{reading}`, a row reading {ahead} on, and a pass holds {}",
            max_pass_rows()
        )
    })?;
    let mut kv = Kv::new(lane.clone(), 0)?;
    let mut made = Vec::new();
    for (from, to, held) in passes {
        kv.grow(to)?;
        let (count, kept) = (to - from, held - from);
        let part = &rows[(from * wide) as usize..(to * wide) as usize];
        let pass = kv.pass_folding(
            &lane,
            &Channel::from(vec![0i32; count as usize]),
            count,
            from,
            &[(&name, &Channel::from_shaped([count, wide], part))],
            &Channel::from_iter(0..kept),
            Fold::Count(&Channel::from([kept])),
        )?;
        let out = Channel::new([kept, width], dtype::f32);
        pass.epilogue(move || out.put(intrinsics::output_rows(0, "hidden", kept)));
        pass.submit(pipe)
            .with_context(|| format!("the `{reading}` fire"))?;
        made.push(out);
    }
    let mut all = Vec::new();
    for out in made {
        all.extend(out.take_host::<Vec<f32>>().await?);
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_is_kept_once_every_row_it_reads_is_read() {
        let cuts = passes(10, 6, 2).unwrap();
        assert_eq!(cuts, [(0, 6, 4), (4, 10, 10)]);
        assert_eq!(passes(10, 0, 9), Some(vec![(0, 10, 10)]));
        assert_eq!(passes(10, 6, 10), None);
    }

    /// A clip past the frames a pass holds is refused before a fire, by the
    /// seconds the deployment hears.
    #[test]
    fn a_clip_longer_than_a_pass_is_refused_by_its_seconds() {
        let meta = Meta {
            input: "clip".into(),
            prompt: vec![HEARD.into()],
            reads: Reads::Staged(Staged {
                stages: Vec::new(),
                frames: "f".into(),
                rows: "r".into(),
                group: 2,
                frame_samples: 2940,
                resample: Resample {
                    from: 44100,
                    to: 44160,
                    zeros: 16,
                    rolloff: 0.99,
                },
                least_seconds: 1.0,
                most_frames: 1024,
            }),
        };
        let bounds = meta.bounds(256);
        assert_eq!(bounds, (44100, 256 * 2940));
        assert_eq!(meta.refusal(256 * 2940, bounds), None);
        let why = meta.refusal(1_045_170, bounds).unwrap();
        assert_eq!(
            why,
            "23.7 s long, and this deployment hears one of at most 17.0 s"
        );
        assert_eq!(meta.refusal(1_045_170, meta.bounds(0)), None);
        assert!(meta.refusal(4410, bounds).is_some());
    }
}
