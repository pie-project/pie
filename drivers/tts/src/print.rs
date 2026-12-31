//! What a flow model ([`crate::flow`]) hears of a clip, to speak in its voice:
//! the clip's start as speech codes, the LM's and the decoder's prompts, and
//! as the decoder's mel, and who speaks it, twice over: the decoder's speaker,
//! read off that start, and the LM's, read off the whole clip in partials.

use crate::clip::{seated, too_long};
use crate::mel::{Fbank, Slaney};
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::model::{InputAxis, max_pass_rows};
use media::mel::{Bank, Edge, Scale, Spec, Spectrum, log_mel};
use serde::Deserialize;
use std::collections::VecDeque;

/// The clip's codes: the readings of its log-mel (Whisper's, `bins` bands of
/// an FFT of `n_fft` every `hop`) and of what that leaves.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Codes {
    pub mel: String,
    pub codes: String,
    pub bins: usize,
    pub n_fft: usize,
    pub hop: usize,
}

/// The decoder's speaker: its reading, over its filterbank.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Speaker {
    pub reading: String,
    pub mel: Fbank,
}

/// The most of a recurrent reading's fires sent before the first is waited for.
const AHEAD: usize = 32;

/// The LM's speaker: a recurrent reading, a `step` a frame of the partials
/// side by side, which answers each one's voice as it stands (`partial`).
/// The clip is cut where it is `quiet_db` under its peak at either end, and its
/// mel in partials of `frames` every `step_frames`, one past its end where it
/// holds `least` of it.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Voice {
    pub step: String,
    pub mel: Slaney,
    pub quiet_db: f64,
    pub frames: usize,
    pub step_frames: usize,
    pub least: f64,
}

/// What a flow model's meta states of how it hears a clip: at `rate`, but the
/// decoder's mel at its own; the seconds the LM's codes and the decoder's
/// prompt are of; and the `reading` that makes both speakers rows.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Clip {
    pub rate: u32,
    pub codes: Codes,
    pub speaker: Speaker,
    pub voice: Voice,
    pub reading: String,
    pub prompt_mel: Slaney,
    pub flow_seconds: usize,
    pub lm_seconds: usize,
}

/// A clip heard.
pub struct Heard {
    pub lm_tokens: Vec<u32>,
    pub flow_tokens: Vec<u32>,
    pub prompt_mel: Vec<f32>,
    /// The LM's row of its speaker, and the decoder's.
    pub speaker: Vec<f32>,
    pub flow_speaker: Vec<f32>,
}

/// The rows a convolution of stride 2, padded to keep both ends, leaves of `n`.
const fn halved(n: usize) -> usize {
    n.div_ceil(2)
}

impl Codes {
    /// The codes of `samples`.
    async fn of(&self, samples: &[f32], rate: u32, pipe: &Pipeline) -> Result<Vec<u32>> {
        let spec = Spec {
            rate,
            mels: self.bins,
            n_fft: self.n_fft,
            hop: self.hop,
            window: self.n_fft,
            symmetric: false,
            preemphasis: None,
            edge: Edge::Reflect,
            spectrum: Spectrum::Power,
            bank: Bank::Slaney,
            scale: Scale::Peak,
            trim: 0,
        };
        let (bands, frames) = log_mel(samples, spec);
        let rows: Vec<f32> = (0..frames)
            .flat_map(|t| bands.iter().skip(t).step_by(frames).copied())
            .collect();
        let n = halved(halved(frames)) as u32;
        let lane = Lane::of(&self.mel)?;
        let mel = lane.input_on(InputAxis::Voxel)?.name.as_str();
        let features = lane
            .clip(frames as u32, &[(mel, &rows[..])], &[("features", n)], pipe)
            .await?
            .concat();
        let lane = Lane::of(&self.codes)?;
        let wide = lane.input("features")?.width;
        let features = Channel::from_shaped([n, 1, 1, wide], &features[..]);
        let at: Vec<i32> = (0..n as i32).collect();
        let at = Channel::from_shaped([n, 1, 1, 1], &at[..]);
        let codes = lane
            .fire(
                &[("features", &features), ("at", &at)],
                &[("codes", n)],
                pipe,
            )
            .await?;
        Ok(codes.concat().iter().map(|c| c.round() as u32).collect())
    }
}

impl Speaker {
    /// Each channel's mean over the clip's rows, then each one's deviation
    /// (over one row fewer).
    async fn pooled(&self, samples: &[f32], pipe: &Pipeline) -> Result<Vec<f32>> {
        let (mel, frames) = self.mel.rows(samples);
        let lane = Lane::of(&self.reading)?;
        let bands = lane.input_on(InputAxis::Voxel)?;
        let (rows, width) = (halved(frames), lane.width("hidden")? as usize);
        let hidden = lane
            .clip(
                frames as u32,
                &[(bands.name.as_str(), &mel[..])],
                &[("hidden", rows as u32)],
                pipe,
            )
            .await?
            .concat();
        let mut pooled = vec![0f32; 2 * width];
        for channel in 0..width {
            let of = || {
                hidden
                    .iter()
                    .skip(channel)
                    .step_by(width)
                    .map(|&x| f64::from(x))
            };
            let mean = of().sum::<f64>() / rows as f64;
            let off = of().map(|x| (x - mean).powi(2)).sum::<f64>();
            pooled[channel] = mean as f32;
            pooled[width + channel] = (off / (rows - 1).max(1) as f64).sqrt() as f32;
        }
        Ok(pooled)
    }
}

/// `samples` without the quiet at either end: from the first to the last of
/// their frames (librosa's: 2048 samples, centred, every 512) within `db` of
/// the loudest.
fn trimmed(samples: &[f32], db: f64) -> &[f32] {
    const WINDOW: usize = 2048;
    const HOP: usize = 512;
    let power: Vec<f64> = (0..=samples.len() / HOP)
        .map(|t| {
            let at =
                (t * HOP).saturating_sub(WINDOW / 2)..(t * HOP + WINDOW / 2).min(samples.len());
            samples[at].iter().map(|&x| f64::from(x).powi(2)).sum()
        })
        .collect();
    let least = power.iter().copied().fold(0.0, f64::max) * 10f64.powf(-db / 10.0);
    let loud = |power: &f64| *power > least;
    match (power.iter().position(loud), power.iter().rposition(loud)) {
        (Some(from), Some(to)) => &samples[from * HOP..((to + 1) * HOP).min(samples.len())],
        _ => samples,
    }
}

/// The partials of `size` frames, one every `step`, that a clip of `frames` is
/// read in: one past its end where at least `least` of it is there, or where
/// there is no other.
fn partials(frames: usize, size: usize, step: usize, least: f64) -> usize {
    let room = (frames + step).saturating_sub(size);
    let (whole, left) = (room / step, room % step);
    let there = (left + size - step) as f64 / size as f64;
    whole + usize::from(whole == 0 || there >= least)
}

impl Voice {
    /// The voice of `samples`, at unit length.
    async fn of(&self, samples: &[f32], pipe: &Pipeline) -> Result<Vec<f32>> {
        let (mel, frames) = self.mel.rows(trimmed(samples, self.quiet_db));
        if frames == 0 {
            return Err("the clip is too short to tell its speaker".into());
        }
        let bins = self.mel.bins;
        let n = partials(frames, self.frames, self.step_frames, self.least);
        let step = Lane::of(&self.step)?;
        let most = match max_pass_rows() as usize {
            0 => n,
            most => most,
        };
        // Its states, by the names it takes and leaves them under.
        let names: Vec<&str> = (step.decl.inputs.iter().map(|i| i.name.as_str()))
            .filter(|name| *name != "x")
            .collect();
        let mut sum = vec![0f32; step.width("partial")? as usize];
        for from in (0..n).step_by(most) {
            let rows = most.min(n - from);
            // (its states stay on the device from one fire to the next)
            let shape = |name: &str| Ok::<_, String>([rows as u32, step.width(name)?]);
            let mut states = Vec::new();
            for name in &names {
                let shape = shape(name)?;
                let zeros = vec![0f32; rows * shape[1] as usize];
                states.push(Channel::from_shaped(shape, zeros.as_slice()));
            }
            let mut said = VecDeque::new();
            for t in 0..self.frames {
                let mut x = vec![0f32; rows * bins];
                for (row, x) in x.chunks_mut(bins).enumerate() {
                    let at = (from + row) * self.step_frames + t;
                    if at < frames {
                        x.copy_from_slice(&mel[at * bins..][..bins]);
                    }
                }
                let pass = step.pass()?;
                pass.release_on_drop();
                pass.input(
                    0,
                    "x",
                    &Channel::from_shaped([rows as u32, bins as u32], x.as_slice()),
                )?;
                let mut puts = Vec::new();
                for (name, state) in names.iter().zip(&mut states) {
                    pass.input(0, name, state)?;
                    *state = Channel::new(shape(name)?, dtype::f32).queued();
                    puts.push(((*name).to_string(), *state));
                }
                let voice = Channel::new(shape("partial")?, dtype::f32);
                puts.push(("partial".into(), voice));
                pass.epilogue(move || {
                    for (name, ch) in &puts {
                        ch.put(intrinsics::output_rows(0, name, rows as u32));
                    }
                });
                pass.submit(pipe)
                    .with_context(|| format!("the `{}` fire", step.reading))?;
                // (a pass held till its voice is read: dropped, it takes that along)
                said.push_back((voice, pass));
                if said.len() > AHEAD {
                    let (voice, _pass) = said.pop_front().expect("a fire in flight");
                    voice.take_host::<Vec<f32>>().await?;
                }
            }
            let mut voices = Vec::new();
            for (voice, _pass) in said {
                voices = voice.take_host::<Vec<f32>>().await?;
            }
            for (i, x) in voices.iter().enumerate() {
                let at = i % sum.len();
                sum[at] += x;
            }
        }
        let length = sum.iter().map(|x| x * x).sum::<f32>().sqrt();
        Ok(sum.iter().map(|x| x / length).collect())
    }
}

impl Clip {
    /// Why a clip of `samples`, at the decoder's mel's rate, is none this
    /// deployment hears: its first `flow_seconds` are read, each part whole.
    ///
    /// # Errors
    ///
    /// A reading the model has not.
    pub fn refusal(&self, samples: usize) -> Result<Option<String>> {
        let own = self.prompt_mel.rate as usize;
        let (mel, codes) = (seated(&self.codes.mel, 1)?, seated(&self.codes.codes, 1)?);
        let speaker = seated(&self.speaker.reading, 1)?;
        too_long(samples, self.prompt_mel.rate, |samples| {
            let read = samples.min(self.flow_seconds * own) * self.rate as usize / own;
            let frames = read / self.codes.hop + 1;
            Ok(frames <= mel
                && halved(halved(frames)) <= codes
                && self.speaker.mel.frames(read) <= speaker)
        })
    }

    /// The clip `samples`, at the decoder's mel's rate.
    ///
    /// # Errors
    ///
    /// A clip too short, or a fire the runtime refuses.
    pub async fn hear(&self, samples: &[f32], pipe: &Pipeline) -> Result<Heard> {
        let own = self.prompt_mel.rate;
        let start = &samples[..samples.len().min(self.flow_seconds * own as usize)];
        let (prompt_mel, frames) = self.prompt_mel.rows(start);
        let whole = media::clip::resample(samples, own, self.rate);
        let first = |seconds: usize| &whole[..whole.len().min(seconds * self.rate as usize)];
        if frames < 2 || first(1).len() < self.speaker.mel.window {
            return Err("the clip is too short to speak in its voice".into());
        }
        let lm_tokens = (self.codes)
            .of(first(self.lm_seconds), self.rate, pipe)
            .await?;
        let start = first(self.flow_seconds);
        let mut flow_tokens = self.codes.of(start, self.rate, pipe).await?;
        // (two of its frames a code)
        flow_tokens.truncate(frames / 2);
        let pooled = self.speaker.pooled(start, pipe).await?;
        let voice = self.voice.of(&whole, pipe).await?;
        let rows = Lane::of(&self.reading)?
            .clip(
                1,
                &[("voice", &voice[..]), ("pooled", &pooled[..])],
                &[("speaker", 1), ("flow_speaker", 1)],
                pipe,
            )
            .await?;
        let [speaker, flow_speaker] =
            <[Vec<f32>; 2]>::try_from(rows).map_err(|_| "two speakers' rows")?;
        Ok(Heard {
            lm_tokens,
            flow_tokens,
            prompt_mel,
            speaker,
            flow_speaker,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The release's `get_num_wins`, at its 160 frames every 77.
    #[test]
    fn a_clip_is_read_in_partials_and_one_past_its_end_where_most_of_it_is_there() {
        let of = |frames| partials(frames, 160, 77, 0.8);
        assert_eq!(
            [of(20), of(160), of(204), of(205), of(237)],
            [1, 1, 1, 2, 2]
        );
    }

    #[test]
    fn a_clip_loses_the_quiet_at_its_ends() {
        let mut x = vec![0f32; 16_000];
        x[6000..10_000].fill(0.5);
        let kept = trimmed(&x, 20.0);
        assert!((4000..8000).contains(&kept.len()), "{}", kept.len());
        assert_eq!(trimmed(&[0.0; 4000], 20.0).len(), 4000);
    }
}
