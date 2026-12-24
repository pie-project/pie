//! A flow-matching decoder prompted by a reference voice, as F5-TTS is:
//! the frames sampled from seeded noise by the model's sampling
//! ([`Sampling`]) beside the reference's mel and the text's rows
//! ([`crate::reference`]), then its vocoder's STFT bins inverted on the
//! host. A model is spoken this way where its meta states a `reference`
//! ([`Meta`]).

use crate::reference::{Reference, ReferenceMeta};
use crate::sample::Rng;
use crate::sampler::Sampling;
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::vocoder::Stft;
use serde::Deserialize;
use serde_json::Value;

type Result<T> = std::result::Result<T, String>;

/// The vocoder: its reading of the mel into STFT bins (`magnitude`,
/// `phase`), and how the host inverts them (`istft`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Vocoder {
    pub reading: String,
    pub istft: Stft,
}

/// What a model prompted by a reference voice states: the reference's
/// part, the velocity's reading, the times' reading (by default
/// `schedule`), how it samples, its vocoder, the rate it speaks at, and
/// the most frames a clip is sampled in (its release's cap, the
/// vocoder's rows stated by the same).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Meta {
    pub reference: ReferenceMeta,
    pub velocity: String,
    #[serde(default = "schedule_reading")]
    pub schedule: String,
    pub sampling: Sampling,
    pub vocoder: Vocoder,
    pub rate: u32,
    pub max_frames: usize,
}

fn schedule_reading() -> String {
    "schedule".into()
}

impl Meta {
    /// The reference-voice program `meta` states, or none where it states
    /// no `reference`.
    ///
    /// # Errors
    ///
    /// A meta stating a `reference` whose keys are missing or unreadable.
    pub fn of(meta: &Value) -> Result<Option<Meta>> {
        if meta.get("reference").is_none() {
            return Ok(None);
        }
        Meta::deserialize(meta)
            .map(Some)
            .map_err(|why| format!("this model's reference-voice meta: {why}"))
    }
}

/// The bound program of a model prompted by a reference voice.
pub struct Voiced {
    pub meta: Meta,
    text: Lane,
    velocity: Lane,
    schedule: Lane,
    vocoder: Lane,
}

impl Voiced {
    /// The program `meta` states.
    ///
    /// # Errors
    ///
    /// A reading `meta` names that the model lacks.
    pub fn bind(meta: Meta) -> Result<Voiced> {
        Ok(Voiced {
            text: Lane::of(&meta.reference.text)?,
            velocity: Lane::of(&meta.velocity)?,
            schedule: Lane::of(&meta.schedule)?,
            vocoder: Lane::of(&meta.vocoder.reading)?,
            meta,
        })
    }

    #[must_use]
    pub fn rate(&self) -> u32 {
        self.meta.rate
    }

    /// The most frames a chunk of `text` takes beside `reference`.
    #[must_use]
    pub fn frames(&self, reference: &Reference, text: &str) -> usize {
        let r = &self.meta.reference;
        let (heard, _) = r.heard(reference, self.meta.rate);
        r.chunked(reference, heard.len(), self.meta.rate, text)
            .iter()
            .map(|chunk| r.frames(heard.len(), reference, chunk).1)
            .max()
            .unwrap_or(0)
    }

    /// Whether `frames` frames a lane fit one fire of both lanes: the rows
    /// it binds, and the rows each of its fires reads out (the text's rows
    /// and the velocity's, a row a frame of each lane). `Err` says which
    /// bound it passes.
    ///
    /// # Errors
    ///
    /// Frames past the model's `max_frames`, the rows one pass binds, or the
    /// rows one of its outputs reads out.
    pub fn fits(&self, frames: usize) -> Result<()> {
        if frames > self.meta.max_frames {
            return Err(format!(
                "the model samples a clip in at most {} frames",
                self.meta.max_frames
            ));
        }
        let rows = 2 * frames;
        let binds = inferlet::model::max_pass_rows() as usize;
        if binds > 0 && rows > binds {
            return Err(format!("a fire binds {binds} rows"));
        }
        for (lane, name) in [(&self.text, "text_feat"), (&self.velocity, "velocity")] {
            let most = (lane.decl.outputs.iter())
                .find(|o| o.name == name)
                .map_or(0, |o| o.max_rows as usize);
            if most > 0 && rows > most {
                return Err(format!(
                    "a fire of `{}` reads out {most} rows of `{name}`",
                    lane.reading
                ));
            }
        }
        Ok(())
    }

    /// `text` spoken in `reference`'s voice, sampled `by` from noise
    /// `seed` draws: mono samples at [`Voiced::rate`]. A long text is
    /// spoken in the reference's chunks, each beside the reference, lowered
    /// by the gain the reference was raised by, and joined.
    ///
    /// # Errors
    ///
    /// A reference or text the model cannot hold, or a failure of the
    /// model's.
    pub async fn speak(
        &self,
        reference: &Reference,
        text: &str,
        by: &Sampling,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let (r, rate) = (&self.meta.reference, self.meta.rate);
        let pipe = Pipeline::new();
        let mut rng = Rng::new(seed);
        let mels = self.velocity.width("velocity")? as usize;
        let times = by.times(&self.schedule).await?;
        let (heard, _) = r.heard(reference, rate);
        let mut waves = Vec::new();
        for chunk in r.chunked(reference, heard.len(), rate, text) {
            let p = r.prompt(&self.text, reference, rate, &chunk, &pipe).await?;
            let made = self
                .integrate(&p.steady, p.frames, mels, by, &times, &mut rng, &pipe)
                .await?;
            // The frames the reference holds are its own; the rest are
            // spoken.
            let heard = p.heard.len() / mels;
            let mut spoken = made[p.held * mels..].to_vec();
            for (f, row) in spoken.chunks_mut(mels).enumerate() {
                if p.held + f < heard {
                    row.copy_from_slice(&p.heard[(p.held + f) * mels..][..mels]);
                }
            }
            let audio = self.vocode(&spoken, spoken.len() / mels, &pipe).await?;
            waves.push(audio.into_iter().map(|s| s / p.gain).collect());
        }
        pipe.close();
        Ok(r.chunks.joined(waves, rate))
    }

    /// The frames sampled from noise beside each lane's `steady` columns
    /// (`frames` rows each; the guided lane's, then the guidance's): each
    /// step fires the velocity of both lanes in one pass, each its own
    /// group, at the frames, their steady columns and the time side by
    /// side, and steps the frames `by` the sampling over `times`.
    /// `[frames][mels]`.
    #[allow(clippy::too_many_arguments)]
    async fn integrate(
        &self,
        steady: &[Vec<f32>; 2],
        frames: usize,
        mels: usize,
        by: &Sampling,
        times: &[f32],
        rng: &mut Rng,
        pipe: &Pipeline,
    ) -> Result<Vec<f32>> {
        let width = self.velocity.input("features")?.width as usize;
        let cols = steady[0].len() / frames.max(1);
        if width != mels + cols + 1 {
            return Err(format!(
                "`{}` reads {width} columns a frame, not the frame's {mels}, its prompt's {cols} \
                 and the time",
                self.velocity.reading
            ));
        }
        let n = frames as u32;
        // The noise and the time the model reads land as the sampling holds
        // them: drawn at its dtype, and the time cast to the state's.
        let held = by.dtype;
        let mut x: Vec<f32> = (0..frames * mels)
            .map(|_| held.round(rng.normal()))
            .collect();
        for (k, w) in times.windows(2).enumerate() {
            if !by.moves(k + 1, times.len()) {
                continue;
            }
            let pass = ForwardPass::new();
            pass.release_on_drop();
            let velocity: [Channel; 2] =
                std::array::from_fn(|_| Channel::new([n, mels as u32], dtype::f32));
            for (lane, s) in steady.iter().enumerate() {
                let mut row = vec![0f32; frames * width];
                for f in 0..frames {
                    let at = &mut row[f * width..(f + 1) * width];
                    at[..mels].copy_from_slice(&x[f * mels..(f + 1) * mels]);
                    at[mels..mels + cols].copy_from_slice(&s[f * cols..(f + 1) * cols]);
                    at[width - 1] = held.round(w[0]);
                }
                let lane = lane as u32;
                self.velocity.switch(&pass, lane)?;
                pass.group(lane, lane)?;
                let features = Channel::from_shaped([n, 1, 1, width as u32], row.as_slice());
                pass.input(lane, "features", &features)?;
            }
            let out = velocity;
            pass.epilogue(move || {
                for (lane, ch) in out.iter().enumerate() {
                    ch.put(intrinsics::output_rows(lane as u32, "velocity", n));
                }
            });
            pass.submit(pipe)
                .with_context(|| format!("the `{}` fire", self.velocity.reading))?;
            let [guided, free] = velocity;
            let (guided, free) = (
                guided.take_host::<Vec<f32>>().await?,
                free.take_host::<Vec<f32>>().await?,
            );
            by.step(&mut x, w[1] - w[0], &guided, &free);
        }
        Ok(x)
    }

    /// The audio of `mel` (`frames` frames, `[frames][mels]`): the
    /// vocoder's bins inverted.
    async fn vocode(&self, mel: &[f32], frames: usize, pipe: &Pipeline) -> Result<Vec<f32>> {
        let istft = &self.meta.vocoder.istft;
        let n = frames as u32;
        let mut bins = self
            .vocoder
            .clip(n, &[("mel", mel)], &[("magnitude", n), ("phase", n)], pipe)
            .await?;
        let phase = bins.pop().unwrap_or_default();
        let magnitude = bins.pop().unwrap_or_default();
        if magnitude.len() != frames * istft.bins() {
            return Err(format!(
                "the vocoder writes {} bins a frame and the meta's `istft` inverts {}",
                magnitude.len() / frames.max(1),
                istft.bins()
            ));
        }
        Ok(istft.inverse(frames, &magnitude, &phase))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_speaks_by_a_reference_voice_where_its_meta_states_one() {
        let meta = serde_json::json!({
            "rate": 24000,
            "max_frames": 65536,
            "reference": {
                "text": "text_embed",
                "mel": {"bins": 100, "n_fft": 1024, "hop": 256, "floor": 1e-5},
                "rms": 0.1,
                "close": ". ", "spaced": true,
                "trim": {
                    "splits": [{"silence_ms": 1000, "db": -50.0, "keep_ms": 1000}],
                    "seek_ms": 10, "least_ms": 6000, "most_ms": 12000,
                    "edge_db": -42.0, "tail_ms": 50
                },
                "chunks": {
                    "seconds": 30.0, "ends": ";:,.!?", "wide_ends": "", "short_bytes": 10,
                    "short_pace": 0.3, "crossfade_ms": 150
                }
            },
            "velocity": "velocity",
            "sampling": {"steps": 32, "guidance": 2.0, "form": "push", "dtype": "f16", "schedule": {"sway": -1.0}},
            "vocoder": {"reading": "vocoder", "istft": {"n_fft": 1024, "hop": 256}}
        });
        let m = Meta::of(&meta).unwrap().unwrap();
        assert_eq!(
            (
                m.sampling.steps,
                m.sampling.schedule["sway"],
                m.schedule.as_str()
            ),
            (32, -1.0, "schedule")
        );
        assert_eq!(m.max_frames, 65536);
        assert!(!m.sampling.zero_star);
        assert!(
            Meta::of(&serde_json::json!({"flow": {}}))
                .unwrap()
                .is_none()
        );
        let mut broken = meta;
        broken.as_object_mut().unwrap().remove("sampling");
        assert!(Meta::of(&broken).unwrap_err().contains("sampling"));
    }
}
