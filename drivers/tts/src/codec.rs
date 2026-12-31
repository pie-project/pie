//! A codec's decoder as a stream: its stages, each a reading over the
//! stream's rows holding what it reads of those before ([`Meta::stages`]),
//! then the host's steps from the last one's STFT bins to audio, as the
//! model's meta states them. No frame is decoded twice, however the stream
//! is cut.

use crate::kv::Kv;
use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, most_read};
use inferlet::vocoder::{Mix, Overlap, Resample, Resampler, Stft, limit};
use serde::Deserialize;

/// What a codec's meta states: its stages' readings in order, a frame's
/// samples, the resolutions its bins lie at side by side, the reading of the
/// taps that mix their signals (each one's, side by side), the resampling of the
/// mix to the model's rate, the level the audio is held under, and the
/// release whose checkpoint holds it all.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Meta {
    pub stages: Vec<String>,
    pub frame_samples: usize,
    pub istft: Vec<Stft>,
    pub mix: String,
    pub resample: Resample,
    pub headroom_db: f32,
    pub limit_db: f32,
    pub release: String,
}

/// One of the decoder's stages: its rows so far, and the rows it runs a
/// frame.
struct Stage {
    kv: Kv,
    input: String,
    width: u32,
    a_frame: u32,
}

/// The stages a stream runs through, a frame of one row at the first: each
/// reads what the one before it left, on the device.
pub struct Stages {
    readings: Vec<String>,
    stages: Vec<Stage>,
    frames: u32,
}

/// A stream's decoder.
pub struct Decoder {
    meta: Meta,
    stages: Stages,
    overlaps: Vec<Overlap>,
    /// Each resolution's samples the others have yet to reach.
    held: Vec<Vec<f32>>,
    mix: Mix,
    resampler: Resampler,
}

impl Stages {
    /// # Errors
    ///
    /// A reading the model lacks, or stages whose widths do not follow.
    pub fn new(readings: &[String]) -> Result<Stages> {
        let mut stages: Vec<Stage> = Vec::new();
        for reading in readings {
            let lane = Lane::of(reading)?;
            let [input] = &lane.decl.inputs[..] else {
                return Err(format!("the codec's `{reading}` takes no one input"));
            };
            let (input, width) = (input.name.clone(), input.width);
            // A row of the stage before is as many of this one's as it is
            // times as wide.
            let a_frame = match stages.last() {
                None => 1,
                Some(before) => {
                    let wide = before.kv.lane.width("hidden")?;
                    if !wide.is_multiple_of(width) {
                        return Err(format!(
                            "the codec's `{reading}` reads rows of {width}, and those before it \
                             are {wide} wide"
                        ));
                    }
                    before.a_frame * (wide / width)
                }
            };
            stages.push(Stage {
                kv: Kv::new(lane, 0)?,
                input,
                width,
                a_frame,
            });
        }
        Ok(Stages {
            readings: readings.to_vec(),
            stages,
            frames: 0,
        })
    }

    /// The last stage's reading.
    ///
    /// # Errors
    ///
    /// No stage.
    pub fn last(&self) -> Result<&Lane> {
        let last = self.stages.last().ok_or("the codec states no stage")?;
        Ok(&last.kv.lane)
    }

    /// The codes of as many frames a fire as the stage of most rows a frame
    /// takes; `all` where a pass bounds none.
    fn most(&self, all: usize) -> usize {
        let frames = (self.stages.iter())
            .filter_map(|s| match most_read(&s.kv.lane.decl) {
                0 => None,
                most => Some((most / s.a_frame).max(1)),
            })
            .min();
        frames.map_or(all.max(1), |most| (most * self.stages[0].width) as usize)
    }

    /// The stream's next `codes`, a frame's after another's and no more than
    /// a fire takes, through every stage: what the last one's `outputs` are,
    /// a row's after another's, nothing for no frame.
    async fn run(
        &mut self,
        codes: &[u32],
        outputs: &[&'static str],
        pipe: &Pipeline,
    ) -> Result<Vec<Vec<f32>>> {
        let books = self.stages[0].width;
        let n = codes.len() as u32 / books;
        if n == 0 {
            return Ok(vec![Vec::new(); outputs.len()]);
        }
        let codes: Vec<i32> = codes.iter().map(|&c| c as i32).collect();
        let mut rows = Channel::from_shaped([n, books], codes.as_slice());
        let last = self.stages.len() - 1;
        let mut made = Vec::new();
        // (held until what they make is read: a pass lets its channels go)
        let mut passes = Vec::new();
        for i in 0..=last {
            let next = self.stages.get(i + 1).map(|s| (n * s.a_frame, s.width));
            let stage = &mut self.stages[i];
            let (count, from) = (n * stage.a_frame, self.frames * stage.a_frame);
            stage.kv.grow(from + count)?;
            let tokens = Channel::from(vec![0i32; count as usize]);
            let pass = stage
                .kv
                .pass(&tokens, count, from, &[(stage.input.as_str(), &rows)])?;
            if let Some((next_rows, width)) = next {
                let out = Channel::new([next_rows, width], dtype::f32).queued();
                pass.epilogue(move || {
                    out.put(reshape(
                        intrinsics::output_rows(0, "hidden", count),
                        [next_rows, width],
                    ));
                });
                rows = out;
            } else {
                for name in outputs {
                    let width = stage.kv.lane.width(name)?;
                    made.push((*name, Channel::new([count, width], dtype::f32)));
                }
                let puts = made.clone();
                pass.epilogue(move || {
                    for (name, out) in &puts {
                        out.put(intrinsics::output_rows(0, name, count));
                    }
                });
            }
            pass.submit(pipe)
                .with_context(|| format!("the `{}` fire", self.readings[i]))?;
            pass.release_on_drop();
            passes.push(pass);
        }
        self.frames += n;
        let mut all = Vec::new();
        for (_, out) in made {
            all.push(out.take_host::<Vec<f32>>().await?);
        }
        Ok(all)
    }

    /// The samples the stream's next `codes` complete, where the last stage's
    /// rows are samples.
    ///
    /// # Errors
    ///
    /// A fire the runtime refuses.
    pub async fn samples(&mut self, codes: &[u32], pipe: &Pipeline) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        for codes in codes.chunks(self.most(codes.len())) {
            out.extend(self.run(codes, &["hidden"], pipe).await?.concat());
        }
        Ok(out)
    }
}

impl Decoder {
    /// # Errors
    ///
    /// A reading the model lacks, or stages whose widths do not follow.
    pub async fn new(meta: &Meta, pipe: &Pipeline) -> Result<Decoder> {
        let stages = Stages::new(&meta.stages)?;
        let bins: usize = meta.istft.iter().map(|s| s.bins()).sum();
        let read = stages.last()?.width("magnitude")? as usize;
        if bins != read {
            return Err(format!(
                "the codec's meta states {bins} bins a row and it reads out {read}"
            ));
        }
        let taps = taps(&meta.mix, meta.istft.len(), pipe).await?;
        Ok(Decoder {
            stages,
            overlaps: meta.istft.iter().map(|&s| Overlap::new(s)).collect(),
            held: vec![Vec::new(); meta.istft.len()],
            mix: Mix::new(taps),
            resampler: Resampler::new(meta.resample),
            meta: meta.clone(),
        })
    }

    /// The audio the stream's next `codes` complete, a frame's after
    /// another's.
    pub async fn decode(&mut self, codes: &[u32], pipe: &Pipeline) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        for codes in codes.chunks(self.stages.most(codes.len())) {
            out.extend(self.piece(codes, pipe).await?);
        }
        Ok(out)
    }

    async fn piece(&mut self, codes: &[u32], pipe: &Pipeline) -> Result<Vec<f32>> {
        let width = self.stages.last()?.width("magnitude")? as usize;
        let bins = self
            .stages
            .run(codes, &["magnitude", "phase"], pipe)
            .await?;
        let [magnitude, phase] = &bins[..] else {
            return Err("the codec reads out no bins".into());
        };
        let mut at = 0;
        for (i, overlap) in self.overlaps.iter_mut().enumerate() {
            let bins = self.meta.istft[i].bins();
            let columns = |x: &[f32]| -> Vec<f32> {
                x.chunks(width)
                    .flat_map(|row| &row[at..at + bins])
                    .copied()
                    .collect()
            };
            let settled = overlap.push(&columns(magnitude), &columns(phase));
            self.held[i].extend(settled);
            at += bins;
        }
        let ready = self.held.iter().map(Vec::len).min().unwrap_or(0);
        let ready: Vec<Vec<f32>> = (self.held.iter_mut())
            .map(|held| held.drain(..ready).collect())
            .collect();
        let mixed = self.mix.push(&ready);
        Ok(self.level(|resampler| resampler.push(&mixed)))
    }

    /// The audio left once the last frame is decoded.
    pub fn finish(mut self) -> Vec<f32> {
        for (held, overlap) in self.held.iter_mut().zip(self.overlaps) {
            held.extend(overlap.finish());
        }
        let mut mixed = self.mix.push(&self.held);
        mixed.extend(self.mix.finish());
        let mut out = self.resampler.push(&mixed);
        out.extend(self.resampler.finish());
        limit(&mut out, self.meta.headroom_db, self.meta.limit_db);
        out
    }

    fn level(&mut self, make: impl FnOnce(&mut Resampler) -> Vec<f32>) -> Vec<f32> {
        let mut out = make(&mut self.resampler);
        limit(&mut out, self.meta.headroom_db, self.meta.limit_db);
        out
    }
}

/// The taps `reading` reads out, as many each of `runs`.
async fn taps(reading: &str, runs: usize, pipe: &Pipeline) -> Result<Vec<Vec<f32>>> {
    let taps = crate::kv::table(&Lane::of(reading)?, "taps", 0..1, pipe).await?;
    if !taps.len().is_multiple_of(runs) {
        return Err(format!(
            "`{reading}` reads out {} taps for {runs} resolutions",
            taps.len()
        ));
    }
    Ok(taps
        .chunks(taps.len() / runs)
        .map(<[f32]>::to_vec)
        .collect())
}
