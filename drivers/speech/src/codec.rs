//! Qwen3-TTS's codec: sixteen codes a frame, 1920 samples at 24 kHz.

use inferlet::eta::prelude::*;

use crate::lane::{Kv, Lane, embed};
use crate::qwen3_tts::{BOOK, BOOKS};

pub const RATE: u32 = 24_000;
const FRAME: u32 = 1920;
const LATENT: usize = 512;
/// Frames already decoded that a decode reads ahead of its new ones: the
/// reach of the decoder's causal convs, 18009 samples.
const CONTEXT: usize = 10;

/// The codec turning frames into audio as they come: each frame's latent and
/// prenet row once, then the decoder over the frames not yet heard behind
/// `CONTEXT` already decoded.
pub struct Voice {
    quantize: Lane,
    prenet: Kv,
    decode: Lane,
    latents: Vec<f32>,
    hidden: Vec<f32>,
    width: u32,
    heard: usize,
}

impl Voice {
    pub fn new() -> Result<Voice> {
        let decode = Lane::of("codec.decode")?;
        let width = decode.input("frames")?.width;
        Ok(Voice {
            quantize: Lane::of("codec.quantize")?,
            prenet: Kv::new(Lane::of("codec.prenet")?, 0)?,
            decode,
            latents: Vec::new(),
            hidden: Vec::new(),
            width,
            heard: 0,
        })
    }

    pub fn frames(&self) -> usize {
        self.latents.len() / LATENT
    }

    /// The prenet's rows for `frames`, the next after those taken.
    pub async fn take(&mut self, frames: &[[u32; BOOKS]], pipe: &Pipeline) -> Result<()> {
        if frames.is_empty() {
            return Ok(());
        }
        let from = self.frames();
        let t = frames.len();
        // A fire reads out a few hundred rows at most; 32 frames is 512.
        let width = self.quantize.width("hidden")? as usize;
        let mut rows = Vec::with_capacity(t * BOOKS * width);
        for part in frames.chunks(32) {
            let codes: Vec<u32> = part
                .iter()
                .flat_map(|f| f.iter().enumerate().map(|(k, &c)| k as u32 * BOOK + c))
                .collect();
            rows.extend(embed(&self.quantize, &codes, pipe).await?);
        }
        let mut latents = vec![0f32; t * LATENT];
        for (f, latent) in latents.as_chunks_mut::<LATENT>().0.iter_mut().enumerate() {
            for k in 0..BOOKS {
                let row = &rows[(f * BOOKS + k) * width..][..width];
                let half = if k == 0 {
                    &row[..LATENT]
                } else {
                    &row[LATENT..]
                };
                for (l, x) in latent.iter_mut().zip(half) {
                    *l += x;
                }
            }
        }
        self.latents.extend(latents);
        // Each frame beside the two before it: the causal conv's three taps.
        let mut taps = vec![0f32; t * 3 * LATENT];
        for f in 0..t {
            for j in 0..3 {
                if let Some(src) = (from + f + j).checked_sub(2) {
                    taps[(f * 3 + j) * LATENT..][..LATENT]
                        .copy_from_slice(&self.latents[src * LATENT..][..LATENT]);
                }
            }
        }
        self.prenet.grow((from + t) as u32)?;
        let taps = Channel::from_shaped([t as u32, (3 * LATENT) as u32], taps.as_slice());
        let hidden = self
            .prenet
            .fire(&vec![0; t], from as u32, &[("taps", &taps)], pipe)
            .await?;
        self.hidden.extend(hidden);
        Ok(())
    }

    /// The audio of the frames taken and not yet heard, clamped to [-1, 1].
    pub async fn hear(&mut self, pipe: &Pipeline) -> Result<Vec<f32>> {
        let to = self.frames();
        if to == self.heard {
            return Ok(Vec::new());
        }
        let from = self.heard.saturating_sub(CONTEXT);
        let t = (to - from) as u32;
        let w = self.width as usize;
        let samples = t * FRAME;
        let pass = self.decode.pass()?;
        pass.input(
            0,
            "frames",
            &Channel::from_shaped([t, 1, 1, self.width], &self.hidden[from * w..to * w]),
        )?;
        // The audio is the decoder's first channel.
        let channels = self.decode.width("audio")?;
        let out = Channel::new([samples, 1], dtype::f32);
        pass.epilogue(move || {
            let all = reshape(
                intrinsics::output_rows(0, "audio", samples),
                [samples * channels],
            );
            out.put(reshape(
                gather(&all, iota(samples) * channels),
                [samples, 1],
            ));
        });
        pass.submit(pipe).context("the codec decode")?;
        let wave: Vec<f32> = out.take_host::<Vec<f32>>().await?;
        let skip = (self.heard - from) * FRAME as usize;
        self.heard = to;
        Ok(wave[skip..].iter().map(|x| x.clamp(-1.0, 1.0)).collect())
    }
}
