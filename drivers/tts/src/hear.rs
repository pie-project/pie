//! A stream's frames decoded a piece at a time by a codec's causal decoder:
//! each piece the decoder's reach of frames already heard, then those that
//! are not.

use inferlet::eta::prelude::*;
use inferlet::lane::Lane;

/// Refuses a model imported from a form of its release without the codec,
/// whose `readings` it lacks, naming the `release` that holds it.
///
/// # Errors
///
/// The model lacks one of `readings`.
pub fn held<'a>(readings: impl IntoIterator<Item = &'a str>, release: &str) -> Result<()> {
    if readings
        .into_iter()
        .all(|reading| Lane::of(reading).is_ok())
    {
        return Ok(());
    }
    Err(format!(
        "it was imported without its codec, which makes its codes audio: import {release}, whose \
         checkpoint holds it"
    ))
}

/// The frames' rows as the decoder reads them, and how many are heard.
pub struct Hearing {
    decode: Lane,
    /// The frames already heard a piece reads ahead of its new ones.
    context: usize,
    frame_samples: u32,
    width: usize,
    rows: Vec<f32>,
    heard: usize,
}

impl Hearing {
    /// # Errors
    ///
    /// A model that lacks the reading `codec.decode`.
    pub fn new(context: usize, frame_samples: u32) -> Result<Hearing> {
        let decode = Lane::of("codec.decode")?;
        Ok(Hearing {
            context,
            frame_samples,
            width: decode.input("frames")?.width as usize,
            decode,
            rows: Vec::new(),
            heard: 0,
        })
    }

    /// The next frames' rows, one after another.
    pub fn take(&mut self, rows: Vec<f32>) {
        self.rows.extend(rows);
    }

    /// The audio of the frames taken and not yet heard, clamped to [-1, 1].
    ///
    /// # Errors
    ///
    /// A fire the runtime refuses.
    pub async fn hear(&mut self, pipe: &Pipeline) -> Result<Vec<f32>> {
        let w = self.width;
        let to = self.rows.len() / w;
        if to == self.heard {
            return Ok(Vec::new());
        }
        let from = self.heard.saturating_sub(self.context);
        let t = (to - from) as u32;
        let samples = t * self.frame_samples;
        let pass = self.decode.pass()?;
        pass.input(
            0,
            "frames",
            &Channel::from_shaped([t, 1, 1, w as u32], &self.rows[from * w..to * w]),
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
        let skip = (self.heard - from) * self.frame_samples as usize;
        self.heard = to;
        Ok(wave[skip..].iter().map(|x| x.clamp(-1.0, 1.0)).collect())
    }
}
