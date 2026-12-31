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
    width: usize,
    rows: Vec<f32>,
    heard: usize,
}

impl Hearing {
    /// # Errors
    ///
    /// A model that lacks the reading `codec.decode`.
    pub fn new() -> Result<Hearing> {
        let decode = Lane::of("codec.decode")?;
        Ok(Hearing {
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

    /// Leaves the frames taken unheard: those after go on from them.
    pub fn skip(&mut self) {
        self.heard = self.rows.len() / self.width;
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
        let wave = (self.decode)
            .sound("frames", &self.rows, self.heard as u32, "audio", pipe)
            .await?;
        self.heard = to;
        Ok(wave.iter().map(|x| x.clamp(-1.0, 1.0)).collect())
    }
}
