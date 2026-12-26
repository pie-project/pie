//! How a chat model hears a clip its request carries, as its program's
//! `meta.audio` states it: the clip's log-mel (the host's, by
//! `audio.decode`) in chunks through `audio.conv`, those rows through the
//! causal `audio.encode`, and the encoder's rows read by the `text` reading
//! (its stream `audio`, [`inferlet::step::Heard`]) where the prompt spells
//! the clip's pads. A model whose meta states no `audio.span` hears no clip
//! in a chat.

use std::rc::Rc;

use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, one, prefill_cuts};
use inferlet::media::Audio;
use inferlet::model::{self, InputAxis, RowCount};
use inferlet::pieces::Span;
use inferlet::serve::Blob;
use serde::{Deserialize, Deserializer};

/// One of a stem's convolutions over the frames: its kernel and stride,
/// and the frames it pads before and after. A model states it `[kernel,
/// stride, padding]` (the padding each side's) or `[kernel, stride, before,
/// after]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv {
    pub kernel: usize,
    pub stride: usize,
    pub before: usize,
    pub after: usize,
}

impl<'de> Deserialize<'de> for Conv {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Conv, D::Error> {
        match Vec::<usize>::deserialize(d)?[..] {
            [kernel, stride, pad] => Ok(Conv {
                kernel,
                stride,
                before: pad,
                after: pad,
            }),
            [kernel, stride, before, after] => Ok(Conv {
                kernel,
                stride,
                before,
                after,
            }),
            ref other => Err(serde::de::Error::custom(format!(
                "a convolution is `[kernel, stride, padding]` or `[kernel, stride, before, after]`, not {other:?}"
            ))),
        }
    }
}

/// The rows left of `len` frames after `convs`.
pub fn after_convs(convs: &[Conv], len: usize) -> usize {
    convs.iter().fold(len, |l, c| {
        (l + c.before + c.after)
            .checked_sub(c.kernel)
            .map_or(0, |span| span / c.stride.max(1) + 1)
    })
}

/// What a model's `meta.audio` states of a clip in a chat.
#[derive(Clone, Debug, Deserialize)]
pub struct Ear {
    /// The log-mel frames convolved together, each chunk alone.
    pub chunk: usize,
    /// The most chunks one pass of `audio.conv` takes.
    pub chunks_a_pass: usize,
    pub convs: Vec<Conv>,
    /// What the template writes around a clip and for each of its rows:
    /// `[open, pad, close]`.
    pub span: [String; 3],
    /// The longest clip, in seconds.
    pub largest: f64,
}

/// A clip as its model hears it, and the rows it is heard as.
pub struct Clip {
    ear: Rc<Ear>,
    pub audio: Audio,
    pub rows: usize,
}

/// What shapes a clip's rows but the clip and the lane they are read on: how
/// [`Clip::hear`] makes them.
pub const HOW: &[u8] = b"audio.conv, audio.encode";

impl Ear {
    /// The bound model's; none where it hears no clip in a chat.
    ///
    /// # Errors
    ///
    /// Its meta states a span and no geometry that reads.
    pub fn of_model() -> std::result::Result<Option<Rc<Ear>>, String> {
        let meta = inferlet::meta::meta_value()?;
        let Some(audio) = meta.get("audio").filter(|a| a.get("span").is_some()) else {
            return Ok(None);
        };
        serde_json::from_value(audio.clone())
            .map(|ear| Some(Rc::new(ear)))
            .map_err(|why| format!("the model's `meta.audio` does not read: {why}"))
    }

    /// The rows a clip of `frames` frames is heard as: each chunk's, the
    /// short last one's its own.
    pub fn rows(&self, frames: usize) -> usize {
        frames / self.chunk * after_convs(&self.convs, self.chunk)
            + after_convs(&self.convs, frames % self.chunk)
    }

    /// The clip of `bytes`, a WAV file, and its span.
    ///
    /// # Errors
    ///
    /// Bytes that are no WAV, or a clip shorter than a frame or longer than
    /// the model hears.
    pub fn listen(self: &Rc<Self>, bytes: &[u8]) -> std::result::Result<(Span, Clip), String> {
        let audio = Audio::decode(&Blob::from_bytes(bytes, "audio/wav"))
            .map_err(|why| format!("audio: {why}"))?;
        if audio.seconds() > self.largest {
            return Err(format!(
                "audio: a clip of {:.0} s is past the {:.0} s this model hears",
                audio.seconds(),
                self.largest
            ));
        }
        let rows = self.rows(audio.frames() as usize);
        let [open, pad, close] = &self.span;
        let span = Span::new(&[one(open)?], one(pad)?, rows as u32, &[one(close)?]);
        let ear = self.clone();
        Ok((span, Clip { ear, audio, rows }))
    }
}

impl Clip {
    /// The encoder's rows for the clip, `[rows][width]`.
    ///
    /// # Errors
    ///
    /// The model has no such readings, or a fire fails.
    pub async fn hear(&self, pipe: &Pipeline) -> Result<Vec<f32>> {
        let (conv, encode) = (Lane::of("audio.conv")?, Lane::of("audio.encode")?);
        let ear = &self.ear;
        let (mels, frames) = (self.audio.mels(), self.audio.frames() as usize);
        // The chunks of a clip are convolved together, a short last one
        // padded with zeros to the others, as the release batches them; its
        // rows past its own frames are dropped.
        let (count, len) = match frames {
            n if n <= ear.chunk => (1, n),
            n => (n.div_ceil(ear.chunk), ear.chunk),
        };
        let steps = after_convs(&ear.convs, len) as u32;
        let mel = conv.input_on(InputAxis::Voxel)?;
        let seated = mel.rows.and_then(RowCount::most).map_or(usize::MAX, |n| {
            (n as usize * mel.width as usize) / (mels as usize * len)
        });
        let a_pass = ear.chunks_a_pass.min(seated).max(1);
        let mut stem: Vec<f32> = Vec::new();
        for from in (0..count).step_by(a_pass) {
            let n = (count - from).min(a_pass) as u32;
            let x = Channel::seeded([n, mels, len as u32, 1], dtype::f32);
            x.set_audio(&self.audio, (from * len) as u32, len as u32, n, false)?;
            let mut out = conv
                .fire(&[(&mel.name, &x)], &[("features", n * steps)], pipe)
                .await?;
            stem.append(&mut out[0]);
        }

        let rows = encode.input_on(InputAxis::Row)?;
        let (wide, width) = (rows.width as usize, encode.width("hidden")?);
        stem.truncate(self.rows * wide);
        let ws = WorkingSet::new();
        let mut heard = Vec::with_capacity(self.rows * width as usize);
        for cut in prefill_cuts(self.rows as u32, model::max_pass_rows()) {
            let n = cut.len() as u32;
            let values = &stem[cut.start as usize * wide..cut.end as usize * wide];
            let x = Channel::from_shaped([n, rows.width], values);
            let hidden = Channel::new([n, width], dtype::f32);
            let pass = encode.pass()?;
            pass.release_on_drop();
            encode.stand_in(&pass, n)?;
            pass.input(0, &rows.name, &x)?;
            pass.state(&[&ws], StateGeometry::folding())?;
            pass.epilogue(move || hidden.put(intrinsics::output_rows(0, "hidden", n)));
            pass.submit(pipe).context("the `audio.encode` fire")?;
            heard.append(&mut hidden.take_host::<Vec<f32>>().await?);
        }
        Ok(heard)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A second of 100 frames is 13 rows, a short last chunk its own.
    #[test]
    fn a_clip_is_heard_a_chunk_at_a_time() {
        let ear: Ear = serde_json::from_value(serde_json::json!({
            "chunk": 100, "chunks_a_pass": 30, "largest": 60,
            "convs": [[3, 2, 1], [3, 2, 1], [3, 2, 1]], "span": ["<", "p", ">"],
        }))
        .unwrap();
        assert_eq!([97, 100, 101, 300].map(|n| ear.rows(n)), [13, 13, 14, 39]);
    }
}
