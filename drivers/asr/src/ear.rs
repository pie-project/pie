//! How a clip reaches a speech model's encoder, as its `meta.audio` states
//! it: what the host hears of it (`audio.decode`: its log-mel, or its
//! samples as one band of a frame a sample), a run of those frames laid in
//! the stem's grid (`grid`), through the stem (`audio.conv`), whose
//! convolutions (`convs`) say the rows it writes, then the encoder.

use crate::transcriber::encoded;
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::media::Audio;
use inferlet::model;
use serde::{Deserialize, Deserializer};

/// One of the stem's convolutions over the frames: its kernel and stride,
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

/// The longest clip, in whole seconds, one pass of the stem (`audio.conv`)
/// hears as this deployment seats it: its voxel input's most a lane
/// (`rows = most(n)`, which a load states as what it seats), in frames of
/// `clip`'s bands, at the frames a second its model hears (`meta.audio`:
/// `rate` over `hop`, a frame a sample where it states none); none where
/// the stem states no most. Not `clip`'s own frames over its seconds: a
/// clip padded to a window (`pad_to`) has the window's frames.
pub fn seated_seconds(clip: &Audio) -> Option<usize> {
    let conv = Lane::of("audio.conv").ok()?;
    let input = conv.input_on(model::InputAxis::Voxel).ok()?;
    let most = input.rows.and_then(model::RowCount::most)?;
    let meta = model::meta_value().ok()?;
    let audio = meta.get("audio")?;
    let rate = audio.get("rate")?.as_u64()?;
    let hop = audio.get("hop").and_then(|h| h.as_u64()).unwrap_or(1);
    Some(seconds_within(most, input.width, clip.mels(), hop, rate))
}

/// The whole seconds `most` rows of `width` voxels a lane hold of a clip
/// of `mels` bands, a frame each `hop` of `rate` samples a second.
fn seconds_within(most: u32, width: u32, mels: u32, hop: u64, rate: u64) -> usize {
    let frames = u64::from(most) * u64::from(width) / u64::from(mels.max(1));
    (frames * hop / rate.max(1)) as usize
}

/// The rows left of `len` frames after `convs`.
pub fn after_convs(convs: &[Conv], len: usize) -> usize {
    convs.iter().fold(len, |l, c| {
        (l + c.before + c.after)
            .checked_sub(c.kernel)
            .map_or(0, |span| span / c.stride.max(1) + 1)
    })
}

/// How a clip reaches the encoder.
#[derive(Clone, Debug, Deserialize)]
pub struct Ear {
    /// How a run of the clip lies in the stem's grid.
    #[serde(default)]
    pub grid: Grid,
    /// Samples a second, and samples a frame steps (a frame a sample where
    /// unstated).
    pub rate: u32,
    #[serde(default)]
    pub hop: Option<u32>,
    /// The stem's convolutions over the frames.
    pub convs: Vec<Conv>,
    /// The frames one encoder pass hears, each window transcribed on its
    /// own; the whole clip where unstated.
    #[serde(default)]
    pub chunk: Option<usize>,
}

/// How a run of `len` frames of `mels` bands lies in the stem's grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Grid {
    /// A picture of bands by frames, one channel: `[mels, len, 1]`.
    #[default]
    Bands,
    /// A row of frames, the bands its channels: `[1, len, mels]`.
    Channels,
    /// The frames along the grid's depth, the bands its channels:
    /// `[len, 1, 1, mels]`.
    Depth,
}

impl Grid {
    /// Whether a run lies frame by frame, each frame's bands together.
    pub fn by_frame(self) -> bool {
        self != Grid::Bands
    }

    pub fn shape(self, mels: u32, len: u32) -> Vec<u32> {
        match self {
            Grid::Bands => vec![mels, len, 1],
            Grid::Channels => vec![1, len, mels],
            Grid::Depth => vec![len, 1, 1, mels],
        }
    }
}

impl Ear {
    /// The seconds between two frames.
    pub fn frame_seconds(&self) -> f64 {
        f64::from(self.hop.unwrap_or(1)) / f64::from(self.rate.max(1))
    }

    /// The bound model's, its `meta.audio`.
    pub fn bound() -> Result<Ear> {
        let audio = model::meta_value()?
            .get("audio")
            .cloned()
            .ok_or("the model's meta states no `audio`")?;
        serde_json::from_value(audio)
            .map_err(|why| format!("the model's `meta.audio` states no stem (`convs`): {why}"))
    }

    /// The stem's (`conv`'s) rows for `len` frames of `clip` from `start`,
    /// `[rows][width]`, and their count.
    pub(crate) async fn stem(
        &self,
        conv: &Lane,
        clip: &Audio,
        start: u32,
        len: u32,
        pipe: &Pipeline,
    ) -> Result<(Vec<f32>, u32)> {
        let x = match self.grid.shape(clip.mels(), len)[..] {
            [a, b, c] => Channel::seeded([a, b, c], dtype::f32),
            [a, b, c, d] => Channel::seeded([a, b, c, d], dtype::f32),
            _ => unreachable!("a grid is three or four axes"),
        };
        x.set_audio(clip, start, len, 1, self.grid.by_frame())?;
        let steps = after_convs(&self.convs, len as usize) as u32;
        if steps == 0 {
            return Err(format!(
                "the clip's {len} frames are fewer than the model's convolutions read"
            ));
        }
        let features = encoded(conv, model::InputAxis::Voxel, "features", x, steps, pipe).await?;
        Ok((features, steps))
    }

    /// The encoder's (`encode`'s) `hidden` rows over the stem's for `len`
    /// frames of `clip` from `start`, and their count.
    pub(crate) async fn hear(
        &self,
        conv: &Lane,
        encode: &Lane,
        clip: &Audio,
        start: u32,
        len: u32,
        pipe: &Pipeline,
    ) -> Result<(Vec<f32>, u32)> {
        let (features, steps) = self.stem(conv, clip, start, len, pipe).await?;
        let (axis, x) = rows_for(encode, features, steps)?;
        let hidden = encoded(encode, axis, "hidden", x, steps, pipe).await?;
        Ok((hidden, steps))
    }
}

/// The stem's `steps` rows `features` as the channel `encode` reads them:
/// its row input, or one clip a row high on its voxel input.
pub(crate) fn rows_for(
    encode: &Lane,
    features: Vec<f32>,
    steps: u32,
) -> Result<(model::InputAxis, Channel)> {
    let input = encode
        .input_on(model::InputAxis::Row)
        .or_else(|_| encode.input_on(model::InputAxis::Voxel))?;
    let width = input.width;
    if features.len() != (steps * width) as usize {
        return Err(format!(
            "the stem writes {} values for {steps} rows the encoder reads {width} wide",
            features.len()
        ));
    }
    let x = match input.axis {
        model::InputAxis::Voxel => Channel::from_shaped([1, steps, width], features.as_slice()),
        _ => Channel::from_shaped([steps, width], features.as_slice()),
    };
    Ok((input.axis, x))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn convs(c: serde_json::Value) -> Vec<Conv> {
        serde_json::from_value(c).unwrap()
    }

    /// A deployment seating less of a stem's input than its program
    /// states cuts a clip at what it seats: Nemotron's 128-band log-mel at
    /// 100 frames a second, seated at 4214047 voxels a lane of the 399 s
    /// its program states, hears 329 s a pass; wav2vec2's samples, a band
    /// and a frame each, 148 s of 2375085.
    #[test]
    fn a_stem_seated_short_of_its_program_hears_what_it_seats() {
        assert_eq!(seconds_within(4214047, 1, 128, 160, 16000), 329);
        assert_eq!(seconds_within(2375085, 1, 1, 1, 16000), 148);
        assert_eq!(seconds_within(5107200, 1, 128, 160, 16000), 399);
    }

    /// Whisper's mel picture is a row of 80 bands a frame, every clip padded
    /// to its 30 s window: its 3000 rows hear 30 s, whatever the clip's
    /// length, so a 5.9 s clip is heard whole and not cut at 5 s (its
    /// padded frames over its own seconds), the rest heard as a window of
    /// silence.
    #[test]
    fn a_clip_padded_to_its_window_is_seated_the_window() {
        assert_eq!(seconds_within(3000, 80, 80, 160, 16000), 30);
    }

    #[test]
    fn a_clip_is_subsampled_by_the_stems_convolutions() {
        // Moonshine's stem over a second of samples.
        let moonshine = convs(serde_json::json!([[127, 64, 0], [7, 3, 0], [3, 2, 0]]));
        assert_eq!(after_convs(&moonshine, 16000), 40);
        assert_eq!(after_convs(&moonshine[..1], 100), 0);
        // Wav2Vec2's feature encoder: 400 samples a first row, 320 each after.
        let wav2vec2 = convs(serde_json::json!([
            [10, 5, 0],
            [3, 2, 0],
            [3, 2, 0],
            [3, 2, 0],
            [3, 2, 0],
            [2, 2, 0],
            [2, 2, 0]
        ]));
        assert_eq!(after_convs(&wav2vec2, 16000), 49);
        assert_eq!(after_convs(&wav2vec2, 400), 1);
        assert_eq!(after_convs(&wav2vec2, 399), 0);
        // FastConformer's: padded 1 each side, or causally 2 before and 1 after.
        let centred = convs(serde_json::json!([[3, 2, 1], [3, 2, 1], [3, 2, 1]]));
        assert_eq!(after_convs(&centred, 1000), 125);
        let causal = convs(serde_json::json!([
            [3, 2, 2, 1],
            [3, 2, 2, 1],
            [3, 2, 2, 1]
        ]));
        assert_eq!(after_convs(&causal, 1000), 126);
        assert_eq!(after_convs(&causal, 128), 17);
        assert!(serde_json::from_value::<Conv>(serde_json::json!([3, 2])).is_err());
    }
}
