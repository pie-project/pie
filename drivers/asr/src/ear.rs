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
use serde::Deserialize;

pub use compat::hear::{Conv, Grid, after_convs};

/// The longest clip, in whole seconds, this deployment hears at once: what
/// one pass of the stem seats ([`stem_seconds`]), or less where a fire holds
/// fewer of its rows ([`rows_held`]). A clip padded to a window is its window
/// however it is cut, and one past a fire is refused ([`Ear::fits`]).
pub fn seated_seconds(clip: &Audio) -> Option<usize> {
    let stem = stem_seconds(clip);
    let (Ok(ear), Some(rows)) = (Ear::bound(), rows_held()) else {
        return stem;
    };
    if ear.chunk.is_some() {
        return stem;
    }
    let heard = clip.seconds().ceil() as usize;
    match ear.seconds_of(rows, stem.map_or(heard, |stem| stem.min(heard))) {
        Some(held) => Some(held),
        None => stem,
    }
}

/// The most of the stem's rows one fire holds: the encoder's, a row each where
/// it reads them as rows and else the voxels of its clip, those it reads out,
/// and the decoder's memory of them; none where nothing bounds them.
fn rows_held() -> Option<u32> {
    let encode = Lane::of("audio.encode").ok()?;
    let by_row = |lane: &Lane| lane.input_on(model::InputAxis::Row).is_ok();
    let memory = Lane::on("decode", Some("memory")).is_ok_and(|lane| by_row(&lane));
    let rows = (by_row(&encode) || memory).then(model::max_pass_rows);
    let voxels = (encode.input_on(model::InputAxis::Voxel).ok()).and_then(|input| {
        let on = [("reading".to_string(), encode.reading.clone())];
        let fire = model::max_pass_voxels(&on).ok().filter(|&most| most > 0);
        let seat = input.rows.and_then(model::RowCount::most);
        fire.into_iter().chain(seat).min()
    });
    let read = (encode.decl.outputs.iter())
        .filter(|output| output.readout)
        .map(|output| output.max_rows);
    (rows.into_iter().chain(voxels).chain(read))
        .filter(|&most| most > 0)
        .min()
}

/// The longest clip, in whole seconds, one pass of the stem (`audio.conv`)
/// hears as this deployment seats it: its voxel input's most a lane
/// (`rows = most(n)`, which a load states as what it seats), in frames of
/// `clip`'s bands, at the frames a second its model hears (`meta.audio`:
/// `rate` over `hop`, a frame a sample where it states none); none where
/// the stem states no most. Not `clip`'s own frames over its seconds: a
/// clip padded to a window (`pad_to`) has the window's frames.
fn stem_seconds(clip: &Audio) -> Option<usize> {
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

impl Ear {
    /// The seconds between two frames.
    pub fn frame_seconds(&self) -> f64 {
        f64::from(self.hop.unwrap_or(1)) / f64::from(self.rate.max(1))
    }

    /// The seconds between two rows of the stem.
    pub fn row_seconds(&self) -> f64 {
        let strides: usize = self.convs.iter().map(|c| c.stride).product();
        self.frame_seconds() * strides as f64
    }

    /// The most whole seconds, under `most`, whose frames the stem makes no
    /// more than `rows` rows of; none where `most` of them are.
    fn seconds_of(&self, rows: u32, most: usize) -> Option<usize> {
        let holds = |seconds: usize| {
            // (a frame more where a clip's edges are padded)
            let frames = (seconds as f64 / self.frame_seconds()) as usize + 1;
            after_convs(&self.convs, frames) <= rows as usize
        };
        (!holds(most)).then(|| (1..most).rev().find(|&s| holds(s)).unwrap_or(1))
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

    /// Whether one fire of `encode` hears `len` frames.
    ///
    /// # Errors
    ///
    /// It hears fewer: the seconds it does, led with the code a request too
    /// long is answered a 400 by ([`compat::ApiError`]).
    pub(crate) fn fits(&self, encode: &Lane, len: u32) -> Result<()> {
        if encode.input_on(model::InputAxis::Row).is_err() {
            return Ok(());
        }
        let rows = after_convs(&self.convs, len as usize) as u32;
        whole(rows, model::max_pass_rows(), self.row_seconds())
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
        self.fits(encode, len)?;
        let (features, steps) = self.stem(conv, clip, start, len, pipe).await?;
        let (axis, x) = rows_for(encode, features, steps)?;
        let hidden = encoded(encode, axis, "hidden", x, steps, pipe).await?;
        Ok((hidden, steps))
    }
}

/// [`Ear::fits`] of `rows` rows of `seconds` each in a fire of `most` (0:
/// no bound).
fn whole(rows: u32, most: u32, seconds: f64) -> Result<()> {
    if most == 0 || rows <= most {
        return Ok(());
    }
    let long = |rows: u32| f64::from(rows) * seconds;
    Err(format!(
        "[context_length_exceeded] the model hears {:.1} s of audio at once ({rows} rows), and \
         one fire of this engine holds {:.1} s ({most} rows)",
        long(rows),
        long(most)
    ))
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

    /// A fire of 640 rows hears 15 s at once of Moonshine's 41.7 rows a
    /// second, whatever its stem seats, and any clip of fewer rows whole.
    #[test]
    fn a_clip_past_a_fire_is_heard_in_pieces_of_what_it_holds() {
        let ear: Ear = serde_json::from_value(serde_json::json!({
            "rate": 16000, "convs": [[127, 64, 0], [7, 3, 0], [3, 2, 0]],
        }))
        .unwrap();
        assert_eq!(ear.seconds_of(640, 64), Some(15));
        assert_eq!(ear.seconds_of(640, 15), None);
        assert_eq!(ear.seconds_of(4096, 64), None);
    }

    #[test]
    fn a_window_past_a_fire_is_refused_with_the_seconds_it_holds() {
        assert_eq!(whole(1500, 1500, 0.02), Ok(()));
        let why = whole(1500, 512, 0.02).unwrap_err();
        assert!(why.starts_with("[context_length_exceeded] "), "{why}");
        assert!(why.contains("30.0 s") && why.contains("10.2 s"), "{why}");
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
