//! The features of a medium: frames (y4m, GIF, or a picture) or a sound
//! (WAV) in, the model's output for each of its tokens or frames out, as raw
//! f32 rows.
//!
//! The model is read by its meta's `features`: the medium it takes, how a
//! frame is sized, cropped and normalized (a sound is heard as its `audio`
//! states), and the readings run in turn, each one's rows the next's input.

use inferlet::eta::prelude::*;
use inferlet::frames::{Blob, Frames, ImageFormat};
use inferlet::lane::Lane;
use inferlet::media::{Audio, Filter};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// The attached medium's name (`pie run --file input=clip.y4m`).
    input: String,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            input: "input".into(),
        }
    }
}

/// `features.f32` is `shape`: a clip's `[time, height, width, channels]`, a
/// sound's `[time, channels]`.
#[derive(Serialize)]
struct Output {
    file: &'static str,
    shape: Vec<u32>,
}

/// The meta's `features`.
#[derive(Deserialize)]
struct Spec {
    medium: Medium,
    steps: Vec<Step>,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Medium {
    Frames(Clip),
    Sound,
}

#[derive(Deserialize)]
struct Step {
    reading: String,
    input: String,
    output: String,
}

#[derive(Deserialize)]
struct Clip {
    /// The most frames read, and those a token spans.
    most: u32,
    tubelet: u32,
    /// The shorter side a frame is sized to, and the square cut from its center.
    shortest_edge: u32,
    crop: u32,
    filter: String,
    patch: u32,
    mean: [f32; 3],
    std: [f32; 3],
}

/// The meta's `audio`, of a model that hears samples: its convolutions over
/// them, `[kernel, stride, padding]` each.
#[derive(Deserialize)]
struct Heard {
    convs: Vec<[u32; 3]>,
}

fn filter(name: &str) -> Result<Filter> {
    Ok(match name {
        "bilinear" => Filter::Bilinear,
        "bicubic" => Filter::Bicubic,
        "lanczos" => Filter::Lanczos,
        other => return Err(format!("the model's `features` names no filter: `{other}`")),
    })
}

/// The clip's pixels, and the grid of its tokens.
fn frames(spec: &Clip, blob: &Blob) -> Result<(Channel, Vec<u32>)> {
    let clip = Frames::decode(blob).map_err(|e| format!("input: {e}"))?;
    // The frames read: evenly spaced over a longer clip; a shorter one's
    // all, its last again to a whole tubelet.
    let have = clip.count();
    let count = have.min(spec.most).next_multiple_of(spec.tubelet);
    let short = clip.width().min(clip.height());
    let sized =
        |side: u32| (u64::from(side) * u64::from(spec.shortest_edge) / u64::from(short)) as u32;
    let (w, h, crop) = (sized(clip.width()), sized(clip.height()), spec.crop);
    // A half pixel to the top left, as Transformers' processors cut.
    let window = |side: u32| ((side - crop) / 2) as i32;
    let filter = filter(&spec.filter)?;
    let mut pixels = Vec::with_capacity((count * crop * crop * 3) as usize);
    for i in 0..count {
        let at = if have > count {
            (u64::from(i) * u64::from(have) / u64::from(count)) as u32
        } else {
            i.min(have - 1)
        };
        let rgb = clip
            .frame(at)
            .and_then(|f| f.resize(w, h, filter))
            .and_then(|f| f.crop(window(w), window(h), crop, crop, (0, 0, 0)))
            .and_then(|f| f.encode(ImageFormat::RawRgb8, None))
            .map_err(|e| format!("input: {e}"))?
            .bytes();
        pixels.extend(
            rgb.iter()
                .enumerate()
                .map(|(i, &b)| (f32::from(b) / 255.0 - spec.mean[i % 3]) / spec.std[i % 3]),
        );
    }
    let side = crop / spec.patch;
    let pixels = Channel::from_shaped([count, crop, crop, 3], pixels);
    Ok((pixels, vec![count / spec.tubelet, side, side]))
}

/// The sound's samples, as the host hears them for the model, and the
/// frames its convolutions make of them.
fn sound(heard: &Heard, blob: &Blob) -> Result<(Channel, Vec<u32>)> {
    let clip = Audio::decode(blob).map_err(|e| format!("input: {e}"))?;
    let samples = clip.frames();
    let made = heard
        .convs
        .iter()
        .try_fold(samples, |n, [kernel, by, pad]| {
            Some((n + 2 * pad).checked_sub(*kernel)? / by + 1)
        });
    let time = made.ok_or("the sound is too short for the model")?;
    let x = Channel::seeded([samples, 1, 1, clip.mels()], dtype::f32);
    x.set_audio(&clip, 0, samples, 1, true)?;
    Ok((x, vec![time]))
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let meta = inferlet::meta::meta_value()?;
    let spec = meta
        .get("features")
        .ok_or("the model's meta states no `features`")?;
    let spec = Spec::deserialize(spec).map_err(|e| format!("the model's `features`: {e}"))?;
    let name = &input.input;
    let blob = inferlet::session::file(name)
        .ok_or_else(|| format!("no file `{name}` attached (`--file {name}=<path>`)"))?;
    let (mut x, mut shape) = match &spec.medium {
        Medium::Frames(clip) => frames(clip, &blob)?,
        Medium::Sound => {
            let heard = Heard::deserialize(&meta["audio"])
                .map_err(|e| format!("the model's `audio`: {e}"))?;
            sound(&heard, &blob)?
        }
    };
    let rows = shape.iter().product();
    let pipe = Pipeline::new();
    let (mut features, mut channels) = (Vec::new(), 0);
    for (i, step) in spec.steps.iter().enumerate() {
        if i > 0 {
            x = Channel::from_shaped([rows, channels], features);
        }
        let lane = Lane::of(&step.reading)?;
        features = lane
            .fire(&[(&step.input, &x)], &[(&step.output, rows)], &pipe)
            .await?
            .remove(0);
        channels = lane.width(&step.output)?;
    }
    pipe.close();
    shape.push(channels);
    let bytes: Vec<u8> = features.iter().flat_map(|v| v.to_le_bytes()).collect();
    let file = "features.f32";
    let blob = Blob::from_bytes(&bytes, "application/octet-stream");
    inferlet::session::send_file(&blob, Some(file));
    Ok(Output { file, shape })
}
