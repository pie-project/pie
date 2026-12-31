//! The features of a medium: frames (a clip, or a picture) or a sound
//! (WAV) in, the model's output for each of its tokens or frames out, as raw
//! f32 rows; and, of a model that predicts, those of the frames to come.
//!
//! The model is read by its meta's `features`: the medium it takes, how a
//! frame is sized, cropped and normalized (a sound is heard as its `audio`
//! states), and the readings run in turn, each one's rows the next's input.

use inferlet::eta::prelude::*;
use inferlet::frames::{Blob, Clip as Sent, ImageFormat};
use inferlet::lane::Lane;
use inferlet::media::{Audio, Filter};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// The attached medium's name (`pie run --file input=clip.y4m`).
    input: String,
    /// The tokens of time to predict past the clip's end.
    predict: u32,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            input: "input".into(),
            predict: 0,
        }
    }
}

/// `features.f32` is `shape`: a clip's `[time, height, width, channels]`, a
/// sound's `[time, channels]`. `predicted.f32` is its frames to come, as many
/// in time as were asked for.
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
    predict: Option<Predict>,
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

/// The reading that predicts a clip's tokens from others of it: the ones
/// given as `input`, and of every one its `[time, row, column, mask]` as
/// `places`, `mask` -1 for one given and the mask token for one to predict.
#[derive(Deserialize)]
struct Predict {
    reading: String,
    input: String,
    places: String,
    output: String,
    mask: u32,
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
    let clip = Sent::open(blob).map_err(|e| format!("input: {e}"))?;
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
    let at = |i: u32| match have > count {
        true => (u64::from(i) * u64::from(have) / u64::from(count)) as u32,
        false => i.min(have - 1),
    };
    let at: Vec<u32> = (0..count).map(at).collect();
    let read = clip
        .frames(&at, w, h, filter)
        .map_err(|e| format!("input: {e}"))?;
    for i in 0..count {
        let rgb = read
            .frame(i)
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
async fn main(input: Input) -> Result<Vec<Output>> {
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
    let rows: u32 = shape.iter().product();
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
    let mut outputs = Vec::new();
    if input.predict > 0 {
        let (Some(predict), Medium::Frames(clip)) = (&spec.predict, &spec.medium) else {
            return Err("the model predicts no frames to come".into());
        };
        let [time, height, width] = shape[..] else {
            return Err("a clip's tokens are by time, row and column".into());
        };
        let end = time + input.predict;
        if end > clip.most / clip.tubelet {
            return Err(format!(
                "the clip's {time} tokens of time and {} predicted are past the model's {}",
                input.predict,
                clip.most / clip.tubelet
            ));
        }
        let places: Vec<f32> = (0..end)
            .flat_map(|t| (0..height).flat_map(move |h| (0..width).map(move |w| (t, h, w))))
            .flat_map(|(t, h, w)| {
                let mask = if t < time { -1.0 } else { predict.mask as f32 };
                [t as f32, h as f32, w as f32, mask]
            })
            .collect();
        let all = end * height * width;
        let mut given = features.clone();
        given.resize((all * channels) as usize, 0.0);
        let given = Channel::from_shaped([all, channels], given);
        let places = Channel::from_shaped([all, 4], places);
        let lane = Lane::of(&predict.reading)?;
        let ahead = lane
            .fire(
                &[(&predict.input, &given), (&predict.places, &places)],
                &[(&predict.output, all)],
                &pipe,
            )
            .await?
            .remove(0);
        let wide = lane.width(&predict.output)?;
        let shape = vec![input.predict, height, width, wide];
        outputs.push(send(
            "predicted.f32",
            &ahead[(rows * wide) as usize..],
            shape,
        ));
    }
    pipe.close();
    shape.push(channels);
    outputs.insert(0, send("features.f32", &features, shape));
    Ok(outputs)
}

/// Sends `rows` as the file `file`.
fn send(file: &'static str, rows: &[f32], shape: Vec<u32>) -> Output {
    let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    let blob = Blob::from_bytes(&bytes, "application/octet-stream");
    inferlet::session::send_file(&blob, Some(file));
    Output { file, shape }
}
