//! Depth from one picture: its depth map out, as a PNG and as the model's
//! own numbers, at the picture's size.
//!
//! The model is read by its meta's `depth`: how a picture is sized and
//! normalized, a `still` reading (the pixels to a row a patch), an `encode`
//! reading (the patches' rows, after `lead` rows of the model's own, to their
//! features) and the `heads` (the features, on the patch grid, to columns a
//! pixel).

use std::collections::BTreeMap;

use inferlet::eta::prelude::*;
use inferlet::frames::{Blob, Frames, ImageFormat};
use inferlet::lane::Lane;
use inferlet::media::Filter;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// The attached picture's name (`pie run --file image=room.jpg`).
    image: String,
    /// The head read out, of those the model's meta names.
    head: String,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            image: "image".into(),
            head: "depth".into(),
        }
    }
}

#[derive(Serialize)]
struct Output {
    width: u32,
    height: u32,
    files: Vec<String>,
    /// Which of the first file's numbers are nearer: `greater` or `less`.
    #[serde(skip_serializing_if = "Option::is_none")]
    nearer: Option<Nearer>,
    /// The first file's least and greatest numbers.
    range: [f32; 2],
}

/// The meta's `depth`.
#[derive(Deserialize)]
struct Spec {
    resize: Resize,
    /// The grey (0 to 1) a picture is padded square with, itself centered;
    /// it is read as it is sized where unstated.
    pad: Option<f32>,
    filter: String,
    patch: u32,
    mean: [f32; 3],
    std: [f32; 3],
    still: Step,
    encode: Encode,
    heads: BTreeMap<String, Head>,
}

/// Aspect kept, one side scaled to `side`, each rounded to a multiple.
#[derive(Deserialize)]
struct Resize {
    side: u32,
    multiple: u32,
    by: By,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum By {
    /// The side whose length is relatively nearer `side`.
    Nearest,
    Longest,
}

#[derive(Deserialize)]
struct Step {
    reading: String,
    input: String,
    output: String,
}

#[derive(Deserialize)]
struct Encode {
    #[serde(flatten)]
    step: Step,
    /// The model's own rows before the patches'.
    lead: u32,
    /// The lane's other inputs, a number each.
    #[serde(default)]
    given: BTreeMap<String, i32>,
}

#[derive(Deserialize)]
struct Head {
    #[serde(flatten)]
    step: Step,
    columns: Vec<String>,
    /// For a head whose first column is a depth.
    nearer: Option<Nearer>,
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Nearer {
    Greater,
    Less,
}

impl Resize {
    /// The `(width, height)` a `w` x `h` picture is read at.
    fn of(&self, w: u32, h: u32) -> (u32, u32) {
        let (sw, sh) = (
            f64::from(self.side) / f64::from(w),
            f64::from(self.side) / f64::from(h),
        );
        let scale = match self.by {
            By::Longest => sw.min(sh),
            By::Nearest if (1.0 - sw).abs() < (1.0 - sh).abs() => sw,
            By::Nearest => sh,
        };
        let whole = |len: u32| {
            let many = scale * f64::from(len) / f64::from(self.multiple);
            (many.round_ties_even() as u32).max(1) * self.multiple
        };
        (whole(w), whole(h))
    }
}

fn filter(name: &str) -> Result<Filter> {
    Ok(match name {
        "bilinear" => Filter::Bilinear,
        "bicubic" => Filter::Bicubic,
        "lanczos" => Filter::Lanczos,
        other => return Err(format!("the model's `depth` names no filter: `{other}`")),
    })
}

/// The `encode` reading's features of `n` patches' rows.
async fn encode(spec: &Encode, patches: &[f32], n: u32, pipe: &Pipeline) -> Result<Vec<f32>> {
    let lane = Lane::of(&spec.step.reading)?;
    let (input, output) = (lane.input(&spec.step.input)?, &spec.step.output);
    let mut rows = vec![0f32; (spec.lead * input.width) as usize];
    rows.extend_from_slice(patches);
    let all = spec.lead + n;
    let pass = lane.pass()?;
    pass.release_on_drop();
    pass.input(
        0,
        &input.name,
        &Channel::from_shaped([all, input.width], rows),
    )?;
    for (name, value) in &spec.given {
        pass.input(0, name, &Channel::from(vec![*value]))?;
    }
    // An output of the rows read out is the patches' alone, any other every row's.
    let read = lane
        .decl
        .outputs
        .iter()
        .any(|o| o.name == *output && o.readout);
    if read {
        pass.readout(&Channel::from((spec.lead..all).collect::<Vec<u32>>()))?;
    }
    let (count, width) = (if read { n } else { all }, lane.width(output)?);
    let out = Channel::new([count, width], dtype::f32);
    let name = output.clone();
    pass.epilogue(move || out.put(intrinsics::output_rows(0, &name, count)));
    pass.submit(pipe).map_err(|e| format!("encode: {e}"))?;
    let mut features = out.take_host::<Vec<f32>>().await?;
    features.drain(..((count - n) * width) as usize);
    Ok(features)
}

/// `at` over the `w x h` window of a map, resampled bilinearly to
/// `to_w x to_h`, pixel centers aligned.
fn bilinear(at: impl Fn(usize, usize) -> f32, from: (u32, u32), to: (u32, u32)) -> Vec<f32> {
    let axis = |from: u32, to: u32| -> Vec<(usize, usize, f32)> {
        let scale = from as f32 / to as f32;
        (0..to)
            .map(|i| {
                let x = ((i as f32 + 0.5) * scale - 0.5).clamp(0.0, (from - 1) as f32);
                let low = x.floor();
                (low as usize, x.ceil() as usize, x - low)
            })
            .collect()
    };
    let (xs, ys) = (axis(from.0, to.0), axis(from.1, to.1));
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    for &(y0, y1, fy) in &ys {
        for &(x0, x1, fx) in &xs {
            let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
            let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
            out.push(top * (1.0 - fy) + bottom * fy);
        }
    }
    out
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let meta = inferlet::meta::meta_value()?;
    let spec = meta
        .get("depth")
        .ok_or("the model's meta states no `depth`: it reads none")?;
    let mut spec = Spec::deserialize(spec).map_err(|e| format!("the model's `depth`: {e}"))?;
    let Some(head) = spec.heads.remove(&input.head) else {
        let names: Vec<_> = spec.heads.keys().collect();
        return Err(format!("no head `{}`: it has {names:?}", input.head));
    };
    let blob = inferlet::session::file(&input.image).ok_or_else(|| {
        format!(
            "no file `{}` attached (`--file {}=<path>`)",
            input.image, input.image
        )
    })?;
    let mut picture = Frames::decode(&blob).map_err(|e| format!("image: {e}"))?;
    if picture.count() > 1 {
        picture = picture.frame(0).map_err(|e| format!("image: {e}"))?;
    }
    let (pw, ph) = (picture.width(), picture.height());

    // The picture sized to `w x h`, at `(left, top)` of the plane read.
    let (w, h) = spec.resize.of(pw, ph);
    let (gw, gh) = match spec.pad {
        Some(_) => (w.max(h), w.max(h)),
        None => (w, h),
    };
    let (left, top) = ((gw - w) / 2, (gh - h) / 2);
    let grey = (spec.pad.unwrap_or(0.0) * 255.0).round() as u8;
    let rgb = picture
        .resize(w, h, filter(&spec.filter)?)
        .and_then(|f| f.crop(-(left as i32), -(top as i32), gw, gh, (grey, grey, grey)))
        .and_then(|f| f.encode(ImageFormat::RawRgb8, None))
        .map_err(|e| format!("image: {e}"))?
        .bytes();
    let pixels: Vec<f32> = rgb
        .iter()
        .enumerate()
        .map(|(i, &b)| (f32::from(b) / 255.0 - spec.mean[i % 3]) / spec.std[i % 3])
        .collect();

    let pipe = Pipeline::new();
    let (rows, cols) = (gh / spec.patch, gw / spec.patch);
    let n = rows * cols;
    let pixels = Channel::from_shaped([gh, gw, 3], pixels);
    let patches = Lane::of(&spec.still.reading)?
        .fire(
            &[(&spec.still.input, &pixels)],
            &[(&spec.still.output, n)],
            &pipe,
        )
        .await?
        .remove(0);
    let features = encode(&spec.encode, &patches, n, &pipe).await?;
    let lane = Lane::of(&head.step.reading)?;
    let wide = lane.input(&head.step.input)?.width;
    let features = Channel::from_shaped([rows, cols, wide], features);
    let map = lane
        .fire(
            &[(&head.step.input, &features)],
            &[(&head.step.output, gh * gw)],
            &pipe,
        )
        .await?
        .remove(0);
    pipe.close();

    let send = |blob: &Blob, name: String| {
        inferlet::session::send_file(blob, Some(&name));
        name
    };
    let mut files = Vec::new();
    let mut range = [0.0; 2];
    let columns = head.columns.len();
    for (k, name) in head.columns.iter().enumerate() {
        let at = |x: usize, y: usize| {
            map[((y + top as usize) * gw as usize + x + left as usize) * columns + k]
        };
        let fitted = bilinear(at, (w, h), (pw, ph));
        let bytes: Vec<u8> = fitted.iter().flat_map(|v| v.to_le_bytes()).collect();
        let blob = Blob::from_bytes(&bytes, "application/octet-stream");
        files.push(send(&blob, format!("{name}.f32")));
        if k > 0 {
            continue;
        }
        let low = fitted.iter().copied().fold(f32::INFINITY, f32::min);
        let high = fitted.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        range = [low, high];
        if let Some(nearer) = head.nearer {
            let (black, white) = match nearer {
                Nearer::Greater => (low, high),
                Nearer::Less => (high, low),
            };
            let span = if low == high { 1.0 } else { white - black };
            let grey: Vec<u8> = fitted
                .iter()
                .flat_map(|v| [((v - black) / span * 255.0).round() as u8; 3])
                .collect();
            let png = Frames::from_rgb8(&grey, pw, ph, 1, 0.0)
                .and_then(|f| f.encode(ImageFormat::Png, None))
                .map_err(|e| format!("{name}: {e}"))?;
            files.push(send(&png, format!("{name}.png")));
        }
    }
    Ok(Output {
        width: pw,
        height: ph,
        files,
        nearer: head.nearer,
        range,
    })
}
