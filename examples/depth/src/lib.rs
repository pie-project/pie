//! Depth from one picture, or from several of one scene read together: a
//! depth map each out, as a PNG and as the model's own numbers, at the
//! picture's size.
//!
//! The model is read by its meta's `depth`: how a picture is sized and
//! normalized, a `still` reading (the pixels to a row a patch), an `encode`
//! reading (the patches' rows, after `lead` rows of the model's own, to their
//! features) and the `heads` (the features, on the patch grid, to columns a
//! pixel). A model with a camera head states its `camera` too: the first of
//! a picture's `lead` rows to the pose of the camera that took it. One that
//! reads a scene states `encode.later`, what its pictures after the first
//! are given, and one that follows points through it its `tracks`.

mod tracks;

use std::collections::BTreeMap;

use inferlet::eta::prelude::*;
use inferlet::frames::{Blob, Frames, ImageFormat};
use inferlet::lane::Lane;
use inferlet::media::Filter;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// The attached picture's name (`pie run --file image=room.jpg`), or
    /// the names of a scene's pictures, `;`-separated.
    image: String,
    /// The head read out, of those the model's meta names.
    head: String,
    /// Points of a scene's first picture to find in the others: `x,y` in its
    /// pixels, `;`-separated.
    points: String,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            image: "image".into(),
            head: "depth".into(),
            points: String::new(),
        }
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum Output {
    One(Seen),
    Scene { pictures: Vec<Seen> },
}

/// What was read off a picture.
#[derive(Serialize)]
struct Seen {
    width: u32,
    height: u32,
    files: Vec<String>,
    /// Which of the first file's numbers are nearer: `greater` or `less`.
    #[serde(skip_serializing_if = "Option::is_none")]
    nearer: Option<Nearer>,
    /// The first file's least and greatest numbers.
    range: [f32; 2],
    /// The camera that took the picture, of a model that has a camera head.
    #[serde(skip_serializing_if = "Option::is_none")]
    camera: Option<Pose>,
    /// Where each of the points asked for is, in the order given.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    points: Vec<Point>,
}

/// A point of the first picture in this one, in this one's pixels.
#[derive(Serialize)]
struct Point {
    x: f32,
    y: f32,
    /// How likely it is seen here, and its place right: 0 to 1.
    visibility: f32,
    confidence: f32,
}

/// A camera's pose, world to camera (x right, y down, z forward), the world
/// that of the scene's first camera.
#[derive(Serialize)]
struct Pose {
    translation: [f32; 3],
    /// A quaternion, its real part last.
    rotation: [f32; 4],
    /// The angles the frame the model reads spans, in radians: its height's,
    /// then its width's.
    fov: [f32; 2],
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
    camera: Option<Camera>,
    tracks: Option<tracks::Tracks>,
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
    /// The same inputs of a scene's pictures after the first, of a model
    /// that reads a scene's pictures together.
    later: Option<BTreeMap<String, i32>>,
}

#[derive(Deserialize)]
struct Head {
    #[serde(flatten)]
    step: Step,
    columns: Vec<String>,
    /// For a head whose first column is a depth.
    nearer: Option<Nearer>,
}

/// The camera head, run `steps` times: the first pass with `refine` 0, each
/// after with `refine` 1 and the `encoding` the last one wrote.
#[derive(Deserialize)]
struct Camera {
    #[serde(flatten)]
    step: Step,
    refine: String,
    encoding: String,
    steps: u32,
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

/// A picture sized to `size`, at `at` of the `grid` read, and its pixels.
struct Sized {
    picture: (u32, u32),
    size: (u32, u32),
    grid: (u32, u32),
    at: (u32, u32),
    pixels: Vec<f32>,
}

impl Spec {
    /// The attached picture `name` as the model reads it.
    fn read(&self, name: &str) -> Result<Sized> {
        let blob = inferlet::session::file(name)
            .ok_or_else(|| format!("no file `{name}` attached (`--file {name}=<path>`)"))?;
        let mut picture = Frames::decode(&blob).map_err(|e| format!("{name}: {e}"))?;
        if picture.count() > 1 {
            picture = picture.frame(0).map_err(|e| format!("{name}: {e}"))?;
        }
        let (pw, ph) = (picture.width(), picture.height());
        let (w, h) = self.resize.of(pw, ph);
        let (gw, gh) = match self.pad {
            Some(_) => (w.max(h), w.max(h)),
            None => (w, h),
        };
        let (left, top) = ((gw - w) / 2, (gh - h) / 2);
        let grey = (self.pad.unwrap_or(0.0) * 255.0).round() as u8;
        let rgb = picture
            .resize(w, h, filter(&self.filter)?)
            .and_then(|f| f.crop(-(left as i32), -(top as i32), gw, gh, (grey, grey, grey)))
            .and_then(|f| f.encode(ImageFormat::RawRgb8, None))
            .map_err(|e| format!("{name}: {e}"))?
            .bytes();
        let pixels = rgb
            .iter()
            .enumerate()
            .map(|(i, &b)| (f32::from(b) / 255.0 - self.mean[i % 3]) / self.std[i % 3])
            .collect();
        Ok(Sized {
            picture: (pw, ph),
            size: (w, h),
            grid: (gw, gh),
            at: (left, top),
            pixels,
        })
    }
}

/// The `encode` reading's features of each picture's patches' rows, and
/// those of the model's own rows before them, none where it reads out the
/// patches' alone. A scene's pictures are lanes of one group.
async fn encode(
    spec: &Encode,
    pictures: &[Vec<f32>],
    pipe: &Pipeline,
) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
    let lane = Lane::of(&spec.step.reading)?;
    let (input, output) = (lane.input(&spec.step.input)?, &spec.step.output);
    let counts: Vec<u32> = pictures
        .iter()
        .map(|patches| patches.len() as u32 / input.width)
        .collect();
    let (all, most) = (
        counts.iter().map(|n| spec.lead + n).sum::<u32>(),
        inferlet::model::max_pass_rows(),
    );
    if most > 0 && all > most {
        return Err(format!(
            "{} pictures make {all} rows, and one fire of this model holds {most}: give fewer",
            pictures.len()
        ));
    }
    let pass = ForwardPass::new();
    pass.release_on_drop();
    // An output of the rows read out is the patches' alone, any other every row's.
    let read = lane
        .decl
        .outputs
        .iter()
        .any(|o| o.name == *output && o.readout);
    let width = lane.width(output)?;
    let (mut outs, mut indices, mut from) = (Vec::new(), Vec::new(), 0);
    for (at, (patches, &n)) in (0u32..).zip(pictures.iter().zip(&counts)) {
        lane.switch(&pass, at)?;
        if pictures.len() > 1 {
            pass.group(at, 0)?;
        }
        let mut rows = vec![0f32; (spec.lead * input.width) as usize];
        rows.extend_from_slice(patches);
        pass.input(
            at,
            &input.name,
            &Channel::from_shaped([spec.lead + n, input.width], rows),
        )?;
        let given = match &spec.later {
            Some(later) if at > 0 => later,
            _ => &spec.given,
        };
        for (name, value) in given {
            pass.input(at, name, &Channel::from(vec![*value]))?;
        }
        indices.extend(from + spec.lead..from + spec.lead + n);
        from += spec.lead + n;
        let count = if read { n } else { spec.lead + n };
        outs.push((Channel::new([count, width], dtype::f32), count));
    }
    if read {
        pass.readout(&Channel::from(indices))?;
    }
    let (name, puts) = (output.clone(), outs.clone());
    pass.epilogue(move || {
        for (at, (out, count)) in (0u32..).zip(&puts) {
            out.put(intrinsics::output_rows(at, &name, *count));
        }
    });
    pass.submit(pipe).map_err(|e| format!("encode: {e}"))?;
    let mut features = Vec::new();
    for ((out, count), n) in outs.into_iter().zip(counts) {
        let mut own = out.take_host::<Vec<f32>>().await?;
        let patches = own.split_off(((count - n) * width) as usize);
        features.push((patches, own));
    }
    Ok(features)
}

/// The poses the camera head reads off a scene's pictures, a row each: the
/// last columns, the encoder's last layer, of the first of the model's own
/// rows (`own`, `features` wide).
async fn poses(spec: &Camera, own: &[&[f32]], features: u32, pipe: &Pipeline) -> Result<Vec<Pose>> {
    let lane = Lane::of(&spec.step.reading)?;
    let wide = lane.input(&spec.step.input)?.width;
    let mut tokens = Vec::new();
    for rows in own {
        let row = rows
            .get(..features as usize)
            .and_then(|row| row.get(row.len().checked_sub(wide as usize)?..))
            .ok_or("the encoder writes no row the camera head reads")?;
        tokens.extend_from_slice(row);
    }
    let n = own.len() as u32;
    let (code, width) = (lane.width(&spec.encoding)?, lane.width(&spec.step.output)?);
    let mut encoding = vec![0f32; (n * code) as usize];
    let mut poses = Vec::new();
    for step in 0..spec.steps {
        let refine = Channel::from(vec![step.min(1) as f32]);
        let mut out = lane
            .fire(
                &[
                    (
                        &spec.step.input,
                        &Channel::from_shaped([n, wide], tokens.as_slice()),
                    ),
                    (&spec.refine, &refine),
                    (&spec.encoding, &Channel::from_shaped([n, code], encoding)),
                ],
                &[(&spec.encoding, n), (&spec.step.output, n)],
                pipe,
            )
            .await?;
        poses = out.remove(1);
        encoding = out.remove(0);
    }
    poses
        .chunks(width as usize)
        .map(|pose| match *pose {
            [x, y, z, i, j, k, r, high, wide] => Ok(Pose {
                translation: [x, y, z],
                rotation: [i, j, k, r],
                fov: [high, wide],
            }),
            _ => Err(format!("a camera pose is 9 numbers, not {width}")),
        })
        .collect()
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

/// The points `text` names: `x,y` pairs, `;`-separated.
fn points(text: &str) -> Result<Vec<[f32; 2]>> {
    text.split(';')
        .map(str::trim)
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            pair.split_once(',')
                .and_then(|(x, y)| Some([x.trim().parse().ok()?, y.trim().parse().ok()?]))
                .ok_or_else(|| format!("`{pair}` is no point: give `--points \"x,y;x,y\"`"))
        })
        .collect()
}

impl Sized {
    /// Pixel `[x, y]` of the picture, in the pixels of the grid read.
    fn inward(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        let to = |v: f32, size: u32, from: u32, at: u32| {
            (v + 0.5) * size as f32 / from as f32 - 0.5 + at as f32
        };
        [
            to(x, self.size.0, self.picture.0, self.at.0),
            to(y, self.size.1, self.picture.1, self.at.1),
        ]
    }

    /// Whether `[x, y]` is a pixel of the picture.
    fn holds(&self, [x, y]: [f32; 2]) -> bool {
        let (w, h) = (self.picture.0 as f32, self.picture.1 as f32);
        (0.0..=w - 1.0).contains(&x) && (0.0..=h - 1.0).contains(&y)
    }

    /// [`Sized::inward`]'s inverse.
    fn outward(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        let to = |v: f32, size: u32, from: u32, at: u32| {
            (v - at as f32 + 0.5) * from as f32 / size as f32 - 0.5
        };
        [
            to(x, self.size.0, self.picture.0, self.at.0),
            to(y, self.size.1, self.picture.1, self.at.1),
        ]
    }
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
    let names: Vec<&str> = input
        .image
        .split(';')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect();
    if names.is_empty() {
        return Err("no picture: give `--file image=<path>`".into());
    }
    if names.len() > 1 && spec.encode.later.is_none() {
        return Err(format!(
            "{} pictures: this model reads one at a time, not a scene's together",
            names.len()
        ));
    }

    let asked = points(&input.points)?;
    if !asked.is_empty() && spec.tracks.is_none() {
        return Err("this model follows no points".into());
    }
    if !asked.is_empty() && names.len() < 2 {
        return Err("points are followed from a scene's first picture: give two or more".into());
    }

    let pipe = Pipeline::new();
    let still = Lane::of(&spec.still.reading)?;
    let (mut pictures, mut patches) = (Vec::new(), Vec::new());
    for name in &names {
        let mut picture = spec.read(name)?;
        let (gw, gh) = picture.grid;
        let pixels = Channel::from_shaped([gh, gw, 3], std::mem::take(&mut picture.pixels));
        let n = (gh / spec.patch) * (gw / spec.patch);
        let mut out = still
            .fire(
                &[(&spec.still.input, &pixels)],
                &[(&spec.still.output, n)],
                &pipe,
            )
            .await?;
        patches.push(out.remove(0));
        pictures.push(picture);
    }
    let features = encode(&spec.encode, &patches, &pipe).await?;
    let lane = Lane::of(&head.step.reading)?;
    let wide = lane.input(&head.step.input)?.width;
    let mut cameras = match &spec.camera {
        Some(camera) => {
            let own: Vec<&[f32]> = features.iter().map(|(_, own)| own.as_slice()).collect();
            poses(camera, &own, wide, &pipe).await?
        }
        None => Vec::new(),
    }
    .into_iter();

    let mut tracks = Vec::new();
    if let (Some(spec), false) = (&spec.tracks, asked.is_empty()) {
        spec.most(pictures.len())?;
        let mut maps = Vec::new();
        for (picture, (features, _)) in pictures.iter().zip(&features) {
            maps.push(spec.map(picture.grid, features, &pipe).await?);
        }
        if let Some(at) = (asked.iter()).find(|at| !pictures[0].holds(**at)) {
            return Err(format!("the first picture holds no pixel {at:?}"));
        }
        let down = spec.down as f32;
        let from: Vec<[f32; 2]> = (asked.iter())
            .map(|&at| pictures[0].inward(at).map(|v| v / down))
            .collect();
        tracks = spec.follow(maps, &from, pictures[0].grid.0, &pipe).await?;
    }
    let mut tracks = tracks.into_iter();

    let mut seen = Vec::new();
    for ((name, picture), (features, _)) in names.iter().zip(&pictures).zip(features) {
        let (gw, gh) = picture.grid;
        let features = Channel::from_shaped([gh / spec.patch, gw / spec.patch, wide], features);
        let map = lane
            .fire(
                &[(&head.step.input, &features)],
                &[(&head.step.output, gh * gw)],
                &pipe,
            )
            .await?
            .remove(0);
        let prefix = if names.len() > 1 {
            format!("{name}-")
        } else {
            String::new()
        };
        let mut read = write(&head, picture, &map, &prefix, cameras.next())?;
        let down = spec.tracks.as_ref().map_or(1, |spec| spec.down) as f32;
        read.points = (tracks.next().into_iter().flatten())
            .map(|place| {
                let [x, y] = picture.outward(place.at.map(|v| v * down));
                Point {
                    x,
                    y,
                    visibility: place.visibility,
                    confidence: place.confidence,
                }
            })
            .collect();
        seen.push(read);
    }
    pipe.close();
    Ok(match seen.len() {
        1 => Output::One(seen.remove(0)),
        _ => Output::Scene { pictures: seen },
    })
}

/// Sends `picture`'s `map` as files, a head's column each, their names after
/// `prefix`.
fn write(
    head: &Head,
    picture: &Sized,
    map: &[f32],
    prefix: &str,
    camera: Option<Pose>,
) -> Result<Seen> {
    let (pw, ph) = picture.picture;
    let (left, top) = picture.at;
    let gw = picture.grid.0;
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
        let fitted = bilinear(at, picture.size, (pw, ph));
        let bytes: Vec<u8> = fitted.iter().flat_map(|v| v.to_le_bytes()).collect();
        let blob = Blob::from_bytes(&bytes, "application/octet-stream");
        files.push(send(&blob, format!("{prefix}{name}.f32")));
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
            files.push(send(&png, format!("{prefix}{name}.png")));
        }
    }
    Ok(Seen {
        width: pw,
        height: ph,
        files,
        nearer: head.nearer,
        range,
        camera,
        points: Vec::new(),
    })
}
