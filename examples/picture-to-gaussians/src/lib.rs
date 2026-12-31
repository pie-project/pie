//! A picture of one object and its mask in, the object as 3D Gaussians out,
//! a .ply.
//!
//! The model is read by its meta's `gaussians`: how the picture is cropped,
//! how the latents are sampled, and the columns of a Gaussian. Its readings
//! run in turn: `encode` (the picture to `context` rows), `denoise` (a state
//! of noise and the context to a `velocity`, once a step or more),
//! `structure` (the latents to the `occupancy` of a grid's cells) and
//! `gaussians` (the latents and the occupied cells to their Gaussians).

use inferlet::eta::prelude::*;
use inferlet::frames::{Blob, Frames, ImageFormat};
use inferlet::lane::{Brings, Lane, unheld};
use inferlet::latent;
use inferlet::media::Filter;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// The attached picture's name (`pie run --file image=chair.png`).
    image: String,
    /// The attached mask's: white on the object, black elsewhere.
    mask: String,
    seed: u32,
    /// The sampler's steps and guidance, the model's own if unstated.
    steps: Option<u32>,
    guidance: Option<f32>,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            image: "image".into(),
            mask: "mask".into(),
            seed: 0,
            steps: None,
            guidance: None,
        }
    }
}

#[derive(Serialize)]
struct Output {
    file: &'static str,
    /// The grid's cells the object's surface crosses.
    cells: u32,
    gaussians: u32,
}

/// The meta's `gaussians`.
#[derive(Deserialize)]
struct Spec {
    picture: Picture,
    latents: Latents,
    sampling: Sampling,
    structure: Structure,
    /// The most cells read for their Gaussians.
    cells: u32,
    /// A Gaussian's columns, by their names in a .ply.
    columns: Vec<String>,
}

#[derive(Deserialize)]
struct Picture {
    side: u32,
    /// The context's rows.
    tokens: u32,
    /// The share of the side the object fills, where its alpha is past
    /// `solid`.
    fill: f32,
    solid: f32,
}

#[derive(Deserialize)]
struct Latents {
    rows: u32,
    /// The model's own rows before them.
    lead: u32,
}

#[derive(Deserialize)]
struct Sampling {
    method: Method,
    steps: u32,
    start: f32,
    /// How far a guided pair is taken from its unguided half; the model
    /// reads no such pair where it states none.
    guidance: Option<f32>,
}

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Method {
    Euler,
    Heun,
}

/// A grid of `side` cells a side, its occupancy's `finer` times as many.
#[derive(Deserialize)]
struct Structure {
    side: u32,
    finer: u32,
}

/// The centers of the cells of a grid of `side` a side over [-1, 1], laid
/// (z, y, x).
fn centers(side: u32) -> impl Iterator<Item = [f32; 3]> {
    let at = move |i: u32| (i as f32 + 0.5) * 2.0 / side as f32 - 1.0;
    (0..side).flat_map(move |z| {
        (0..side).flat_map(move |y| (0..side).map(move |x| [at(x), at(y), at(z)]))
    })
}

fn picture(name: &str) -> Result<Frames> {
    let blob = inferlet::session::file(name)
        .ok_or_else(|| format!("no file `{name}` attached (`--file {name}=<path>`)"))?;
    Frames::decode(&blob)
        .and_then(|f| f.frame(0))
        .map_err(|e| format!("{name}: {e}"))
}

fn rgb(frames: &Frames) -> Result<Vec<u8>> {
    let raw = frames.encode(ImageFormat::RawRgb8, None);
    Ok(raw.map_err(|e| format!("the picture: {e}"))?.bytes())
}

/// The picture as the model reads it, `side` square: its RGB times its alpha
/// and its alpha, a pixel, the object in the middle of the crop about the
/// picture's center it fills `fill` of.
fn cropped(spec: &Picture, image: &Frames, mask: &Frames) -> Result<Vec<f32>> {
    let (w, h) = (image.width(), image.height());
    if (mask.width(), mask.height()) != (w, h) {
        return Err(format!(
            "the mask is {}x{} and the picture {w}x{h}",
            mask.width(),
            mask.height()
        ));
    }
    let alpha: Vec<u8> = rgb(mask)?.into_iter().step_by(3).collect();
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let reach = alpha
        .iter()
        .enumerate()
        .filter(|&(_, &a)| f32::from(a) / 255.0 > spec.solid)
        .map(|(i, _)| {
            let (x, y) = (i as u32 % w, i as u32 / w);
            (x as f32 - cx).abs().max((y as f32 - cy).abs())
        })
        .fold(0.0, f32::max);
    if reach == 0.0 {
        return Err("the mask is black: it shows no object".into());
    }
    let side = (2.0 * reach / spec.fill) as u32;
    let corner = |center: f32| (center - side as f32 / 2.0) as i32;
    let cut = |plane: &[u8]| {
        Frames::from_rgb8(plane, w, h, 1, 0.0)
            .and_then(|f| f.crop(corner(cx), corner(cy), side, side, (0, 0, 0)))
            .and_then(|f| f.resize(spec.side, spec.side, Filter::Hamming))
            .map_err(|e| format!("the picture: {e}"))
            .and_then(|f| rgb(&f))
    };
    let seen: Vec<u8> = rgb(image)?
        .iter()
        .enumerate()
        .map(|(i, &c)| (f32::from(c) * f32::from(alpha[i / 3]) / 255.0).round() as u8)
        .collect();
    let solid: Vec<u8> = alpha.iter().flat_map(|&a| [a; 3]).collect();
    let (seen, solid) = (cut(&seen)?, cut(&solid)?);
    let pixels = seen.as_chunks::<3>().0.iter().zip(solid.as_chunks::<3>().0);
    Ok(pixels
        .flat_map(|(&[r, g, b], a)| [r, g, b, a[0]])
        .map(|v| f32::from(v) / 255.0)
        .collect())
}

/// One pass of a group's lanes, each its stream and the inputs it binds, to
/// `rows` rows of the output `name` of the last.
async fn fire(
    reading: &str,
    lanes: &[(&str, &[(&str, &Channel)])],
    (name, rows): (&str, u32),
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    let pass = ForwardPass::new();
    let mut width = 0;
    for (at, (stream, inputs)) in (0..).zip(lanes) {
        let lane = Lane::on(reading, Some(stream))?;
        lane.switch(&pass, at)?;
        pass.group(at, 0)?;
        for (input, data) in *inputs {
            pass.input(at, input, data)?;
        }
        if at as usize + 1 == lanes.len() {
            width = lane.width(name)?;
        }
    }
    let out = Channel::new([rows, width], dtype::f32);
    let (last, name) = (lanes.len() as u32 - 1, name.to_string());
    pass.epilogue(move || out.put(intrinsics::output_rows(last, &name, rows)));
    pass.submit(pipe).map_err(|e| format!("{reading}: {e}"))?;
    let rows = out.take_host::<Vec<f32>>().await?;
    out.release();
    Ok(rows)
}

/// Refuses `what`, a pass of `reading` whose lanes bring the rows and voxels
/// stated by their streams, where this deployment does not hold it.
fn seated(what: &str, reading: &str, lanes: &[(&str, u32, u32)]) -> Result<()> {
    let of = |&(stream, rows, voxels): &(&str, u32, u32)| {
        Ok((Lane::on(reading, Some(stream))?, rows, voxels))
    };
    let lanes = lanes.iter().map(of).collect::<Result<Vec<_>>>()?;
    let brings: Vec<Brings> = (lanes.iter())
        .map(|&(ref lane, rows, voxels)| Brings { lane, rows, voxels })
        .collect();
    match unheld(&brings)? {
        Some(why) => Err(format!("{what} takes {why}")),
        None => Ok(()),
    }
}

/// The latents' velocity between two times.
struct Denoiser<'a> {
    latents: &'a Latents,
    context: Channel,
    guided: bool,
    guidance: f32,
    pipe: &'a Pipeline,
}

impl Denoiser<'_> {
    async fn half(&self, x: &Channel, times: &Channel, keep: f32) -> Result<Vec<f32>> {
        let mut context = vec![("context", &self.context)];
        let keep = Channel::from([keep]);
        if self.guided {
            context.push(("keep", &keep));
        }
        let lanes: [(&str, &[(&str, &Channel)]); 2] = [
            ("context", &context),
            ("latents", &[("latents", x), ("times", times)]),
        ];
        let rows = self.latents.lead + self.latents.rows;
        let mut v = fire("denoise", &lanes, ("velocity", rows), self.pipe).await?;
        keep.release();
        let width = v.len() / rows as usize;
        v.drain(..self.latents.lead as usize * width);
        Ok(v)
    }

    async fn velocity(&self, x: &[f32], from: f32, to: f32) -> Result<Vec<f32>> {
        let width = x.len() as u32 / self.latents.rows;
        let mut rows = vec![0f32; (self.latents.lead * width) as usize];
        rows.extend_from_slice(x);
        let x = Channel::from_shaped([self.latents.lead + self.latents.rows, width], rows);
        let times = Channel::from([from, to]);
        let mut v = self.half(&x, &times, 1.0).await?;
        if self.guided && self.guidance != 1.0 {
            let empty = self.half(&x, &times, 0.0).await?;
            for (v, e) in v.iter_mut().zip(empty) {
                *v = e + self.guidance * (*v - e);
            }
        }
        x.release();
        times.release();
        Ok(v)
    }
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let meta = inferlet::meta::meta_value()?;
    let spec = meta
        .get("gaussians")
        .ok_or("the model's meta states no `gaussians`: it makes none")?;
    let spec = Spec::deserialize(spec).map_err(|e| format!("the model's `gaussians`: {e}"))?;
    // (asked before the first pass, not found after the last step)
    let (latents, coarse) = (spec.latents.rows, spec.structure.side);
    let step = [
        ("context", spec.picture.tokens, 0),
        ("latents", spec.latents.lead + latents, 0),
    ];
    seated("a step of the model's latents", "denoise", &step)?;
    let cells = coarse.pow(3);
    let structure = [("latents", latents, 0), ("queries", cells, cells)];
    seated("the object's structure", "structure", &structure)?;
    let (image, mask) = (picture(&input.image)?, picture(&input.mask)?);
    let pixels = cropped(&spec.picture, &image, &mask)?;
    let pipe = Pipeline::new();

    // The picture's context, and beside it the noise to start from.
    let encode = Lane::of("encode")?;
    let (side, tokens) = (spec.picture.side, spec.picture.tokens);
    let wide = encode.width("context")?;
    let latent_dim = Lane::on("denoise", Some("latents"))?.width("velocity")?;
    let shape = [spec.latents.rows, latent_dim];
    let context = Channel::new([tokens, wide], dtype::f32);
    let noise = Channel::new(shape, dtype::f32);
    let pass = encode.pass()?;
    pass.release_on_drop();
    let pixels = Channel::from_shaped([side, side, 4], pixels);
    pass.input(0, "pixels", &pixels)?;
    let seed = Channel::from(latent::rng_state(input.seed));
    pass.epilogue(move || {
        context.put(intrinsics::output_rows(0, "context", tokens));
        noise.put(latent::noise(shape, &seed.take()));
    });
    pass.submit(&pipe).map_err(|e| format!("encode: {e}"))?;
    let rows = context.take_host::<Vec<f32>>().await?;
    let mut x = noise.take_host::<Vec<f32>>().await?;

    let sampling = &spec.sampling;
    let steps = input.steps.unwrap_or(sampling.steps).max(1);
    let denoiser = Denoiser {
        latents: &spec.latents,
        context: Channel::from_shaped([tokens, wide], rows),
        guided: sampling.guidance.is_some()
            || Lane::on("denoise", Some("context"))?.input("keep").is_ok(),
        guidance: input.guidance.or(sampling.guidance).unwrap_or(1.0),
        pipe: &pipe,
    };
    if input.guidance.is_some() && !denoiser.guided {
        return Err("this model reads no guidance".into());
    }
    let time = |i: u32| sampling.start + (1.0 - sampling.start) * i as f32 / steps as f32;
    for i in 0..steps {
        let (from, to) = (time(i), time(i + 1));
        let v = denoiser.velocity(&x, from, to).await?;
        let ahead: Vec<f32> = x.iter().zip(&v).map(|(x, v)| x + (to - from) * v).collect();
        x = if sampling.method == Method::Heun {
            let next = denoiser.velocity(&ahead, to, to).await?;
            let mean = v.iter().zip(next).map(|(a, b)| 0.5 * (a + b));
            x.iter()
                .zip(mean)
                .map(|(x, v)| x + (to - from) * v)
                .collect()
        } else {
            ahead
        };
    }

    let x = Channel::from_shaped(shape, x);
    let queries: Vec<f32> = centers(coarse).flatten().collect();
    let queries = Channel::from_shaped([coarse, coarse, coarse, 3], queries);
    let fine = coarse * spec.structure.finer;
    let occupancy = fire(
        "structure",
        &[
            ("latents", &[("latents", &x)]),
            ("queries", &[("centers", &queries)]),
        ],
        ("occupancy", fine * fine * fine),
        &pipe,
    )
    .await?;
    let found: Vec<[f32; 3]> = centers(fine)
        .zip(occupancy)
        .filter_map(|(center, logit)| (logit > 0.0).then_some(center))
        .collect();
    let cells = found.len() as u32;
    if cells == 0 {
        return Err("the model found no object in the picture".into());
    }
    if cells > spec.cells {
        return Err(format!(
            "the object fills {cells} cells and the model reads at most {}",
            spec.cells
        ));
    }

    let lanes = [("latents", latents, 0), ("queries", cells, 0)];
    seated(&format!("the object's {cells} cells"), "gaussians", &lanes)?;
    let found = Channel::from_shaped([cells, 3], found.concat());
    let gaussians = fire(
        "gaussians",
        &[
            ("latents", &[("latents", &x)]),
            ("queries", &[("centers", &found)]),
        ],
        ("gaussians", cells),
        &pipe,
    )
    .await?;
    pipe.close();

    // A cell's row is its Gaussians' columns, one after another: a binary
    // .ply's body as it is.
    let count = (gaussians.len() / spec.columns.len()) as u32;
    let mut ply = format!("ply\nformat binary_little_endian 1.0\nelement vertex {count}\n");
    for column in &spec.columns {
        ply += &format!("property float {column}\n");
    }
    ply += "end_header\n";
    let mut ply = ply.into_bytes();
    ply.reserve_exact(gaussians.len() * 4);
    ply.extend(gaussians.iter().flat_map(|v| v.to_le_bytes()));
    let file = "object.ply";
    let blob = Blob::from_bytes(&ply, "application/octet-stream");
    inferlet::session::send_file(&blob, Some(file));
    Ok(Output {
        file,
        cells,
        gaussians: count,
    })
}
