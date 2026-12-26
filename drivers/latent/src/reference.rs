//! The pictures an edit hands the model: its `reference` stream's.
//!
//! A model that reads references states a `denoise` stream named
//! `reference`, a lane a picture, grouped with its prompt's and its target's
//! lanes. The lane binds the picture's latent as `latents` and its place
//! among the request's pictures, `0..`, as an input of the stream's own
//! name: how that place sets the picture's positions apart from the target's
//! is the model's. A model that states no such stream refuses a picture by
//! name.
//!
//! Each picture is laid out as the model's meta states (`reference`): shrunk
//! by Lanczos under `max_pixels` where it is larger, its sides floored, then
//! its centre cut to whole multiples of `multiple` a side (by default the
//! latent's `spatial_compression`) ([`Layout::fit`]); or, where the model
//! states `min_pixels` too, scaled into both with its sides rounded to the
//! multiple, nothing cut, the first of an edit of no size to
//! `canvas_min_pixels` at least ([`Within`]); or, where it states its
//! `short_edge`, scaled so its shorter side is within it, and cut from its
//! corner ([`ShortEdge`]). A model whose text encoder
//! reads the pictures too states the pixels or the short edge it reads each
//! at (`text`), and
//! its format how they are written ([`compat::formats::latent::seen`]); one
//! that reads a picture's latent with noise in it states how much (`noise`).
//! A model that lays a
//! lone picture out otherwise states how (`reference.alone`): fitted under
//! its `max_pixels` and `max_side`, set centred on the canvas of its sides
//! rounded up to the multiple (each held to `min_side`..`max_side`, the
//! fit shrunk until the canvas holds under the pixels), the canvas past it
//! the picture mirrored about its edges (`mirror`); an edit of no size then
//! makes the canvas and answers the picture's window of it
//! ([`Layout::fit_alone`]). It is read by the `vae.encode` reading into the
//! latent `[1, h, w, channels]` its lane binds, in `[-1, 1]` as the frames
//! seam puts it: past what one fire of it seats, a tile at a time where the
//! model's meta states its release's tiled encode ([`encode`]).

use compat::ApiError;
use compat::formats::latent::{Seen, seen};
use compat::image::Picture;
use compat::images::{ImageRequest, Reference};
use inferlet::latent::prelude::*;
use inferlet::media::{Filter, Frames, Image, MirrorEdge};
use inferlet::pieces::{Encoded, Mark, Pieces, Span};
use serde_json::Value;

use crate::{Failed, MORE_MEMORY, lane, on, tile, video};

/// The stream a picture is read in, and the input its place is bound as.
pub const STREAM: &str = "reference";

/// How a picture is laid out before the model reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// The most pixels a picture keeps; a larger one is shrunk under it.
    pub max_pixels: Option<u64>,
    /// What each side is cut (or, alone, padded) to a whole multiple of.
    pub multiple: u32,
    /// The pixels every picture is resized to about, whole, where the model
    /// states them (`pixels`).
    pub about: Option<u64>,
    /// The least pixels of a picture resized whole, where the model states
    /// them.
    pub within: Option<Within>,
    /// The bounds of a picture's shorter side, where the model states them.
    pub short_edge: Option<ShortEdge>,
    /// How a lone picture is laid out, where the model states it apart.
    pub alone: Option<Alone>,
}

/// The least pixels a picture is scaled up to, and those of the one that
/// makes the edit's canvas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Within {
    pub min_pixels: u64,
    pub canvas_min_pixels: u64,
}

/// The least and the most pixels a picture's shorter side is read at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortEdge {
    pub min: u32,
    pub max: u32,
}

impl ShortEdge {
    /// The bounds a meta's `short_edge` states: `{"min", "max"}`.
    fn of(stated: &Value) -> std::result::Result<ShortEdge, String> {
        let side = |key: &str| {
            (stated.get(key).and_then(Value::as_u64)).and_then(|n| u32::try_from(n).ok())
        };
        match (side("min"), side("max")) {
            (Some(min), Some(max)) if min > 0 && min <= max => Ok(ShortEdge { min, max }),
            _ => Err(format!(
                "a `short_edge` is a `min` to a `max`, not {stated}"
            )),
        }
    }

    /// `width` x `height`, its own where its shorter side is within the
    /// bounds; else scaled to the nearer one, each side rounded (half to
    /// even) to a multiple of `multiple`, at least one.
    fn fit(self, width: u32, height: u32, multiple: u32) -> (u32, u32) {
        let short = width.min(height);
        let to = short.clamp(self.min, self.max);
        if to == short {
            return (width, height);
        }
        let scale = f64::from(to) / f64::from(short);
        let side = |v: u32| {
            let of = (f64::from(v) * scale / f64::from(multiple)).round_ties_even() as u32;
            of.max(1) * multiple
        };
        (side(width), side(height))
    }
}

/// What the model's text encoder reads each picture at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SeenAt {
    Pixels(u64),
    ShortEdge(ShortEdge),
}

/// `width` x `height` scaled to `pixels`, each side rounded (half to even)
/// to a multiple of `multiple`, at least one.
pub fn scaled(width: u32, height: u32, pixels: f64, multiple: u32) -> (u32, u32) {
    let scale = (pixels / (f64::from(width) * f64::from(height))).sqrt();
    let side = |v: u32| {
        let of = (f64::from(v) * scale / f64::from(multiple)).round_ties_even() as u32;
        of.max(1) * multiple
    };
    (side(width), side(height))
}

/// The size the model's text encoder reads a `width` x `height` picture at:
/// about `pixels`, its sides multiples of `multiple`; its own where they are
/// and it is within a fifth of `pixels`.
fn seen_at(width: u32, height: u32, pixels: u64, multiple: u32) -> (u32, u32) {
    let area = f64::from(width) * f64::from(height);
    let about = pixels as f64;
    let whole = width.is_multiple_of(multiple) && height.is_multiple_of(multiple);
    if whole && (0.8 * about..=1.2 * about).contains(&area) {
        return (width, height);
    }
    scaled(width, height, about, multiple)
}

/// A lone picture's canvas: fitted under `max_pixels` (the canvas's) and
/// `max_side`, each side of the canvas held to `min_side..=max_side`, the
/// canvas past the picture mirrored by `mirror`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alone {
    pub max_pixels: u64,
    pub min_side: u32,
    pub max_side: u32,
    pub mirror: MirrorEdge,
}

/// Where a picture of a size goes: resized to `resize` first where it
/// states one, then placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fitted {
    pub resize: Option<(u32, u32)>,
    pub place: Place,
}

/// How a (resized) picture is placed in what the model reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Cut to the window `(left, top, width, height)` of it.
    Cut(u32, u32, u32, u32),
    /// Set at `(left, top)` of a `width` x `height` canvas, mirrored past
    /// its edges by the edge stated.
    Mirrored(u32, u32, u32, u32, MirrorEdge),
}

impl Layout {
    /// The layout the model's meta states (`reference`), its `multiple` by
    /// default `compression`, the latent's pixels a cell. One stated
    /// unreadably is refused by name.
    pub fn of(meta: Option<&Value>, compression: u32) -> std::result::Result<Layout, String> {
        let int =
            |at: Option<&Value>, key: &str| at.and_then(|m| m.get(key)).and_then(Value::as_u64);
        let alone = match meta.and_then(|m| m.get("alone")) {
            None => None,
            Some(stated) => {
                let need = |key: &str| {
                    int(Some(stated), key)
                        .filter(|&n| n > 0)
                        .ok_or_else(|| format!("`reference.alone` states no `{key}`: {stated}"))
                };
                let side = |key: &str| {
                    need(key).and_then(|n| {
                        u32::try_from(n).map_err(|_| format!("`reference.alone.{key}` is {n}"))
                    })
                };
                let (max_pixels, min_side, max_side) =
                    (need("max_pixels")?, side("min_side")?, side("max_side")?);
                let mirror = match stated.get("mirror").and_then(Value::as_str) {
                    Some("reflect") => MirrorEdge::Reflect,
                    Some("symmetric") => MirrorEdge::Symmetric,
                    _ => {
                        return Err(format!(
                            "`reference.alone.mirror` is \"reflect\" or \"symmetric\": {stated}"
                        ));
                    }
                };
                let alone = Alone {
                    max_pixels,
                    min_side,
                    max_side,
                    mirror,
                };
                if alone.min_side > alone.max_side {
                    return Err(format!("`reference.alone` holds no side: {stated}"));
                }
                Some(alone)
            }
        };
        let within = int(meta, "min_pixels").map(|min_pixels| Within {
            min_pixels,
            canvas_min_pixels: int(meta, "canvas_min_pixels").unwrap_or(min_pixels),
        });
        Ok(Layout {
            max_pixels: int(meta, "max_pixels").filter(|&n| n > 0),
            about: int(meta, "pixels").filter(|&n| n > 0),
            within,
            short_edge: (meta.and_then(|m| m.get("short_edge")))
                .map(ShortEdge::of)
                .transpose()?,
            multiple: int(meta, "multiple")
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .unwrap_or(compression.max(1)),
            alone,
        })
    }

    /// Where a `width` x `height` picture goes: past `max_pixels`, scaled by
    /// `sqrt(max_pixels / pixels)`, each side floored; then its centre cut to
    /// whole multiples. A side shorter than one multiple is refused. `within`
    /// its pixels, it is resized whole instead (`canvas`: it makes the edit's
    /// canvas); by its `short_edge`, scaled into it and cut from its corner.
    pub fn fit(
        &self,
        width: u32,
        height: u32,
        canvas: bool,
    ) -> std::result::Result<Fitted, String> {
        let pixels = u64::from(width) * u64::from(height);
        let whole = self.about.or(self.within.map(|within| {
            let least = if canvas {
                within.canvas_min_pixels
            } else {
                within.min_pixels
            };
            pixels.max(least).min(self.max_pixels.unwrap_or(u64::MAX))
        }));
        if let Some(to) = whole {
            let (w, h) = scaled(width, height, to as f64, self.multiple);
            return Ok(Fitted {
                resize: ((w, h) != (width, height)).then_some((w, h)),
                place: Place::Cut(0, 0, w, h),
            });
        }
        let resize = match self.short_edge {
            Some(edge) => {
                let to = edge.fit(width, height, self.multiple);
                (to != (width, height)).then_some(to)
            }
            None => self.max_pixels.filter(|&max| pixels > max).map(|max| {
                let scale = (max as f64 / pixels as f64).sqrt();
                let side = |v: u32| ((f64::from(v) * scale) as u32).max(1);
                (side(width), side(height))
            }),
        };
        let (w, h) = resize.unwrap_or((width, height));
        let m = self.multiple;
        let (cw, ch) = (w / m * m, h / m * m);
        if cw == 0 || ch == 0 {
            return Err(format!(
                "a picture of {width}x{height} is under the {m} pixels a side this model reads"
            ));
        }
        let (left, top) = match self.short_edge {
            Some(_) => (0, 0),
            None => ((w - cw) / 2, (h - ch) / 2),
        };
        Ok(Fitted {
            resize,
            place: Place::Cut(left, top, cw, ch),
        })
    }

    /// The side a square picture of `side` pixels is staged at: its own, or
    /// what it is resized to `within` the model's pixels or its short edge.
    #[must_use]
    pub fn staged(&self, side: u32, canvas: bool) -> u32 {
        let scaled = self.about.is_some() || self.within.is_some() || self.short_edge.is_some();
        match self.fit(side, side, canvas) {
            Ok(fitted) if scaled => fitted.resize.map_or(side, |(side, _)| side),
            _ => side,
        }
    }

    /// Where a lone `width` x `height` picture goes, as `alone` states:
    /// scaled by the least of 1, `sqrt(max_pixels / pixels)` and
    /// `max_side / longer side`, its sides rounded (half to even); the
    /// canvas each side rounded up to the multiple and held to the sides;
    /// while the canvas passes `max_pixels` the scale shrinks by 0.5%. The
    /// picture is set at the canvas's centre (its offsets floored), mirrored
    /// past its edges: about the edge, not its pixel, where its shorter side
    /// is no longer than a multiple (a reflection past a side's length
    /// reads it twice).
    pub fn fit_alone(&self, alone: &Alone, width: u32, height: u32) -> Fitted {
        let (w, h) = (f64::from(width), f64::from(height));
        let mut scale = 1f64
            .min((alone.max_pixels as f64 / (w * h)).sqrt())
            .min(f64::from(alone.max_side) / w.max(h));
        let m = self.multiple;
        loop {
            let side = |v: f64| ((v * scale).round_ties_even() as u32).max(1);
            let fit = (side(w), side(h));
            let canvas = |v: u32| v.next_multiple_of(m).clamp(alone.min_side, alone.max_side);
            let (cw, ch) = (canvas(fit.0), canvas(fit.1));
            if u64::from(cw) * u64::from(ch) <= alone.max_pixels {
                let mirror = if fit.0.min(fit.1) > m {
                    alone.mirror
                } else {
                    MirrorEdge::Symmetric
                };
                let left = cw.saturating_sub(fit.0) / 2;
                let top = ch.saturating_sub(fit.1) / 2;
                return Fitted {
                    resize: (fit != (width, height)).then_some(fit),
                    place: Place::Mirrored(left, top, cw, ch, mirror),
                };
            }
            scale *= 0.995;
        }
    }
}

/// The pictures an edit reads, laid out, and for a lone picture set on a
/// canvas, its window `(left, top, width, height)` of the canvas; and, for a
/// model whose text encoder reads them, each as it does.
#[derive(Default)]
pub struct Pictures {
    pub frames: Vec<Frames>,
    pub window: Option<(u32, u32, u32, u32)>,
    pub seen: Option<Sights>,
    /// The one whose size an edit naming none is drawn at: the first, or the
    /// last where the model states it (`canvas` `"last"`).
    pub canvas: usize,
}

/// An edit's pictures as the model's text encoder reads them, in order, and
/// how its release writes them.
pub struct Sights {
    pub stills: Vec<Image>,
    pub written: &'static Seen,
}

impl Sights {
    /// `prompt` in `template`, the pictures before it as the release writes
    /// them, and the row each one's run starts at.
    pub fn tokens(
        &self,
        template: &PromptTemplate,
        prompt: &str,
        encode: impl Fn(&[(Mark, &str)]) -> std::result::Result<Vec<u32>, String>,
    ) -> std::result::Result<Encoded, String> {
        let written = self.written;
        let one = |text: &str| match encode(&[(Mark::Control, text)])?[..] {
            [id] => Ok(id),
            _ => Err(format!(
                "this model's tokenizer spells `{text}` as no one token"
            )),
        };
        let (open, pad, close) = (one(written.open)?, one(written.pad)?, one(written.close)?);
        let mut pieces = Pieces::new();
        template.write(&mut pieces, &written.prompt(prompt), |pieces| {
            for (i, still) in self.stills.iter().enumerate() {
                if i > 0 {
                    pieces.control(written.between);
                }
                pieces
                    .control(&written.label.replace("{}", &(i + 1).to_string()))
                    .span(Span::new(&[open], pad, still.token_count(), &[close]));
            }
        });
        pieces.try_encode(encode)
    }
}

/// The noise the model reads a reference's latent with (`reference.noise`),
/// as a flow mixes it: `(1 - noise)` of the latent and `noise` of noise.
pub fn noise() -> std::result::Result<Option<f32>, String> {
    Ok(inferlet::model::meta_value()?
        .pointer("/reference/noise")
        .and_then(Value::as_f64)
        .map(|noise| noise as f32)
        .filter(|&noise| noise > 0.0))
}

/// The model's `reference` lane of `denoise`, refused by name where it
/// states none: before any picture is fetched or decoded.
pub fn lane_of_model() -> std::result::Result<model::LaneDecl, ApiError> {
    let stated = model::switch("stream").is_some_and(|s| s.values.iter().any(|v| v == STREAM));
    let decl = stated.then(|| lane("denoise", STREAM).ok()).flatten();
    let inputs: Option<Vec<&str>> =
        (decl.as_ref()).map(|d| d.inputs.iter().map(|i| i.name.as_str()).collect());
    let meta = inferlet::model::meta_value().map_err(ApiError::openai_server)?;
    let asked = (meta.pointer("/reference/argument")).and_then(Value::as_str);
    if let Some(why) = refusal_of(inputs.as_deref(), asked) {
        return Err(ApiError::openai(why, Some("image")));
    }
    decl.ok_or_else(|| ApiError::openai_server("a reference lane its refusal let through"))
}

/// Why a model refuses a picture to edit, if it does: it states no
/// `reference` stream (`inputs`, its lane's inputs) or one binding no
/// `latents`; `asked`, the program's argument that gives it one
/// (`reference.argument`), where its model edits only so.
fn refusal_of(inputs: Option<&[&str]>, asked: Option<&str>) -> Option<String> {
    match (inputs, asked) {
        (Some(inputs), _) if inputs.contains(&"latents") => None,
        (_, Some(argument)) => Some(format!(
            "this deployment edits no pictures: its model does where it is imported and served \
             with its argument `{argument}` (`[model] args`)"
        )),
        _ => Some(format!(
            "this model reads no reference pictures: its `denoise` states no `{STREAM}` stream"
        )),
    }
}

/// What an edit is answered with where the model's text encoder reads its
/// pictures and the deployment holds no tower to read them by.
const TOWERLESS: &str = "this deployment edits no pictures: it serves the model without the \
                         vision tower its text encoder reads them by. Its artifact was imported \
                         without the tower (import the release again), or its `parts` leave \
                         `vision` out";

/// The request's pictures, decoded (a clip's first frame) and laid out as
/// the model reads them; `body` is the request's, which a form's files are
/// slices of.
pub async fn pictures(
    req: &ImageRequest,
    body: &inferlet::serve::Blob,
) -> std::result::Result<Pictures, Failed> {
    let space = model::latent()?.ok_or("this model states no latent space")?;
    let meta = inferlet::model::meta_value()?;
    let stated = meta.get(STREAM);
    let layout = Layout::of(stated, space.spatial_compression)?;
    let int = |at: &str| stated.and_then(|m| m.pointer(at)).and_then(Value::as_u64);
    if let Some(most) = int("/most").filter(|&most| req.references.len() as u64 > most) {
        let sent = req.references.len();
        return Err(ApiError::openai(
            format!(
                "this model edits at most {most} {} a request; {sent} were sent",
                if most == 1 { "picture" } else { "pictures" }
            ),
            Some("image"),
        )
        .into());
    }
    // The size its text encoder reads each picture at, its sides' multiple
    // and how its format writes them, where it reads them.
    let edge = (stated.and_then(|m| m.pointer("/text/short_edge")))
        .map(ShortEdge::of)
        .transpose()?;
    let read_at = (edge.map(SeenAt::ShortEdge)).or(int("/text/pixels").map(SeenAt::Pixels));
    let sight = match read_at {
        None => None,
        Some(read_at) => {
            let multiple = int("/text/multiple").and_then(|n| u32::try_from(n).ok());
            let written = seen(&meta).ok_or(
                "this model's text encoder reads an edit's pictures, and its `format` does not \
                 say how they are written",
            )?;
            Some((read_at, multiple.filter(|&n| n > 0).unwrap_or(1), written))
        }
    };
    let refused =
        |i: usize, why: String| ApiError::openai(format!("image {i}: {why}"), Some("image"));
    let alone = layout.alone.filter(|_| req.references.len() == 1);
    let mut out = Pictures {
        frames: Vec::with_capacity(req.references.len()),
        window: None,
        canvas: match stated.and_then(|m| m.get("canvas")).and_then(Value::as_str) {
            Some("last") => req.references.len().saturating_sub(1),
            _ => 0,
        },
        seen: sight.map(|(.., written)| Sights {
            stills: Vec::with_capacity(req.references.len()),
            written,
        }),
    };
    for (i, reference) in req.references.iter().enumerate() {
        let mut frames = picture(i, reference, body).await?;
        if let (Some((read_at, multiple, _)), Some(sights)) = (sight, &mut out.seen) {
            let (w, h) = (frames.width(), frames.height());
            let at = match read_at {
                SeenAt::Pixels(pixels) => seen_at(w, h, pixels, multiple),
                SeenAt::ShortEdge(edge) => edge.fit(w, h, multiple),
            };
            let sized = if at == (w, h) {
                Ok(frames.over((255, 255, 255)))
            } else {
                (frames.resize(at.0, at.1, Filter::Lanczos)).map(|f| f.over((255, 255, 255)))
            };
            // (a picture that shows through is seen over white)
            let still = sized.and_then(|sized| Image::from_frames(&sized));
            sights.stills.push(still.map_err(|e| {
                if e.contains("NoVisionFrontEnd") {
                    ApiError::openai(TOWERLESS, Some("image"))
                } else {
                    refused(i, e)
                }
            })?);
        }
        let fitted = match &alone {
            Some(alone) => layout.fit_alone(alone, frames.width(), frames.height()),
            None => layout
                .fit(frames.width(), frames.height(), i == 0 && !req.sized)
                .map_err(|why| refused(i, why))?,
        };
        if let Some((w, h)) = fitted.resize {
            frames = frames
                .resize(w, h, Filter::Lanczos)
                .map_err(|e| refused(i, e))?;
        }
        let (w, h) = (frames.width(), frames.height());
        match fitted.place {
            Place::Cut(_, _, cw, ch) if (cw, ch) == (w, h) => {}
            Place::Cut(left, top, cw, ch) => {
                frames = frames
                    .crop(left as i32, top as i32, cw, ch, (0, 0, 0))
                    .map_err(|e| refused(i, e))?;
            }
            Place::Mirrored(_, _, cw, ch, _) if (cw, ch) == (w, h) => {}
            Place::Mirrored(left, top, cw, ch, edge) => {
                frames = frames
                    .mirror(left, top, cw, ch, edge)
                    .map_err(|e| refused(i, e))?;
                out.window = Some((left, top, w, h));
            }
        }
        out.frames.push(frames);
    }
    Ok(out)
}

/// The request's `i`th picture, `reference`, decoded: a clip's first
/// frame. `body` is the request's, which a form's files are slices of.
pub async fn picture(
    i: usize,
    reference: &Reference,
    body: &inferlet::serve::Blob,
) -> std::result::Result<Frames, ApiError> {
    let refused = |why: String| ApiError::openai(format!("image {i}: {why}"), Some("image"));
    let read = lane("vae.encode", "latents").is_ok_and(|vae| colours(&vae) > 3);
    decoded(reference, body, read).await.map_err(refused)
}

/// `reference` decoded, a clip's first frame, its alpha with it where `alpha`.
pub async fn decoded(
    reference: &Reference,
    body: &inferlet::serve::Blob,
    alpha: bool,
) -> std::result::Result<Frames, String> {
    let blob = fetched(reference, body).await?;
    let frames = if alpha {
        Frames::decode_rgba(&blob)?
    } else {
        Frames::decode(&blob)?
    };
    if frames.count() > 1 {
        return frames.frame(0);
    }
    Ok(frames)
}

/// The bytes `reference` names.
pub async fn fetched(
    reference: &Reference,
    body: &inferlet::serve::Blob,
) -> std::result::Result<inferlet::frames::Blob, String> {
    Ok(match reference {
        Reference::Part(part) => part.blob(body).map_err(|e| e.0)?,
        Reference::Picture(Picture::Bytes(bytes)) => inferlet::frames::Blob::from_bytes(bytes, ""),
        Reference::Picture(Picture::Remote(url)) => {
            let bytes = compat::fetch::get(url).await?;
            inferlet::frames::Blob::from_bytes(&bytes, "")
        }
    })
}

/// What one fire of the model's encode (`vae`) seats of a picture's pixels
/// (its program's `pixels` input's most), and the tiling its meta states
/// past it, in latents of `sc` pixels.
pub fn encode_seat(
    vae: &model::LaneDecl,
    sc: u32,
) -> std::result::Result<(Option<u32>, Option<tile::Tiling>), Failed> {
    let one_fire = (vae.inputs.iter())
        .filter(|i| i.name == "pixels")
        .find_map(|i| i.rows.and_then(model::RowCount::most));
    let tiling = tile::Tiling::encoding(&inferlet::model::meta_value()?, sc)?;
    Ok((one_fire, tiling))
}

/// Why an encode seating `seat` pixels a fire reads a picture of `pixels`
/// neither whole nor a tile (`tiling`, `sc` pixels a latent) a fire; `None`
/// where it reads it either way, or nothing bounds it.
pub fn unseated(
    seat: Option<u32>,
    tiling: Option<tile::Tiling>,
    sc: u32,
    pixels: u32,
) -> Option<String> {
    let (tiling, most) = tiling.zip(seat)?;
    (!tiling.seats(most, pixels, sc * sc)).then(|| {
        format!(
            "this deployment seats {most} pixels an encode, less than a tile of {}",
            tiling.latents() * sc * sc
        )
    })
}

/// The refusal of the request's `i`th picture (as laid out), where this
/// deployment's encode reads it neither whole nor a tile a fire: no size
/// would, more memory would. Asked before anything is encoded or denoised.
pub fn refusal(i: usize, picture: &Frames) -> std::result::Result<Option<ApiError>, Failed> {
    let space = model::latent()?.ok_or("this model states no latent space")?;
    let sc = space.spatial_compression.max(1);
    let (one_fire, tiling) = encode_seat(&lane("vae.encode", "latents")?, sc)?;
    let (width, height) = (picture.width(), picture.height());
    Ok(unseated(one_fire, tiling, sc, width * height).map(|why| {
        video::invalid(
            format!(
                "image {i}: this deployment encodes no reference picture of {width}x{height} \
                 ({why}); {MORE_MEMORY}"
            ),
            "image",
        )
    }))
}

/// A picture's latent, `[1, h, w, channels]`, filled by a `vae.encode`
/// pass on `pipe`; past what one fire of it seats, where the model's meta
/// states its release's tiled encode (`latent.encode_tile`), a tile a fire
/// ([`tile`]).
pub async fn encode(pipe: &Pipeline, picture: &Frames) -> std::result::Result<Channel, Failed> {
    let (width, height) = (picture.width(), picture.height());
    let wide = colours(&lane("vae.encode", "latents")?);
    let all = Channel::seeded([1, height * width * wide], dtype::f32);
    all.set_frames(picture)?;
    encode_pixels(pipe, all, [height, width]).await
}

/// [`encode`] of a picture's pixels, `all` (`[1, height * width * colours]`, in
/// the model's own range, [-1, 1]).
pub async fn encode_pixels(
    pipe: &Pipeline,
    all: Channel,
    [height, width]: [u32; 2],
) -> std::result::Result<Channel, Failed> {
    let space = model::latent()?.ok_or("this model states no latent space")?;
    let (sc, c) = (space.spatial_compression.max(1), space.channels);
    let (lh, lw) = (height / sc, width / sc);
    let vae = lane("vae.encode", "latents")?;
    let (one_fire, tiling) = encode_seat(&vae, sc)?;
    if let Some(refused) = unseated(one_fire, tiling, sc, width * height) {
        return Err(refused.into());
    }
    if let Some(tiling) = tiling
        && (tiling.always || one_fire.is_some_and(|most| height * width > most))
    {
        // Its tile is the largest one fire seats, the release's at least.
        let tiling = one_fire.map_or(tiling, |most| tiling.seated(most / (sc * sc), lh, lw));
        return encode_tiled(pipe, &tiling, all, [height, width], [sc, c], &vae).await;
    }
    let pass = ForwardPass::new();
    on(&pass, 0, "vae.encode", "latents")?;
    let ws = WorkingSet::new();
    if vae.state {
        pass.state(&[&ws], StateGeometry::default())?;
    }
    let wide = colours(&vae);
    let pixels = Channel::new([1, height, width, wide], dtype::f32).queued();
    pass.input(0, "pixels", &pixels)?;
    pass.prologue(move || {
        pixels.put(reshape(all.read(), [1, height, width, wide]));
    });
    let latent = Channel::new([1, lh, lw, c], dtype::f32).queued();
    pass.epilogue(move || {
        pixels.take();
        latent.put(reshape(
            intrinsics::output_rows(0, "pixels", lh * lw),
            [1, lh, lw, c],
        ));
    });
    pass.submit(pipe)?;
    Ok(latent)
}

/// The colours the model's encode (`vae`) reads of a pixel: RGB's three, or
/// an alpha after them.
pub fn colours(vae: &model::LaneDecl) -> u32 {
    (vae.inputs.iter().find(|i| i.name == "pixels")).map_or(3, |i| i.width.max(3))
}

/// `encode` a tile a fire: each tile's pixels encoded alone, its latents
/// read back, blended into the tile above it and the one left of it, and
/// cropped to its stride, as the release's `tiled_encode` does.
async fn encode_tiled(
    pipe: &Pipeline,
    tiling: &tile::Tiling,
    all: Channel,
    [height, width]: [u32; 2],
    [sc, c]: [u32; 2],
    vae: &model::LaneDecl,
) -> std::result::Result<Channel, Failed> {
    let (lh, lw) = (height / sc, width / sc);
    let wide = colours(vae);
    let mut latent = tile::Pixels {
        frames: 1,
        height: lh as usize,
        width: lw as usize,
        colours: c as usize,
        values: vec![0.0; (lh * lw * c) as usize],
    };
    let mut above: Option<Vec<tile::Pixels>> = None;
    for row in tiling.tiles(lh, lw) {
        let mut encoded = Vec::with_capacity(row.len());
        for t in &row {
            let ws = WorkingSet::new();
            let pass = ForwardPass::new();
            on(&pass, 0, "vae.encode", "latents")?;
            if vae.state {
                pass.state(&[&ws], StateGeometry::default())?;
            }
            let (ph, pw) = (t.height * sc, t.width * sc);
            let (top, left) = (t.top * sc, t.left * sc);
            // The tile's pixels, by index: a seed the prologue reads.
            let cells = Channel::from(
                (top..top + ph)
                    .flat_map(|y| (left..left + pw).map(move |x| y * width + x))
                    .collect::<Vec<u32>>(),
            );
            let pixels = Channel::new([1, ph, pw, wide], dtype::f32).queued();
            pass.input(0, "pixels", &pixels)?;
            pass.prologue(move || {
                let tile = gather(reshape(all.read(), [height * width, wide]), cells.read());
                pixels.put(reshape(tile, [1, ph, pw, wide]));
            });
            let rows = t.height * t.width;
            let out = Channel::new([rows, c], dtype::f32);
            pass.epilogue(move || {
                pixels.take();
                out.put(intrinsics::output_rows(0, "pixels", rows));
            });
            pass.submit(pipe)?;
            encoded.push(tile::Pixels {
                frames: 1,
                height: t.height as usize,
                width: t.width as usize,
                colours: c as usize,
                values: out.take_host::<Vec<f32>>().await?,
            });
            out.release();
            cells.release();
        }
        above = Some(tile::blend_row(
            tiling,
            &row,
            above.as_deref(),
            encoded,
            &mut latent,
        ));
    }
    all.release();
    Ok(Channel::from_shaped([1, lh, lw, c], latent.values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_whose_reference_stream_binds_no_latents_reads_no_picture() {
        assert_eq!(refusal_of(Some(&["latents", "reference"]), None), None);
        for inputs in [Some(&["reference"][..]), None] {
            let why = refusal_of(inputs, None).expect("refused");
            assert!(why.contains("reads no reference pictures"), "{why}");
        }
    }

    #[test]
    fn a_picture_is_shrunk_under_the_stated_pixels_and_its_centre_cut_to_the_multiple() {
        let layout = Layout::of(
            Some(&serde_json::json!({"max_pixels": 1048576, "multiple": 16})),
            8,
        )
        .unwrap();
        // Under the pixels: cut alone, its centre kept.
        assert_eq!(
            layout.fit(1000, 750, true),
            Ok(Fitted {
                resize: None,
                place: Place::Cut(4, 7, 992, 736)
            })
        );
        // Over: scaled by sqrt(1048576 / 3000000), each side floored.
        assert_eq!(
            layout.fit(2000, 1500, true),
            Ok(Fitted {
                resize: Some((1182, 886)),
                place: Place::Cut(7, 3, 1168, 880)
            })
        );
        assert_eq!(
            layout.fit(512, 512, true).unwrap().place,
            Place::Cut(0, 0, 512, 512)
        );
        assert!(layout.fit(10, 512, true).unwrap_err().contains("16"));
        // Stating nothing: the latent's cell, no limit.
        let plain = Layout::of(None, 8).unwrap();
        assert_eq!(
            plain,
            Layout {
                max_pixels: None,
                multiple: 8,
                about: None,
                within: None,
                short_edge: None,
                alone: None,
            }
        );
        assert_eq!(plain.fit(4100, 3, true).ok(), None);
        assert_eq!(
            plain.fit(4100, 9, true).unwrap().place,
            Place::Cut(2, 0, 4096, 8)
        );
    }

    #[test]
    fn a_picture_is_resized_whole_within_the_stated_pixels() {
        let stated = serde_json::json!({
            "min_pixels": 1048576, "max_pixels": 8388608, "canvas_min_pixels": 4194304,
            "multiple": 32,
        });
        let layout = Layout::of(Some(&stated), 16).unwrap();
        // (diffusers' `_size_in_area_range` and `_size_at_area` of each)
        for (size, canvas, fit) in [
            ((658, 438), false, (1248, 832)),
            ((658, 438), true, (2496, 1664)),
            ((1024, 1024), false, (1024, 1024)),
            ((6000, 4000), true, (3552, 2368)),
        ] {
            let place = layout.fit(size.0, size.1, canvas).unwrap().place;
            assert_eq!(place, Place::Cut(0, 0, fit.0, fit.1), "{size:?}");
        }
        assert_eq!(
            [(64, false), (64, true), (1600, false)]
                .map(|(side, canvas)| layout.staged(side, canvas)),
            [1024, 2048, 1600]
        );
        assert_eq!(seen_at(658, 438, 1_000_000, 32), (1216, 800));
        assert_eq!(seen_at(1024, 1024, 1_000_000, 32), (1024, 1024));
    }

    #[test]
    fn a_picture_is_scaled_by_its_short_edge_and_cut_from_its_corner() {
        let stated = serde_json::json!({
            "short_edge": {"min": 1024, "max": 2048}, "multiple": 32,
        });
        let layout = Layout::of(Some(&stated), 16).unwrap();
        // (diffusers' `bound_short_edge` of each, then whole patches)
        for (size, resize, cut) in [
            ((1100, 1500), None, (1088, 1472)),
            ((658, 438), Some((1536, 1024)), (1536, 1024)),
            ((6000, 4000), Some((3072, 2048)), (3072, 2048)),
        ] {
            let fitted = layout.fit(size.0, size.1, true).unwrap();
            assert_eq!(fitted.resize, resize, "{size:?}");
            assert_eq!(fitted.place, Place::Cut(0, 0, cut.0, cut.1), "{size:?}");
        }
        assert_eq!(
            [64, 1600, 9000].map(|s| layout.staged(s, false)),
            [1024, 1600, 2048]
        );
    }

    #[test]
    fn a_lone_picture_is_set_mirrored_on_the_canvas_of_its_sides_rounded_up() {
        let stated = serde_json::json!({
            "max_pixels": 1048576,
            "multiple": 16,
            "alone": {"max_pixels": 4194304, "min_side": 64, "max_side": 4096, "mirror": "reflect"},
        });
        let layout = Layout::of(Some(&stated), 8).unwrap();
        let alone = layout.alone.unwrap();
        // Under the pixels: kept, set centred on the canvas a multiple holds.
        assert_eq!(
            layout.fit_alone(&alone, 1000, 750),
            Fitted {
                resize: None,
                place: Place::Mirrored(4, 1, 1008, 752, MirrorEdge::Reflect)
            }
        );
        assert_eq!(
            layout.fit_alone(&alone, 512, 640).place,
            Place::Mirrored(0, 0, 512, 640, MirrorEdge::Reflect)
        );
        // Over: scaled under the canvas's pixels, sides rounded half to even
        // (sqrt(4194304 / 9000000) is 2048 / 3000: 2048 a side).
        assert_eq!(
            layout.fit_alone(&alone, 3000, 3000),
            Fitted {
                resize: Some((2048, 2048)),
                place: Place::Mirrored(0, 0, 2048, 2048, MirrorEdge::Reflect)
            }
        );
        // A canvas held to its least side; a side no longer than a multiple
        // is mirrored about its edge.
        assert_eq!(
            layout.fit_alone(&alone, 10, 100).place,
            Place::Mirrored(27, 6, 64, 112, MirrorEdge::Symmetric)
        );
        for (alone, named) in [
            (serde_json::json!({"max_pixels": 1}), "`min_side`"),
            (
                serde_json::json!({"max_pixels": 1, "min_side": 1, "max_side": 1, "mirror": "wrap"}),
                "`reference.alone.mirror`",
            ),
        ] {
            let why = Layout::of(Some(&serde_json::json!({ "alone": alone })), 8).unwrap_err();
            assert!(why.contains(named), "{alone}: {why}");
        }
    }
}
