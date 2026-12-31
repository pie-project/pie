//! `/v1/videos/generations`: a prompt in, a clip out, over a model whose
//! latent is a clip (its meta's `latent` compresses time:
//! `temporal_compression` frames a latent frame after its `first_frames`).
//!
//! The request (JSON): `prompt`; `negative_prompt` (by default its
//! release's own, `sampling.negative_prompt`, else the empty one, under
//! guidance); `frames`, the clip's length, snapped up to the
//! latent's frame grid ([`FrameGrid`]: `first_frames`, then whole periods of
//! `frame_period`, by default `temporal_compression`; by default four latent
//! frames' worth); `width` and `height`, or `size` (`WIDTHxHEIGHT`), each
//! rounded down to the latent's grid (by default 832x480), a clip past what
//! the decode states it makes at once (`decode_frames` latent frames, where
//! it is not read in chunks; `decode_pixels` a side) refused
//! ([`within_decode`]); `fps`, what the
//! clip is played at (by default the latent's `fps`, else 24); `steps` and
//! `guidance` (by default the model's `sampling`); `seed` (0);
//! `first_frame` and `last_frame`, each `{"image_url": ...}` as an edit's
//! `images` are, the frames the clip starts from and ends on ([`ends`]), a
//! clip naming no size then taking the first's shape, or the picture its
//! denoiser reads beside every latent ([`opening`]); `video`
//! (`{"video_url": ...}`, an mp4, a `y4m` or an animated GIF, as a chat takes one) and `strength`, the clip
//! it is drawn over and how much of it anew ([`crate::start`]), its size,
//! length and rate the clip's where the request names none; and
//! `response_format`: `mp4` (the default: H.264 by the card's encoder, else
//! AV1 in software), `y4m`, or `png`, every frame a base64 PNG as
//! `/v1/images/generations` replies.
//!
//! The `denoise` reading is fired over every stream it states that binds
//! inputs, a lane each, the lanes of the prompt (and of its negative, under
//! guidance) a group. A lane that reads a latent of its own is a sample,
//! denoised beside the others from noise of its own ([`sample_of`]): a
//! stream reading `latents` of voxels is the clip's latent, `[frames, h, w,
//! channels]`; one reading rows (as `latents`, or as its stream's name with
//! a `<stream>.velocity` of its own: a joint model's audio) is a latent of
//! the rows the clip's duration takes at the model's `fps`: its rows a second
//! a channel (`latent.stream_rates`) times its channels
//! (`latent.stream_channels`, by default one) ([`stream_rows`]). A stream
//! that conditions on a value of its own name that the request makes
//! nothing of (reference frames, to a clip asked of a prompt alone) is left
//! out ([`left_out`]). Each lane binds its other inputs by name:
//! `timestep` its sample's own (on the stream's own grid where the
//! `schedule` reading reads out `<stream>.sigmas`, else the model's),
//! `guidance`, and what the prompt makes (`context`). Each sample steps by
//! its own lane's velocity, under the same guidance, in the one denoise
//! loop ([`crate::sampler`]) with the solver the release states.
//! The `vae.decode` reading of the clip's stream turns it into pixels: one
//! latent frame a pass, its state carried from pass to pass, where its lane
//! declares state (a causal VAE), else the whole clip in one pass
//! ([`decode_passes`]), of at least the latent frames the model states
//! (`latent.decode_frames`), or so many past the clip's own
//! (`latent.decode_repeats`), its last frame repeated to them. A decoder
//! that appends rows of its own (`latent.decode_streams`, a stream's name
//! to its row count) is handed each stream's ids `0..n` in a lane of that
//! stream, grouped with the clip's ([`decode_streams`]); `pixels` is read
//! from the clip's lane. A frame wider than one fire of the decode seats
//! is decoded a tile at a time, every pass of the clip a tile, where the
//! driver's `args` state its release's tiling ([`crate::tile`]). A clip its
//! release decodes a run of latent frames at a time, frame-wise
//! (`args.runs`) or in chunks (`args.chunks`),
//! is decoded in its runs, stitched as the release stitches them. A sample
//! beside the clip that the meta names the clip's sound (`latent.sound`,
//! [`SoundDecode`]) is decoded by the reading it names into the clip's
//! sound track, its tracks (the stream's channels) each a frame's row
//! ([`by_frame`]), which an `mp4` reply carries (a `y4m` or `png` reply has
//! no track for it); any other sample beside the clip is denoised and not
//! decoded.

use compat::{ApiError, images, numbers};
use inferlet::frames::{Encodes, Frames, ImageFormat, Pcm};
use inferlet::lane::Lane;
use inferlet::latent::prelude::*;
use inferlet::model::InputAxis;
use serde_json::{Map, Value};

pub use crate::sampler::{Sample, Shape};
use crate::{
    Failed, MORE_MEMORY, SizeStep, ends, lane, most_below, on, opening, sampler, sampling, start,
    tile,
};

/// The size a request that names none gets: Wan's and LTX's 480p.
pub const DEFAULT_SIZE: (u32, u32) = (832, 480);
/// The latent frames past the first a request that names no `frames` gets.
pub const DEFAULT_LATENT_FRAMES: u32 = 4;
/// What a clip is played at where neither the request nor the model says.
pub const DEFAULT_FPS: f32 = 24.0;

/// Whether `args` cut the decode of a lane that draws from noise, which reads
/// its clip whole.
fn noised_in_parts(vae: &model::LaneDecl, args: &Value) -> bool {
    let parts = ["decode", "runs", "chunks"];
    vae.inputs.iter().any(|i| i.name == "noise") && parts.iter().any(|key| args.get(key).is_some())
}

/// The stream of a request's seed its decoder's noise is drawn by, past those
/// its samples are ([`sampler`]: one a stream).
const DECODE_NOISE: u32 = 1 << 16;

/// How the clip is sent back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reply {
    Mp4,
    Y4m,
    /// Each frame a PNG, as `/v1/images/generations` replies.
    Png,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VideoRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub frames: Option<u32>,
    pub width: u32,
    pub height: u32,
    /// Whether the request names its size (`size`, `width` or `height`).
    pub sized: bool,
    pub fps: Option<f32>,
    pub steps: Option<u32>,
    pub guidance: Option<f32>,
    pub seed: u32,
    /// Whether the request names its `seed`.
    pub seeded: bool,
    pub reply: Reply,
    /// The frames it is asked to start from and to end on.
    pub first_frame: Option<images::Reference>,
    pub last_frame: Option<images::Reference>,
    /// The clip it is drawn over, and how much of it anew ([`start`](crate::start)).
    pub video: Option<images::Reference>,
    pub strength: Option<f64>,
}

/// A 400 naming `param` as the request's to fix.
pub(crate) fn invalid(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::openai(message, Some(param))
}

fn uint(body: &Map<String, Value>, key: &str) -> std::result::Result<Option<u32>, ApiError> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| invalid(format!("`{key}` must be a non-negative integer"), key)),
    }
}

pub fn parse(body: &Value) -> std::result::Result<VideoRequest, ApiError> {
    let Some(body) = body.as_object() else {
        return Err(ApiError::openai("the body must be a JSON object", None));
    };
    let text = |key: &str| match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(invalid(format!("`{key}` must be a string"), key)),
    };
    let prompt = text("prompt")?
        .filter(|p| !p.is_empty())
        .ok_or_else(|| invalid("`prompt` is required", "prompt"))?;
    crate::one_asked(uint(body, "n")?, "a clip")?;
    let sized = ["size", "width", "height"]
        .iter()
        .any(|key| !matches!(body.get(*key), None | Some(Value::Null)));
    let (mut width, mut height) = match text("size")? {
        None => DEFAULT_SIZE,
        Some(size) => size
            .split_once('x')
            .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
            .filter(|&(w, h): &(u32, u32)| w > 0 && h > 0)
            .ok_or_else(|| invalid(format!("`size` is `WIDTHxHEIGHT`, not `{size}`"), "size"))?,
    };
    width = uint(body, "width")?.unwrap_or(width);
    height = uint(body, "height")?.unwrap_or(height);
    if width == 0 || height == 0 {
        return Err(invalid("`width` and `height` must be more than 0", "size"));
    }
    let fps = numbers::read(body, "fps", &(0.0..=numbers::LARGEST))?;
    if fps.is_some_and(|fps| fps <= 0.0) {
        return Err(invalid("`fps` must be more than 0", "fps"));
    }
    let reply = match text("response_format")?.as_deref() {
        None | Some("mp4") => Reply::Mp4,
        Some("y4m") => Reply::Y4m,
        Some("png" | "b64_json") => Reply::Png,
        Some(other) => {
            return Err(invalid(
                format!("`response_format` is `mp4`, `y4m` or `png`, not `{other}`"),
                "response_format",
            ));
        }
    };
    let frame = |key: &str| match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(image) => images::named_picture(image, &format!("`{key}`"), key).map(Some),
    };
    Ok(VideoRequest {
        prompt,
        negative_prompt: text("negative_prompt")?,
        frames: uint(body, "frames")?,
        width,
        height,
        sized,
        fps,
        steps: uint(body, "steps")?,
        guidance: numbers::read(body, "guidance", &numbers::GUIDANCE)?,
        seed: uint(body, "seed")?.unwrap_or(0),
        seeded: images::names_seed(body),
        reply,
        first_frame: frame("first_frame")?,
        last_frame: frame("last_frame")?,
        video: match body.get("video") {
            None | Some(Value::Null) => None,
            Some(clip) => Some(images::named_clip(clip, "video_url", "video")?),
        },
        strength: images::strength(body)?,
    })
}

/// A clip's size: the request's where it names any of it, else its
/// release's the meta states (`sampling.size`), else the API's default.
fn clip_size(req: &VideoRequest, stated: crate::Sampling) -> (u32, u32) {
    match (req.sized, stated.size) {
        (false, Some(size)) => size,
        _ => (req.width, req.height),
    }
}

/// A clip's step count and guidance: the request's, else its release's
/// the meta states (`sampling`); no steps either names is a 400, guidance
/// neither names 1, unguided.
fn clip_sampling(
    req: &VideoRequest,
    stated: crate::Sampling,
) -> std::result::Result<(u32, f32), ApiError> {
    let steps = req
        .steps
        .or(stated.steps)
        .ok_or_else(images::steps_required)?;
    Ok((steps, req.guidance.or(stated.guidance).unwrap_or(1.0)))
}

/// Whether a clip runs its negative beside its prompt: where the model is
/// guided beside its unconditional (`cfg`) and its guidance, or an expert's,
/// is past 1, as a picture's is and as Wan's release guides
/// (diffusers v0.43.0 `pipelines/wan/pipeline_wan.py`:363-364); below 1 it
/// runs its prompt alone, as at 1. A model whose release samples unguided
/// refuses a guidance but 1.
fn clip_cfg(
    space: model::Guidance,
    guidance: f32,
    by_expert: &[f32],
) -> std::result::Result<bool, ApiError> {
    match space {
        model::Guidance::Embedded => Ok(false),
        model::Guidance::Cfg => Ok(guidance > 1.0 || by_expert.iter().any(|&g| g > 1.0)),
        model::Guidance::Unguided if guidance == 1.0 => Ok(false),
        model::Guidance::Unguided => Err(crate::unguided(guidance)),
    }
}

/// The latent cells of a clip of `lt` latent frames of `latents` (`size`
/// pixels a frame): a 400 on `size` past what a `u32` counts.
fn clip_cells(
    lt: u32,
    (lw, lh): (u32, u32),
    (width, height): (u32, u32),
) -> std::result::Result<u32, ApiError> {
    lt.checked_mul(lh)
        .and_then(|n| n.checked_mul(lw))
        .ok_or_else(|| {
            invalid(
                format!(
                    "a clip of {lt} latent frames at {width}x{height} is past what a latent \
                     counts; ask for a smaller `size` or fewer `frames`"
                ),
                "size",
            )
        })
}

/// How a clip's pixel frames map to its latent frames: its first
/// `first_frames` to `first_latents`, then each `frame_period` more to
/// `latent_period` more. A clip is `first_frames + k·frame_period` frames,
/// `first_latents + k·latent_period` latent frames, `k ≥ 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameGrid {
    pub first_frames: u32,
    pub first_latents: u32,
    pub frame_period: u32,
    pub latent_period: u32,
}

impl FrameGrid {
    /// The grid as the model's latent states it (`first_frames`,
    /// `first_latents`, `frame_period`, `latent_period`): by default a
    /// latent frame its first `first_frames`, then one each
    /// `temporal_compression` frames.
    #[must_use]
    pub fn of(latent: Option<&Value>, first_frames: u32, temporal_compression: u32) -> FrameGrid {
        let stated = |key: &str| {
            latent
                .and_then(|l| l.get(key))
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
        };
        FrameGrid {
            first_frames: first_frames.max(1),
            first_latents: stated("first_latents").unwrap_or(1),
            frame_period: stated("frame_period").unwrap_or(temporal_compression.max(1)),
            latent_period: stated("latent_period").unwrap_or(1),
        }
    }

    /// The clip's pixel frames and latent frames: `frames` where the request
    /// names it, snapped up to the grid, else [`DEFAULT_LATENT_FRAMES`]
    /// latent frames past the first's (in whole periods).
    pub fn clip(&self, frames: Option<u32>) -> std::result::Result<(u32, u32), ApiError> {
        let periods = match frames {
            Some(0) => {
                return Err(invalid(
                    String::from("a clip is at least one frame"),
                    "frames",
                ));
            }
            Some(frames) => frames
                .saturating_sub(self.first_frames)
                .div_ceil(self.frame_period),
            None => DEFAULT_LATENT_FRAMES.div_ceil(self.latent_period),
        };
        self.checked_at(periods).ok_or_else(|| {
            invalid(
                format!(
                    "a clip of {} frames is past what this model's frame grid counts; ask for \
                     fewer `frames`",
                    frames.unwrap_or(0)
                ),
                "frames",
            )
        })
    }

    /// The clip `periods` periods past the first frames: its pixel frames
    /// and latent frames, at most `u32::MAX` each (a clip [`Self::clip`]
    /// admits, and any shorter, counts exactly).
    #[must_use]
    pub fn at(&self, periods: u32) -> (u32, u32) {
        self.checked_at(periods).unwrap_or((u32::MAX, u32::MAX))
    }

    /// [`Self::at`], `None` past what a `u32` counts.
    fn checked_at(&self, periods: u32) -> Option<(u32, u32)> {
        let count = |first: u32, period: u32| periods.checked_mul(period)?.checked_add(first);
        Some((
            count(self.first_frames, self.frame_period)?,
            count(self.first_latents, self.latent_period)?,
        ))
    }

    /// The periods past the first frames of a clip of `latents` latent
    /// frames on this grid.
    #[must_use]
    pub fn periods(&self, latents: u32) -> u32 {
        latents.saturating_sub(self.first_latents) / self.latent_period.max(1)
    }

    /// A run of `latents` latent frames as one pass decodes it, as
    /// [`decode_passes`] decodes a whole clip: at least `least` latent
    /// frames in (its last repeated past the run), and the pixel frames of
    /// the run's own latents read out, the frames a longer pass decodes
    /// past them not.
    #[must_use]
    pub fn run_pass(&self, latents: u32, least: u32) -> (u32, u32) {
        (
            latents.max(least),
            self.first_frames + self.periods(latents) * self.frame_period,
        )
    }
}

/// The refusal of a clip `asked` periods long at `latents` (its width and
/// height in latents; `size` as asked, in pixels), where
/// `refusal` (a clip `k` periods long at a size: the loop's refusal of it,
/// `None` where it fits) refuses it: [`too_long`], of the most periods that
/// fit at this size, or, where not even the shortest clip does, of the
/// largest size in its shape the shortest fits at
/// ([`SizeStep::largest_in_shape`]). Off the grid, the sizes beside it on
/// the grid that are drawn at its length are named first
/// ([`SizeStep::on_grid`]).
fn clip_refusal(
    (grid, fps): (&FrameGrid, f32),
    (step, size, latents): (SizeStep, (u32, u32), (u32, u32)),
    asked: u32,
    default: bool,
    mut refusal: impl FnMut(u32, (u32, u32)) -> std::result::Result<Option<ApiError>, Failed>,
) -> std::result::Result<Option<ApiError>, Failed> {
    // Off the grid: the sizes beside it drawn at its length, else the one
    // short of it, judged in its place.
    let latents = match step.on_grid(size, latents, |at| Ok(refusal(asked, at)?.is_none()))? {
        Ok(at) => at,
        Err(refused) => return Ok(Some(refused)),
    };
    let Some(refused) = refusal(asked, latents)? else {
        return Ok(None);
    };
    let most = most_below(asked, |k| Ok(refusal(k, latents)?.is_none()))?;
    let largest = match most {
        Some(_) if !default => None,
        _ => step.largest_in_shape(latents, |at| refusal(if default { asked } else { 0 }, at))?,
    };
    Ok(Some(too_long(
        grid,
        size,
        (grid.at(asked).0, fps),
        default,
        most,
        largest.map(|at| step.named(at)),
        (step.smallest(latents), &refused),
    )))
}

/// The periods and the latents (width, height) a clip is drawn at, or its
/// refusal.
type Drawn = std::result::Result<(u32, (u32, u32)), ApiError>;

/// The periods and the latents a clip asked `asked` periods long at
/// `latents` (`size`, in pixels) is drawn at, or its refusal
/// ([`clip_refusal`]). What a request names is never changed: a clip naming
/// no length (`least`: the fewest periods it is cut to) is as much of
/// `asked` as fits at its size; one naming no size (not `sized`) that fits
/// so at no length is drawn at the largest size in its shape its shortest
/// (a named length: that) does, as a picture naming none is, but of a model
/// made for some sizes ([`crate::MadeFor`]), whose size is kept as a named
/// one's is.
fn drawn_at(
    (grid, fps): (&FrameGrid, f32),
    (step, size, latents): (SizeStep, (u32, u32), (u32, u32)),
    asked: u32,
    least: Option<u32>,
    sized: bool,
    mut refusal: impl FnMut(u32, (u32, u32)) -> std::result::Result<Option<ApiError>, Failed>,
) -> std::result::Result<Drawn, Failed> {
    let on_grid = latents.0 % step.grid == 0 && latents.1 % step.grid == 0;
    let periods = match least {
        None => asked,
        Some(least) if !on_grid => least,
        Some(least) => {
            most_drawn(asked, least, |k| Ok(refusal(k, latents)?.is_none()))?.unwrap_or(least)
        }
    };
    let at = (step, size, latents);
    let Some(refused) = clip_refusal((grid, fps), at, periods, least.is_some(), &mut refusal)?
    else {
        return Ok(Ok((periods, latents)));
    };
    let smaller = match sized || !on_grid {
        true => None,
        false => step.largest_in_shape(latents, |at| refusal(periods, at))?,
    };
    Ok(smaller.map(|at| (periods, at)).ok_or(refused))
}

/// The periods a clip naming no length is drawn at: its default's (`asked`)
/// where that `fits`, else the most that do; `None` where those are fewer
/// than its `least`.
fn most_drawn(
    asked: u32,
    least: u32,
    mut fits: impl FnMut(u32) -> std::result::Result<bool, Failed>,
) -> std::result::Result<Option<u32>, Failed> {
    if fits(asked)? {
        return Ok(Some(asked));
    }
    Ok(most_below(asked, fits)?.filter(|&most| most >= least))
}

/// The 400 for a clip of `frames` frames at `size` that no fire of this
/// deployment carries (`refused`, the loop's refusal of it): the most
/// frames that fit at this size, on `frames`, where `most` periods do; else,
/// on `size`, that no clip of this size fits, and the `largest` size in its
/// shape the shortest clip fits at, or, where not even the `smallest`
/// does, that no size would and more memory would. A clip naming no
/// `frames` (`default`: `frames` the shortest such a one is cut to) names
/// both: the `largest` size that length fits at, and what fits at its own.
fn too_long(
    grid: &FrameGrid,
    (width, height): (u32, u32),
    (frames, fps): (u32, f32),
    default: bool,
    most: Option<u32>,
    largest: Option<String>,
    (smallest, refused): (String, &ApiError),
) -> ApiError {
    let why = refused.message();
    let shortest = if default { frames } else { grid.at(0).0 };
    let fit = most.map(|periods| grid.at(periods).0);
    match (fit, largest) {
        (Some(fit), Some(largest)) => invalid(
            format!(
                "a clip naming no `frames` is {frames} frames at least, and this deployment \
                 draws at most {fit} at {width}x{height} and {fps} `fps`: ask for a `size` of \
                 at most {largest}, which it draws {frames} frames at, or for at most {fit} \
                 `frames`"
            ),
            "size",
        ),
        (Some(fit), None) => invalid(
            format!(
                "this deployment draws a clip of at most {fit} frames at {width}x{height} and \
                 {fps} `fps`; this one is {frames}: ask for at most {fit} `frames`"
            ),
            "frames",
        ),
        (None, Some(largest)) => invalid(
            format!(
                "no clip of {width}x{height} fits this deployment, not even its shortest, of \
                 {shortest} frames; it draws a clip of {shortest} frames at most {largest} in \
                 this shape: ask for a `size` of at most {largest}"
            ),
            "size",
        ),
        (None, None) => invalid(
            format!(
                "this deployment serves no clip of this model, not even {shortest} frames at \
                 {smallest} ({why}): {MORE_MEMORY}"
            ),
            "size",
        ),
    }
}

/// The streams of rows the decode appends, as the model's latent states
/// (`decode_streams`: a stream's name to its row count), in its order:
/// learned rows each block of its decoder updates, which the program
/// embeds by id.
pub fn stated_decode_streams() -> std::result::Result<Vec<(String, u32)>, String> {
    let meta = inferlet::model::meta_value()?;
    let Some(Value::Object(streams)) = meta.get("latent").and_then(|l| l.get("decode_streams"))
    else {
        return Ok(Vec::new());
    };
    Ok(streams
        .iter()
        .map(|(name, n)| {
            let n = n.as_u64().and_then(|n| u32::try_from(n).ok()).unwrap_or(0);
            (name.clone(), n)
        })
        .collect())
}

/// The lanes a decode pass adds beside the clip's, a stream's name and the
/// ids `0..n` it carries each, in the order `stated` names them: none for
/// a stream of no rows, and refused for one `vae.decode` does not declare.
pub fn decode_streams(
    stated: Vec<(String, u32)>,
    declared: impl Fn(&str) -> bool,
) -> std::result::Result<Vec<(String, u32)>, String> {
    let mut lanes = Vec::with_capacity(stated.len());
    for (name, n) in stated {
        if n == 0 {
            continue;
        }
        if !declared(&name) {
            return Err(format!(
                "this model's decode appends {n} rows of `{name}` (`latent.decode_streams`) \
                 and `vae.decode` declares no `{name}` stream to carry them"
            ));
        }
        lanes.push((name, n));
    }
    Ok(lanes)
}

/// A count the model's latent states under `key` (`None` where it states
/// none).
fn stated_count(key: &str) -> std::result::Result<Option<u32>, String> {
    let meta = inferlet::model::meta_value()?;
    Ok(meta
        .get("latent")
        .and_then(|l| l.get(key))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok()))
}

/// Refuses a clip of `latents` latent frames, `width` x `height`, that the
/// model's decode is not stated to make as one: more latent frames than it
/// decodes at once (`decode_frames`), or a side past its `decode_pixels`.
/// Neither stated, no limit.
pub fn within_decode(
    latents: u32,
    width: u32,
    height: u32,
    decode_frames: Option<u32>,
    decode_pixels: Option<u32>,
) -> std::result::Result<(), ApiError> {
    if let Some(most) = decode_frames.filter(|&most| latents > most) {
        return Err(invalid(
            format!(
                "this model decodes a clip of at most {most} latent frames at once \
                 (`latent.decode_frames`); this one is {latents}"
            ),
            "frames",
        ));
    }
    if let Some(most) = decode_pixels.filter(|&most| width > most || height > most) {
        return Err(invalid(
            format!(
                "this model decodes at most {most} pixels a side (`latent.decode_pixels`); \
                 this clip is {width}x{height}"
            ),
            "size",
        ));
    }
    Ok(())
}

/// The refusal of a clip of `cells` latents, where its denoiser's `latents`
/// seat fewer a lane (`most`; none: any): judged here with all else that
/// bounds a clip, so its refusal names the length that is drawn, where the
/// host's would name voxels.
fn seat_refusal(most: Option<u32>, cells: u32) -> Option<ApiError> {
    let most = most.filter(|&most| cells > most)?;
    Some(invalid(
        format!("this deployment seats {most} latents a clip; this one is {cells}"),
        "frames",
    ))
}

/// The rate a clip plays at: the request's, else its model's (`fps`),
/// else [`DEFAULT_FPS`]. A release that plays at stated rates alone
/// (`latent.fps_rates`) refuses another by name; one stating none takes
/// any rate past 0.
fn clip_fps(
    asked: Option<f32>,
    stated: Option<f32>,
    rates: &[f32],
) -> std::result::Result<f32, ApiError> {
    if let Some(fps) = asked.filter(|fps| !rates.is_empty() && !rates.contains(fps)) {
        let rates: Vec<String> = rates.iter().map(f32::to_string).collect();
        return Err(invalid(
            format!(
                "this model plays its clips at {} fps alone, not {fps}",
                rates.join(" or ")
            ),
            "fps",
        ));
    }
    Ok(asked.or(stated).unwrap_or(DEFAULT_FPS))
}

/// The rates the model's release plays a clip at alone (`fps_rates`); none
/// stated, any.
fn stated_fps_rates() -> std::result::Result<Vec<f32>, String> {
    let meta = inferlet::model::meta_value()?;
    Ok((meta.get("latent").and_then(|l| l.get("fps_rates")))
        .and_then(Value::as_array)
        .map(|rates| {
            rates
                .iter()
                .filter_map(Value::as_f64)
                .map(|r| r as f32)
                .collect()
        })
        .unwrap_or_default())
}

/// What the clip is played at, as the model's latent states (`fps`).
fn stated_fps() -> std::result::Result<Option<f32>, String> {
    let meta = inferlet::model::meta_value()?;
    let fps = meta
        .get("latent")
        .and_then(|l| l.get("fps"))
        .and_then(Value::as_f64);
    Ok(fps.map(|fps| fps as f32).filter(|fps| *fps > 0.0))
}

/// How the clip's `lt` latent frames (`frames` pixel frames on `grid`) are
/// decoded, `(latent frames, pixel frames)` a pass: a VAE that carries
/// state (a causal one's frame caches) a period a pass, the first its
/// `first_latents` to `first_frames` and each after `latent_period` to
/// `frame_period`; one that carries none (attending across the clip) the
/// whole clip in one pass, of at least `least` latent frames (the last
/// repeated past `lt`), reading out the clip's own pixel frames.
pub fn decode_passes(
    state: bool,
    lt: u32,
    frames: u32,
    grid: FrameGrid,
    least: u32,
) -> Vec<(u32, u32)> {
    if state {
        let periods = lt.saturating_sub(grid.first_latents) / grid.latent_period;
        std::iter::once((grid.first_latents, grid.first_frames))
            .chain((0..periods).map(|_| (grid.latent_period, grid.frame_period)))
            .collect()
    } else {
        vec![(lt.max(least), frames)]
    }
}

/// How a clip's sound is decoded, as the model's latent states it
/// (`latent.sound`): the sample of the denoiser's stream `stream` is fired
/// through the reading `reading` (on that stream), which reads it out as
/// rows of `output`, each `channels` samples, one a channel, at `rate` Hz.
/// A stream of `tracks` channels (`latent.stream_channels`, by default one)
/// holds a track's rows after another's: each track's latent row is a
/// frame's (the decode reads `[rows / tracks, tracks, 1]`).
#[derive(Debug, Clone, PartialEq)]
pub struct SoundDecode {
    pub stream: String,
    pub reading: String,
    pub output: String,
    pub rate: u32,
    pub channels: u32,
    pub tracks: u32,
}

impl SoundDecode {
    /// The sound `meta`'s latent states (`None` where it states none),
    /// refused by name where it states one without what it is decoded by.
    pub fn of(meta: &Value) -> std::result::Result<Option<Self>, String> {
        let Some(sound) = meta.get("latent").and_then(|l| l.get("sound")) else {
            return Ok(None);
        };
        let text = |key: &str| {
            (sound.get(key).and_then(Value::as_str))
                .map(str::to_string)
                .ok_or_else(|| format!("this model's `latent.sound` states no `{key}`"))
        };
        let count = |key: &str| {
            (sound.get(key).and_then(Value::as_u64))
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("this model's `latent.sound` states no `{key}` past 0"))
        };
        let stream = text("stream")?;
        let tracks = match (meta["latent"].get("stream_channels")).and_then(|c| c.get(&stream)) {
            None => 1,
            Some(n) => (n.as_u64())
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    format!(
                        "this model's `latent.stream_channels` states {n} channels of \
                         `{stream}`, not a count past 0"
                    )
                })?,
        };
        Ok(Some(Self {
            stream,
            reading: text("reading")?,
            output: text("output")?,
            rate: count("rate")?,
            channels: count("channels")?,
            tracks,
        }))
    }

    /// A track's rows of the stream's `rows`, refused by name where its
    /// tracks don't share them.
    pub fn track_rows(&self, rows: u32) -> std::result::Result<u32, String> {
        if !rows.is_multiple_of(self.tracks) {
            return Err(format!(
                "the stream `{}` holds {rows} rows, not {} tracks of as many",
                self.stream, self.tracks
            ));
        }
        Ok(rows / self.tracks)
    }
}

/// The row of a stream of `tracks` tracks of `frames` rows each, a
/// track's after another's, that its row `r` a frame at a time reads:
/// frame `t`'s row of track `k` (at `r = t · tracks + k`) is row `k ·
/// frames + t`. Of a row's index, or of a tensor of them.
pub fn by_frame<T>(r: T, (frames, tracks): (u32, u32)) -> T
where
    T: Clone
        + core::ops::Rem<u32, Output = T>
        + core::ops::Div<u32, Output = T>
        + core::ops::Mul<u32, Output = T>
        + core::ops::Add<T, Output = T>,
{
    r.clone() % tracks * frames + r / tracks
}

/// Where in `streams` the sound `stated` names is sampled, its decode's
/// lane checked to read that stream out as the output it names; refused
/// by name otherwise.
fn sound_stream(
    stated: &SoundDecode,
    streams: &[sampler::Stream],
) -> std::result::Result<usize, Failed> {
    let at = (streams.iter())
        .position(|s| s.name == stated.stream && s.sample.is_some())
        .ok_or_else(|| {
            format!(
                "this model's `latent.sound` names the stream `{}`, \
                 and `denoise` samples no latent on it",
                stated.stream
            )
        })?;
    let decl = lane(&stated.reading, &stated.stream)?;
    if !decl.outputs.iter().any(|o| o.name == stated.output) {
        return Err(format!(
            "this model's `latent.sound` reads `{}` out of `{}` on `{}`, \
             which reads out no such output",
            stated.output, stated.reading, stated.stream
        )
        .into());
    }
    Ok(at)
}

/// The sound sample `x` (`rows` rows) decoded as `sound` states, its samples
/// read back: its rows a clip of as many frames, each track's row of a frame
/// beside the others'.
async fn decoded_sound(
    pipe: &Pipeline,
    sound: &SoundDecode,
    input: &str,
    x: Channel,
    rows: u32,
) -> std::result::Result<Pcm, Failed> {
    let frames = sound.track_rows(rows)?;
    let at: Vec<u32> = (0..rows)
        .map(|r| by_frame(r, (frames, sound.tracks)))
        .collect();
    let clip = inferlet::lane::Clip {
        rows: inferlet::lane::Held::Rows(x, &at),
        extent: [frames, sound.tracks, 1],
        made: 0,
    };
    let mut samples = Vec::new();
    Lane::on(&sound.reading, Some(&sound.stream))?
        .read(input, clip, &sound.output, pipe, |part| {
            samples.extend(part.values);
            Ok(())
        })
        .await?;
    Ok(Pcm::from_f32(&samples, sound.rate, sound.channels)?)
}

/// The finished clip: its frames, its sound track where the model decodes
/// one, what it is short of where it is drawn smaller than its default, and
/// how the request asked them sent.
pub struct Clip {
    pub frames: Frames,
    pub sound: Option<Pcm>,
    pub smaller: Option<crate::Smaller>,
    /// The headers it says more of itself in: [`crate::default_negative`],
    /// [`crate::MadeFor`], `InRuns`.
    pub said: Vec<(String, String)>,
    pub reply: Reply,
}

/// The header of a clip decoded in shorter runs than its release's, which
/// join at more frames: `latents=5 release=17`.
const DECODED_IN_RUNS: &str = "x-decoded-in-shorter-runs";

/// The latent frames a run of a clip's decode read, and its release's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InRuns {
    latents: u32,
    release: u32,
}

impl InRuns {
    /// Of a decode whose passes read `latents` latent frames at most, its
    /// release's `release`: `None` where they read as many.
    fn of(latents: u32, release: u32) -> Option<InRuns> {
        (latents < release).then_some(InRuns { latents, release })
    }

    /// Its header.
    fn header(self) -> (String, String) {
        let said = format!("latents={} release={}", self.latents, self.release);
        (DECODED_IN_RUNS.to_string(), said)
    }
}

impl Clip {
    /// The clip as the request asked it encoded, and its content type; the
    /// PNG frames as `/v1/images/generations`' body.
    /// `seed`: the one it was drawn at.
    pub fn encoded(&self, created: u64, seed: u32) -> Result<(Vec<u8>, &'static str)> {
        Ok(match self.reply {
            Reply::Mp4 => (
                (self.frames)
                    .encode(ImageFormat::Mp4, self.sound.as_ref())?
                    .bytes(),
                "video/mp4",
            ),
            Reply::Y4m => (
                self.frames.encode(ImageFormat::Y4m, None)?.bytes(),
                "video/x-yuv4mpeg",
            ),
            Reply::Png => {
                let pngs = (0..self.frames.count())
                    .map(|i| {
                        Ok(self
                            .frames
                            .frame(i)?
                            .encode(ImageFormat::Png, None)?
                            .bytes())
                    })
                    .collect::<Result<Vec<_>>>()?;
                (
                    images::body(
                        created,
                        &pngs,
                        (self.frames.width(), self.frames.height()),
                        self.smaller.map(|smaller| smaller.logged().field()),
                        None,
                        Some(seed),
                        None,
                    )
                    .into_bytes(),
                    "application/json",
                )
            }
        })
    }
}

/// What a clip's side stream is refused naming where the model states none
/// of its rows: rows a second a channel.
pub const BESIDE_A_CLIP: (&str, &str) = ("the clip", "latent.stream_rates");

/// The sample `stream` of the denoiser denoises, from the inputs it reads
/// (`(name, axis, width)`) and the outputs it reads out: the clip's latent
/// where it reads `latents` of voxels, `clip` (`[frames, h, w]`) its shape;
/// else rows of a latent of its own, read as `latents` or as the stream's
/// own name with a velocity of its own (`<stream>.velocity`), `rows` (the
/// rows the model states the stream takes beside `beside`, by the key
/// `stated_by`, which a stream stating none is refused naming) its rows.
/// A stream reading neither, or a value of its own name beside latents and
/// no velocity of its own, conditions the samples (`None`). A sample's
/// velocity is `<stream>.velocity` where the lane reads one out, else
/// `velocity`.
pub fn sample_of(
    stream: &str,
    inputs: &[(&str, InputAxis, u32)],
    outputs: &[&str],
    clip: [u32; 3],
    rows: Option<u32>,
    (beside, stated_by): (&str, &str),
) -> std::result::Result<Option<Sample>, String> {
    let own = format!("{stream}.velocity");
    let reads_own = outputs.contains(&own.as_str());
    // (latents it is given beside a value of its own name)
    if !reads_own
        && inputs
            .iter()
            .any(|(name, ..)| *name == stream && *name != "latents")
    {
        return Ok(None);
    }
    let Some(&(input, axis, width)) =
        inputs
            .iter()
            .find(|(name, ..)| *name == "latents")
            .or_else(|| {
                inputs
                    .iter()
                    .find(|(name, ..)| reads_own && *name == stream)
            })
    else {
        return Ok(None);
    };
    let shape = match axis {
        InputAxis::Voxel => Shape::Clip([clip[0], clip[1], clip[2], width]),
        InputAxis::Row => {
            let rows = rows.filter(|&r| r > 0).ok_or_else(|| {
                format!(
                    "`denoise` stream `{stream}` denoises rows of `{input}` beside {beside}, \
                     and the model states no rows for it (`{stated_by}`)"
                )
            })?;
            Shape::Rows([rows, width])
        }
        InputAxis::Lane => {
            return Err(format!(
                "`denoise` stream `{stream}` reads its latent `{input}` a lane, not as rows"
            ));
        }
    };
    Ok(Some(Sample {
        input: input.to_string(),
        shape,
        velocity: if reads_own { own } else { "velocity".into() },
    }))
}

/// The rows a stream's latent of a clip of `frames` frames at `fps` takes:
/// `channels` packed one after another, each `rate` rows a second of the
/// clip, rounded to the nearest (a stereo latent's two channels each of as
/// many rows). As the releases count them: the clip's seconds times the
/// rate, a half to the even row (Python's `round`, as LTX-2's
/// `round(duration_s * audio_latents_per_second)`).
#[must_use]
pub fn stream_rows(rate: f64, channels: u32, frames: u32, fps: f32) -> u32 {
    let seconds = f64::from(frames) / f64::from(fps);
    channels.max(1) * (seconds * rate).round_ties_even() as u32
}

/// [`stream_rows`] as the model's latent states them for `stream`: its
/// rows a second a channel (`stream_rates`) and its channels
/// (`stream_channels`, by default one).
fn stated_stream_rows(
    stream: &str,
    frames: u32,
    fps: f32,
) -> std::result::Result<Option<u32>, String> {
    let meta = inferlet::model::meta_value()?;
    Ok(stream_rows_of(&meta, stream, frames, fps))
}

fn stream_rows_of(meta: &Value, stream: &str, frames: u32, fps: f32) -> Option<u32> {
    let latent = meta.get("latent")?;
    let rate = latent.get("stream_rates")?.get(stream)?.as_f64()?;
    let channels = latent
        .get("stream_channels")
        .and_then(|c| c.get(stream))
        .and_then(Value::as_u64)
        .and_then(|c| u32::try_from(c).ok())
        .unwrap_or(1);
    // (a row begun is a row, where the release counts them so)
    let begun = meta.pointer("/latent/stream_round").and_then(Value::as_str) == Some("up");
    if begun {
        let rows = f64::from(frames) / f64::from(fps) * rate;
        return Some(channels.max(1) * rows.ceil() as u32);
    }
    Some(stream_rows(rate, channels, frames, fps))
}

/// The refusal of a clip of `width` x `height` its reply's encoder does not
/// encode, by what it answers (`encodes`): a 400 naming `size` where the
/// size is outside its bounds, with the sizes on the program's grid (`step`
/// pixels a side) it takes, or that a `y4m` or `png` reply takes any; the
/// 501 of what this deployment cannot serve where the server encodes no
/// `mp4` at all (a browser's), by its own reason.
#[must_use]
pub fn encoder_refusal(
    encodes: &Encodes,
    (width, height): (u32, u32),
    step: u32,
) -> Option<ApiError> {
    let b = match encodes {
        Encodes::Any => return None,
        Encodes::Within(b) => b,
        Encodes::Nothing(why) => return Some(crate::unservable(why.clone())),
    };
    let inside = (b.min_width..=b.max_width).contains(&width)
        && (b.min_height..=b.max_height).contains(&height);
    if inside {
        return None;
    }
    let step = step.max(1);
    let (least_w, least_h) = (
        b.min_width.div_ceil(step) * step,
        b.min_height.div_ceil(step) * step,
    );
    let (most_w, most_h) = (b.max_width / step * step, b.max_height / step * step);
    let (min, max) = (
        format!("{}x{}", b.min_width, b.min_height),
        format!("{}x{}", b.max_width, b.max_height),
    );
    Some(invalid(
        format!(
            "this server encodes an `mp4` of frames from {min} to {max}, and {width}x{height} \
             is not among them: ask for a `size` of at least {least_w}x{least_h} and at most \
             {most_w}x{most_h}, or a `response_format` of `y4m` or `png`"
        ),
        "size",
    ))
}

/// The 400 for a clip whose stream beside it takes more rows than a
/// reading reads a lane: `rows` of `input` on `stream` past the `most` that
/// `reading` states, the clip's `frames` at `fps` the request's to fix.
/// `None` where they fit.
#[must_use]
pub fn stream_rows_refusal(
    (reading, stream, input): (&str, &str, &str),
    rows: u32,
    most: u32,
    (frames, fps): (u32, f32),
) -> Option<ApiError> {
    (rows > most).then(|| {
        invalid(
            format!(
                "{frames} `frames` at {fps} `fps` make {rows} rows of `{input}` on the \
                 stream `{stream}`; this model's `{reading}` reads at most {most}: ask for \
                 fewer `frames` or a higher `fps`"
            ),
            "frames",
        )
    })
}

/// The first of [`stream_rows_refusal`] over `samples` of rows on
/// `reading` (a stream's name, its sample, and the lane that reads it),
/// each by its lane's `most` of the input it is bound as.
fn samples_rows_refusal<'a>(
    reading: &str,
    samples: impl IntoIterator<Item = (&'a str, &'a Sample, &'a model::LaneDecl)>,
    clip: (u32, f32),
) -> Option<ApiError> {
    samples.into_iter().find_map(|(stream, sample, decl)| {
        let Shape::Rows([rows, _]) = sample.shape else {
            return None;
        };
        let most = (decl.inputs.iter())
            .find(|i| i.name == sample.input)
            .and_then(|i| i.rows.and_then(model::RowCount::most))?;
        stream_rows_refusal((reading, stream, &sample.input), rows, most, clip)
    })
}

/// Whether the sampler leaves `stream` out: a stream that conditions (no
/// sample of its own) on a value of its own name that nothing the request
/// makes binds (`made`), as a reference frames' stream is to a clip asked
/// of a prompt alone. Its lane would carry nothing.
#[must_use]
pub fn left_out(stream: &str, sample: bool, inputs: &[&str], made: impl Fn(&str) -> bool) -> bool {
    !sample && inputs.contains(&stream) && !made(stream)
}

pub async fn generate(
    req: &VideoRequest,
    template: &PromptTemplate,
) -> std::result::Result<Clip, Failed> {
    let space = model::latent()?.ok_or("this model states no latent space")?;
    let sc = space.spatial_compression.max(1);
    let grid = FrameGrid::of(
        inferlet::model::meta_value()?.get("latent"),
        space.first_frames,
        space.temporal_compression,
    );
    // A clip naming no length is as long as the one it is drawn over, else its
    // release's (`sampling.frames`), else the API's default, shortened below
    // to what this deployment seats.
    let stated = sampling()?;
    let meta = inferlet::model::meta_value()?;
    let reel = start::Reel::asked(req, &meta).await?;
    let (mut frames, mut lt) = match &reel {
        None => grid.clip(req.frames.or(stated.frames))?,
        // (as many whole periods of it as it holds)
        Some(reel) => {
            let sent = reel.clip.count();
            let held = grid.at(sent.saturating_sub(grid.first_frames) / grid.frame_period);
            let asked = req.frames.map_or(Ok(held), |n| grid.clip(Some(n)))?;
            if asked.0 > sent {
                return Err(invalid(
                    format!(
                        "the `video` holds {sent} frames; this clip takes {}",
                        asked.0
                    ),
                    "video",
                )
                .into());
            }
            asked
        }
    };
    // One rate the clip plays at, taken once: its `fps` input, its streams'
    // rows and its MP4's all read it.
    let sent_fps = (reel.as_ref()).and_then(|r| Some(r.clip.fps() as f32).filter(|fps| *fps > 0.0));
    let fps = clip_fps(req.fps.or(sent_fps), stated_fps()?, &stated_fps_rates()?)?;
    // A clip naming no size is its release's (`sampling.size`), else the
    // API's default; one naming any of it is as asked.
    // One asked to start from a picture, or to end on one, takes that one's
    // shape ([`ends`]).
    let canvas = ends::Canvas::stated(&inferlet::model::meta_value()?)?;
    // One whose denoiser reads the picture it opens on beside every latent
    // takes it there ([`opening`]).
    let opening = match opening::Opening::stated(&meta)? {
        None => None,
        Some(opening) => {
            let (first, last) = (req.first_frame.as_ref(), req.last_frame.is_some());
            let picture = opening.picture(first, last).await?;
            Some((opening, picture))
        }
    };
    let first = req.first_frame.as_ref().filter(|_| opening.is_none());
    let sent = ends::Ends::of(
        [
            ("first_frame", 0.0, first),
            ("last_frame", 1.0, req.last_frame.as_ref()),
        ],
        canvas,
    )
    .await?;
    let (width, height) = match sent.size(canvas)? {
        Some(size) if !req.sized => size,
        _ => match &reel {
            Some(reel) if !req.sized => {
                let step = SizeStep::of(&meta, sc)?;
                let cut = |side: u32| (side / (step.grid * sc)).max(1) * step.grid * sc;
                (cut(reel.clip.width()), cut(reel.clip.height()))
            }
            _ => match &opening {
                Some((opening, picture)) if !req.sized => {
                    opening.size(picture, clip_size(req, stated), SizeStep::of(&meta, sc)?)
                }
                _ => clip_size(req, stated),
            },
        },
    };
    let mut width = (width / sc).max(1) * sc;
    let mut height = (height / sc).max(1) * sc;
    // Tiles by ramps are in the clip's shape, and one too narrow for them is
    // the request's to fix, whatever its length.
    let period = grid.frame_period / grid.latent_period.max(1);
    let ramps = tile::Ramps::stated(&tile::args(), sc, period)?;
    if let Some(Err(why)) = ramps.map(|ramps| ramps.tile(height / sc, width / sc)) {
        return Err(invalid(why, "size").into());
    }
    // A clip its release decodes in chunks is read so at any length; else
    // past what its decode makes at once it is refused.
    let chunks = tile::ClipChunks::stated(&tile::args(), space.temporal_compression)?;
    let decode_most = (
        stated_count("decode_frames")?.filter(|_| chunks.is_none()),
        stated_count("decode_pixels")?,
    );
    let named = req.frames.is_some();
    let (mut lh, mut lw) = (height / sc, width / sc);
    let mut cells = clip_cells(lt, (lw, lh), (width, height))?;
    // (a size the model's grid does not divide is refused with the sizes
    // beside it that are drawn, by the size check before the loop)
    let step = SizeStep::of(&inferlet::model::meta_value()?, sc)?;
    // A size the reply's encoder takes not is the request's to fix, before
    // any pass: an `mp4`'s by the sizes its encoder answers (the card's
    // H.264, else the software AV1), a `y4m` or `png` at any.
    let encodes = match req.reply {
        Reply::Mp4 => inferlet::frames::encode_bounds(ImageFormat::Mp4)?,
        Reply::Y4m | Reply::Png => Encodes::Any,
    };
    let unencoded = |(w, h): (u32, u32)| encoder_refusal(&encodes, (w, h), step.sc * step.grid);
    if let Some(refused) = unencoded((width, height)) {
        return Err(refused.into());
    }

    let (steps, guidance) = clip_sampling(req, stated)?;
    // (one guidance an expert where the meta states it so and the request
    // names none; a request's one number guides every expert)
    let by_expert = match req.guidance {
        Some(_) => Vec::new(),
        None => crate::guidance_by_expert(&inferlet::model::meta_value()?)?,
    };
    let cfg = clip_cfg(space.guidance, guidance, &by_expert)?;
    if let Some(refused) = crate::steps_refusal(steps, inferlet::latent::most_steps()) {
        return Err(refused.into());
    }
    let mut sched = SamplingSchedule::of_model(steps, cells).await?;

    // The denoiser's streams that bind inputs, those it conditions on first;
    // a stream that reads a latent of its own is a sample ([`sample_of`]).
    // A stream beside the clip is as long as the clip at its rate.
    let lay = |frames: u32, lt: u32, (lw, lh): (u32, u32)| {
        sampler::streams(|name, decl| {
            let inputs: Vec<(&str, InputAxis, u32)> = (decl.inputs.iter())
                .map(|i| (i.name.as_str(), i.axis, i.width))
                .collect();
            let outputs: Vec<&str> = decl.outputs.iter().map(|o| o.name.as_str()).collect();
            let rows = stated_stream_rows(name, frames, fps)?;
            sample_of(name, &inputs, &outputs, [lt, lh, lw], rows, BESIDE_A_CLIP)
        })
    };
    let streams = lay(frames, lt, (lw, lh))?;
    // A stream beside the clip longer than its lane reads is the request's to
    // fix: its rows are the clip's seconds, whatever its size. So is a sound
    // longer than its decode reads, where the reply carries it. Judged below
    // with all else that bounds a clip, so that a refusal names the length
    // every one of them allows.
    let sound_lane = match SoundDecode::of(&inferlet::model::meta_value()?)? {
        Some(stated) if req.reply == Reply::Mp4 => {
            let decode = Lane::on(&stated.reading, Some(&stated.stream))?;
            Some((stated, decode))
        }
        _ => None,
    };
    let beside_refusal = |streams: &[sampler::Stream], frames: u32| {
        let sampled = || {
            (streams.iter()).filter_map(|s| Some((s.name.as_str(), s.sample.as_ref()?, &s.decl)))
        };
        samples_rows_refusal("denoise", sampled(), (frames, fps)).or_else(|| {
            let (stated, decode) = sound_lane.as_ref()?;
            let (_, sample, _) = sampled().find(|(name, ..)| *name == stated.stream)?;
            let rows = sample.shape.rows_and_width().0;
            let clip = [rows / stated.tracks, stated.tracks, 1];
            let refused = decode.cut(&sample.input, &stated.output, clip, 0).err()?;
            Some(invalid(
                refused.trim_start_matches("[never_fits] "),
                "frames",
            ))
        })
    };
    // The prompt's inputs, and its negative's under guidance.
    let pipe = Pipeline::new();
    let release_s = crate::stated_negative(&inferlet::model::meta_value()?)?;
    let named_negative = req.negative_prompt.as_deref();
    let negative_said = crate::default_negative(named_negative, release_s.as_deref(), cfg);
    let negative = crate::negative(
        named_negative,
        release_s.as_deref(),
        space.guidance,
        guidance,
        cfg,
    )?;
    let skips = crate::skips::Skips::asked(&inferlet::model::meta_value()?, None, None, cfg)?;
    let mut texts = vec![req.prompt.as_str()];
    if cfg {
        texts.push(negative);
    }
    let mut put = sent.put(width, height)?;
    let prompted = |streams: &[sampler::Stream], put: &ends::Put| {
        sampler::prompted(
            &pipe,
            streams,
            template,
            &texts,
            put.seen.as_ref(),
            &mut None,
        )
    };
    let made = prompted(&streams, &put)?;
    // A stream conditioning on a value nothing here makes is left out.
    let kept = |mut streams: Vec<sampler::Stream>| {
        streams.retain(|stream| {
            let inputs: Vec<&str> = stream.decl.inputs.iter().map(|i| i.name.as_str()).collect();
            let made = |name: &str| made.first().is_some_and(|m| m.contains_key(name));
            !left_out(&stream.name, stream.sample.is_some(), &inputs, made)
        });
        streams.sort_by_key(|s| s.sample.is_some());
        // (its shape alone, for the passes a refusal is asked of)
        if let Some((opening, _)) = &opening {
            for stream in &mut streams {
                if let Some(Shape::Clip(shape)) = stream.sample.as_ref().map(|s| s.shape) {
                    let latent = Channel::new(shape, dtype::f32);
                    stream.given = vec![(opening.input.clone(), latent)];
                }
            }
        }
        streams
    };
    let mut streams = kept(streams);
    let channels = |streams: &[sampler::Stream]| {
        (streams.iter())
            .filter_map(|s| s.sample.as_ref())
            .find_map(|s| match s.shape {
                Shape::Clip([.., c]) => Some(c),
                Shape::Rows(_) => None,
            })
            .ok_or("`denoise` reads no `latents` of voxels")
    };
    let wide = channels(&streams)?;
    // A clip longer than this deployment denoises at this size is the
    // request's to fix: a 400 naming the most frames it does, found by the
    // check the loop refuses by ([`sampler::refusal`]), its passes built
    // and split as the loop's for each length tried; or, where none does,
    // that no clip of this size fits.
    let mut readings: Vec<String> = (0..sched.steps()).map(|i| sched.reading(i)).collect();
    readings.dedup();
    let refused = |streams: &[sampler::Stream],
                   cells: u32|
     -> std::result::Result<Option<ApiError>, Failed> {
        let d = sampler::Denoise {
            streams,
            made: &made,
            items: 1,
            seed: req.seed,
            sched: &sched,
            cells,
            guidance,
            by_expert: by_expert.clone(),
            cfg,
            skips: skips.clone(),
            constants: vec![("fps", fps)],
            zeroed: Vec::new(),
            noised: Vec::new(),
            from: None,
            edit: None,
            stored: Vec::new(),
        };
        for reading in &readings {
            if let Some(refused) = sampler::refusal(&d, reading)? {
                return Ok(Some(refused));
            }
        }
        Ok(None)
    };
    let clip_at = streams
        .iter()
        .position(|s| {
            matches!(
                s.sample,
                Some(Sample {
                    shape: Shape::Clip(_),
                    ..
                })
            )
        })
        .ok_or("`denoise` reads no `latents` of voxels")?;
    // A clip whose decode one fire seats neither whole nor a tile at a time
    // is refused as one its denoiser carries not ([`crate::decode_refusal`]):
    // its widest pass's latent frames, a tile of each.
    let vae = lane("vae.decode", &streams[clip_at].name)?;
    let one_fire = (vae.inputs.iter())
        .find(|i| i.name == "latents")
        .and_then(|i| i.rows.and_then(model::RowCount::most));
    if ramps.is_some() && vae.state {
        return Err("the `args` decode each run alone; this model's VAE carries state".into());
    }
    let tiling = match ramps {
        Some(_) => None,
        None => tile::Tiling::stated(&tile::args(), sc)?,
    };
    // A VAE without state its release reads a run at a time is read so:
    // in chunks ([`tile::ClipChunks`]), by ramps ([`tile::Ramps`]), or
    // frame-wise ([`tile::ClipTiling`]); one with state is read a period a
    // pass whatever its release states.
    let stated_runs = match ramps {
        Some(_) => None,
        None => tile::ClipTiling::stated(&tile::args(), period)?,
    };
    if chunks.is_some() && stated_runs.is_some() {
        return Err("the `args` decode a clip both in `chunks` and in `runs`".into());
    }
    if noised_in_parts(&vae, &tile::args()) {
        return Err(
            "this model's decoder draws a clip from noise in one pass; the `args` cut it".into(),
        );
    }
    let clip_tiling = (chunks.map(tile::ClipRuns::Chunked))
        .or(ramps.map(tile::ClipRuns::Ramped))
        .or(stated_runs.map(tile::ClipRuns::Framewise))
        .filter(|_| !vae.state);
    let shorter = match stated_runs {
        Some(_) => tile::ClipTiling::shorter(&tile::args(), period)?,
        None => None,
    };
    let least = stated_count("decode_frames")?.unwrap_or(0);
    // (a decoder that reads the clip's last latent frame so many times more)
    let repeats = stated_count("decode_repeats")?.unwrap_or(0);
    let whole = |l: u32, f: u32| decode_passes(vae.state, l, f, grid, least.max(l + repeats));
    let widest_run = |runs: tile::ClipRuns, l: u32| {
        (runs.runs(l).iter())
            .map(|&(_, n)| n.max(least))
            .max()
            .unwrap_or(1)
    };
    // The runs a clip of `l` latent frames of `area` latents is read in: its
    // release's wherever a pass seats one, else the shorter ones stated.
    let runs_at = |l: u32, area: u32| {
        tile::seated_runs(clip_tiling, shorter, |runs| {
            crate::decode_refusal(tiling, one_fire, widest_run(runs, l), area).is_none()
        })
    };
    let widest_pass = |l: u32, f: u32, area: u32| match runs_at(l, area) {
        Some(runs) => widest_run(runs, l),
        None => (whole(l, f).iter())
            .map(|&(latent, _)| latent)
            .max()
            .unwrap_or(1),
    };
    // A decoder without state, tiles or runs of its release's is read as its
    // program allows: whole, or in the pieces that make the same.
    let decoder = Lane::on("vae.decode", Some(&streams[clip_at].name))?;
    // (one that draws the clip from noise is handed it whole, each cell its
    // own and where it stands, so no piece of it is cut)
    let drawn_from = (vae.inputs.iter())
        .find(|i| i.name == "noise")
        .map(|i| i.width);
    let plain = !vae.state
        && drawn_from.is_none()
        && tiling.is_none()
        && clip_tiling.is_none()
        && least == 0
        && repeats == 0
        && stated_decode_streams()?.is_empty();
    let unseated = |(f, l): (u32, u32), (w, h): (u32, u32)| match plain {
        false if ramps.is_some() => match ramps?.tile(h, w) {
            Err(why) => Some(invalid(why, "size")),
            Ok([h, w]) => crate::tile_refusal(one_fire, widest_pass(l, f, h * w), h * w),
        },
        true => (decoder.cut("latents", "pixels", [l, h, w], 0).err())
            .map(|why| invalid(why.trim_start_matches("[never_fits] "), "size")),
        // (a run is the release's, which no load shortens: a deployment may)
        false => match crate::decode_refusal(tiling, one_fire, widest_pass(l, f, w * h), w * h) {
            Some(why) if stated_runs.is_some() && shorter.is_none() && !vae.state => Some(invalid(
                format!(
                    "{}; the driver's `args.runs` states shorter ones",
                    why.message()
                ),
                "size",
            )),
            refused => refused,
        },
    };
    // The pixels its decode's widest pass makes lie in the deployment's pool
    // beside the latent, whatever a fire seats: asked here, not found once the
    // clip is drawn.
    let unheld = |(f, l): (u32, u32), (w, h): (u32, u32)| {
        let pixels = if plain {
            let cut = decoder.cut("latents", "pixels", [l, h, w], 0)?;
            (cut.pieces.iter())
                .map(|piece| {
                    let (t, h, w) = piece.kept.extent;
                    u64::from(t) * u64::from(h) * u64::from(w)
                })
                .max()
                .unwrap_or(0)
        } else {
            let widest = widest_pass(l, f, w * h);
            let runs = runs_at(l, w * h).filter(|runs| runs.by_runs(l));
            let made = match runs {
                Some(tile::ClipRuns::Chunked(chunks)) => Some(chunks.run_frames()),
                Some(runs) => (runs.runs(l).iter())
                    .map(|&(_, n)| grid.run_pass(n, least).1)
                    .max(),
                None => (whole(l, f).iter()).map(|&(_, pixel)| pixel).max(),
            };
            let tile = tiling
                .filter(|t| t.always || one_fire.is_some_and(|most| widest * h * w > most))
                .map(|t| match (runs, one_fire) {
                    (Some(_), Some(most)) => t.seated(most / widest.max(1), h, w),
                    _ => t,
                });
            let latents = match ramps {
                Some(ramps) => ramps.tile(h, w)?.iter().product(),
                None => tile.map_or(h * w, |t| t.latents().min(h * w)),
            };
            u64::from(made.unwrap_or(0)) * u64::from(latents) * u64::from(sc) * u64::from(sc)
        };
        // (each value an f32; the noise a decoder draws from it reads whole,
        // in one pass, at the frames it repeats too)
        let noise = u64::from(drawn_from.unwrap_or(0)) * u64::from(widest_pass(l, f, w * h));
        let read = u64::from(h) * u64::from(w) * (u64::from(l) * u64::from(wide) + noise) * 4;
        let held = model::holds_pass(read, pixels * 3 * 4);
        Ok::<_, Failed>((!held).then(|| {
            invalid(
                format!(
                    "this deployment's memory does not hold the {f} frames of {}x{} its decode \
                     makes in one pass",
                    w * sc,
                    h * sc
                ),
                "frames",
            )
        }))
    };
    let seats = (streams[clip_at].decl.inputs.iter())
        .find(|i| i.name == "latents")
        .and_then(|i| i.rows.and_then(model::RowCount::most));
    let check = |k: u32, (w, h): (u32, u32)| -> std::result::Result<Option<ApiError>, Failed> {
        let (f, l) = grid.at(k);
        if let Some(refused) = seat_refusal(seats, l.saturating_mul(h).saturating_mul(w)) {
            return Ok(Some(refused));
        }
        if let Err(refused) = within_decode(l, w * sc, h * sc, decode_most.0, decode_most.1) {
            return Ok(Some(refused));
        }
        let mut at = kept(lay(f, l, (w, h))?);
        if let Some(refused) = beside_refusal(&at, f) {
            return Ok(Some(refused));
        }
        if let Some(refused) = unseated((f, l), (w, h)) {
            return Ok(Some(refused));
        }
        if let Some(refused) = unheld((f, l), (w, h))? {
            return Ok(Some(refused));
        }
        at.extend(sent.stand_ins((h, w), wide)?);
        refused(&at, l * h * w)
    };
    let asked = grid.periods(lt);
    let fewest = match named {
        true => None,
        false => Some(grid.periods(grid.clip(stated.least_frames)?.1).min(asked)),
    };
    let at = (step, (width, height), (lw, lh));
    let made_for = crate::MadeFor::of(&inferlet::model::meta_value()?)?;
    let (drawn, latents) = drawn_at(
        (&grid, fps),
        at,
        asked,
        fewest,
        // (one made for some sizes gives up frames, never its size)
        req.sized || made_for.stated(),
        |k, at| match unencoded((at.0 * sc, at.1 * sc)) {
            Some(refused) => Ok(Some(refused)),
            None => check(k, at),
        },
    )?
    .map_err(|refused| made_for.beside(refused))?;
    let smaller = crate::Smaller::of(
        (latents.0 * sc, latents.1 * sc),
        (width, height),
        Some((grid.at(drawn).0, grid.at(asked).0)),
    );
    let shrunk = latents != (lw, lh);
    if shrunk || drawn < asked {
        (lw, lh) = latents;
        (width, height) = (lw * sc, lh * sc);
        (frames, lt) = grid.at(drawn);
        cells = clip_cells(lt, (lw, lh), (width, height))?;
        sched = SamplingSchedule::of_model(steps, cells).await?;
        streams = kept(lay(frames, lt, (lw, lh))?);
    }
    let mut said: Vec<_> = (negative_said.into_iter())
        .chain(made_for.header((width, height)))
        .collect();
    // The sound the meta states, checked before any denoising: a sample of
    // the stream it names, and its reading's lane of that stream reading
    // out what it names. Decoded only for a reply that carries it (`mp4`).
    let sound = match SoundDecode::of(&inferlet::model::meta_value()?)? {
        Some(stated) if req.reply == Reply::Mp4 => {
            let at = sound_stream(&stated, &streams)?;
            Some((stated, at))
        }
        _ => None,
    };
    // (the prompt's rows hold the frames as they are put)
    let made = if shrunk && put.seen.is_some() {
        put = sent.put(width, height)?;
        prompted(&streams, &put)?
    } else {
        made
    };
    if let Some((opening, picture)) = &opening {
        let latent = opening.encoded(&pipe, picture, grid, [lt, lh, lw, wide], sc)?;
        streams[clip_at].given = vec![(opening.input.clone(), latent)];
    }
    let (lanes, noised) = put.lanes(&pipe, (lh, lw), wide, req.seed).await?;
    streams.extend(lanes);
    let from = match &reel {
        None => None,
        Some(reel) => {
            sched = sched.skip(reel.over.skipped(steps)?);
            Some(sampler::Started {
                latent: (reel.encoded(&pipe, grid, [lt, lh, lw, wide], sc)).await?,
                drawn: None,
            })
        }
    };
    let denoised = sampler::denoise(
        &pipe,
        sampler::Denoise {
            streams: &streams,
            made: &made,
            items: 1,
            seed: req.seed,
            sched: &sched,
            cells,
            guidance,
            by_expert: by_expert.clone(),
            cfg,
            skips: skips.clone(),
            constants: vec![("fps", fps)],
            zeroed: Vec::new(),
            noised,
            from,
            edit: None,
            stored: Vec::new(),
        },
    )
    .await?;

    // The prompt's rows are read by the denoiser alone: their room goes to
    // the decode (a prompt and its negative may share one, released once).
    for ch in made.iter().flat_map(|inputs| inputs.values()) {
        ch.release();
    }

    // The clip's sound, decoded where the reply carries it.
    let sound = match sound {
        Some((stated, at)) => {
            let sample = streams[at].sample.as_ref().ok_or("the sound's sample")?;
            let x = denoised.samples[0][at].ok_or("the sound's stream holds no sample")?;
            let (rows, _) = sample.shape.rows_and_width();
            Some(decoded_sound(&pipe, &stated, &sample.input, x, rows).await?)
        }
        None => None,
    };

    // The clip decoded as its VAE reads it (`decode_passes`).
    let clip = &streams[clip_at];
    let x = denoised.samples[0][clip_at].ok_or("the clip's stream holds no sample")?;
    if plain {
        let clip = inferlet::lane::Clip::whole(x, 0, [lt, lh, lw]);
        let frames = decoder
            .frames("latents", clip, "pixels", fps, &pipe)
            .await?;
        pipe.close();
        return Ok(Clip {
            frames,
            sound,
            smaller,
            said,
            reply: req.reply,
        });
    }
    let c = clip
        .sample
        .as_ref()
        .map_or(0, |s| s.shape.rows_and_width().1);
    // The rows the decode appends that the program embeds by id, a lane a
    // stream beside the clip's in its group; where any lane carries state,
    // each binds a set of its own.
    let appended = decode_streams(stated_decode_streams()?, |name| {
        lane("vae.decode", name).is_ok()
    })?;
    let mut stateful = vae.state;
    for (name, _) in &appended {
        stateful |= lane("vae.decode", name)?.state;
    }
    let (ids, indptr) = appended.iter().fold(
        (Vec::new(), vec![0u32, 0]),
        |(mut ids, mut indptr), (_, n)| {
            ids.extend(0..*n as i32);
            indptr.push(indptr[indptr.len() - 1] + n);
            (ids, indptr)
        },
    );
    // A pass of `latent` latent frames of `tile` from the one `j` holds (the
    // first: from 0), reading out `pixel` frames, its state in `ws` and
    // `sets`. Each decode of a clip (a tile's) counts its frames in its own
    // `j`: the head's put is taken by the pass after it, so none is left for
    // the next tile's.
    let decode = |j: Channel,
                  ws: &WorkingSet,
                  sets: &[WorkingSet],
                  tile: tile::Tile,
                  head: bool,
                  (latent, pixel): (u32, u32)|
     -> std::result::Result<(ForwardPass, Channel), Failed> {
        let pass = ForwardPass::new();
        on(&pass, 0, "vae.decode", &clip.name)?;
        if !appended.is_empty() {
            pass.group(0, 0)?;
            for (i, (name, _)) in appended.iter().enumerate() {
                let at = 1 + i as u32;
                on(&pass, at, "vae.decode", name)?;
                pass.group(at, 0)?;
            }
            pass.embed(&Channel::from(ids.clone()), &Channel::from(indptr.clone()))?;
        }
        if stateful {
            let lanes: Vec<&WorkingSet> = std::iter::once(ws).chain(sets).collect();
            pass.state(&lanes, StateGeometry::default())?;
        }
        let (th, tw) = (tile.height, tile.width);
        let whole = (th, tw) == (lh, lw);
        // The tile's cells of a frame, by index, where it is less than the
        // frame: a seed the prologue reads.
        let cells = (!whole).then(|| {
            Channel::from(
                (tile.top..tile.top + th)
                    .flat_map(|y| (tile.left..tile.left + tw).map(move |x| y * lw + x))
                    .collect::<Vec<u32>>(),
            )
        });
        let part = Channel::new([latent, th, tw, c], dtype::f32).queued();
        pass.input(0, "latents", &part)?;
        let noise = drawn_from.map(|width| {
            let shape = [latent, th, tw, width];
            // (a key no sample of the request draws by)
            let key = Channel::from([req.seed, DECODE_NOISE]);
            (Channel::new(shape, dtype::f32).queued(), key, shape)
        });
        if let Some((noise, ..)) = &noise {
            pass.input(0, "noise", noise)?;
            let cells = (0..latent).flat_map(|t| {
                (0..th).flat_map(move |h| (0..tw).flat_map(move |w| [t as f32, h as f32, w as f32]))
            });
            let places = Channel::from_shaped([latent, th, tw, 3], cells.collect::<Vec<_>>());
            pass.input(0, "places", &places)?;
        }
        pass.prologue(move || {
            if let Some((noise, key, shape)) = noise {
                noise.put(normal(key.read(), shape));
            }
            let from = if head {
                Tensor::constant([0u32])
            } else {
                j.take()
            };
            // A pass past the clip's last frame repeats it.
            let at = min_elem(
                &iota(latent) + &broadcast(&from, [latent]),
                broadcast(Tensor::constant([lt - 1]), [latent]),
            );
            let rows = if let Some(cells) = cells {
                let n = th * tw;
                let first = &broadcast(reshape(at, [latent, 1]), [latent, n])
                    * &broadcast(Tensor::constant([lh * lw]), [latent, n]);
                let cells = broadcast(reshape(cells.read(), [1, n]), [latent, n]);
                gather(
                    reshape(x.read(), [lt * lh * lw, c]),
                    reshape(&first + &cells, [latent * n]),
                )
            } else {
                gather(reshape(x.read(), [lt, lh * lw * c]), at)
            };
            part.put(reshape(rows, [latent, th, tw, c]));
            j.put(&from + latent);
        });
        let rows = pixel * th * sc * tw * sc;
        let pixels = Channel::new([rows, 3], dtype::f32);
        pass.epilogue(move || {
            part.take();
            if let Some((noise, ..)) = noise {
                noise.take();
            }
            pixels.put(intrinsics::output_rows(0, "pixels", rows));
        });
        Ok((pass, pixels))
    };
    let plan = whole(lt, frames);
    // A clip its release reads frame-wise, past one run: each run decoded
    // as a clip of its own, a row of its tiles (where its meta tiles a
    // frame past one fire) as many a fire as the fire seats, its frames
    // stitched as the release stitches them.
    let read_in = runs_at(lt, lh * lw);
    let widest_of = |runs: Option<tile::ClipRuns>| runs.map_or(0, |runs| widest_run(runs, lt));
    said.extend(InRuns::of(widest_of(read_in), widest_of(clip_tiling)).map(InRuns::header));
    if let Some(runs) = read_in.filter(|runs| runs.by_runs(lt)) {
        let widest = widest_pass(lt, frames, lh * lw);
        let space = tiling
            .filter(|t| t.always || one_fire.is_some_and(|most| widest * lh * lw > most))
            .map(|t| one_fire.map_or(t, |most| t.seated(most / widest, lh, lw)));
        let refused = match ramps {
            Some(ramps) => {
                crate::tile_refusal(one_fire, widest, ramps.tile(lh, lw)?.iter().product())
            }
            None => crate::decode_refusal(space, one_fire, widest, lh * lw),
        };
        if let Some(refused) = refused {
            return Err(refused.into());
        }
        let whole = tile::Tile {
            top: 0,
            left: 0,
            height: lh,
            width: lw,
            blend_top: 0,
            blend_left: 0,
            keep_height: lh * sc,
            keep_width: lw * sc,
        };
        // Each run handed on as its rows of tiles are decoded, the clip's
        // frames finished as 8 bits; of a run only what the next blends
        // from kept, and of a row of tiles only the rows the row below it
        // blends from.
        let shape = (height as usize, width as usize, 3);
        let mut stitched = tile::Stitcher::new(runs, frames as usize, shape);
        for (start, n) in runs.runs(lt) {
            let (latent, pixel) = match runs {
                tile::ClipRuns::Framewise(_) | tile::ClipRuns::Ramped(_) => grid.run_pass(n, least),
                tile::ClipRuns::Chunked(chunks) => (n.max(least), chunks.run_frames()),
            };
            stitched.begin(pixel as usize);
            let rows = match ramps {
                Some(ramps) => ramps.tiles(lh, lw)?,
                None => space.map_or_else(|| vec![vec![whole]], |t| t.tiles(lh, lw)),
            };
            let mut above: Option<Vec<tile::Pixels>> = None;
            for (i, row) in rows.iter().enumerate() {
                let decoded = decode_run_row(
                    &pipe,
                    &clip.name,
                    x,
                    [lt, lh, lw, c],
                    (start, latent, pixel),
                    row,
                    sc,
                    (&appended, one_fire),
                )
                .await?;
                let (size, before) = ((shape.0, shape.1), above.as_deref());
                let keep = |tile: &tile::Pixels, kept| stitched.put(tile, kept);
                let made = match (ramps, &space) {
                    (Some(ramps), _) => Ok(ramps.blend_row_into(row, before, decoded, size, keep)),
                    (None, Some(space)) => Ok(tile::blend_row_into(
                        space, row, before, decoded, size, keep,
                    )),
                    (None, None) => Err(decoded),
                };
                match made {
                    Ok(made) => {
                        above = rows.get(i + 1).map(|below| {
                            let blend = below.first().map_or(0, |t| t.blend_top as usize);
                            made.iter().map(|t| t.last_rows(blend)).collect()
                        });
                    }
                    Err(decoded) => {
                        let run = decoded.first().ok_or("a run decoded no pixels")?;
                        let kept = tile::Kept {
                            top: 0,
                            left: 0,
                            rows: shape.0,
                            cols: shape.1,
                        };
                        stitched.put(run, kept);
                    }
                }
            }
            stitched.end();
        }
        pipe.close();
        let frames =
            inferlet::frames::Frames::from_rgb8(&stitched.finish(), width, height, frames, fps)?;
        return Ok(Clip {
            frames,
            sound,
            smaller,
            said,
            reply: req.reply,
        });
    }
    // Past what one fire of the decode seats, a clip its meta states tiled
    // is decoded a tile at a time, as its release tiles it: at the
    // release's tile, not the largest the fire seats as a picture's is
    // ([`tile::Tiling::seated`]), since each tile's decode keeps its causal
    // state across the clip's frames, and that state's seat is not yet
    // known to grow with the tile.
    let widest = plan.iter().map(|&(latent, _)| latent).max().unwrap_or(1);
    let tiling =
        tiling.filter(|t| t.always || one_fire.is_some_and(|most| widest * lh * lw > most));
    if let Some(tiling) = tiling {
        if let Some(refused) = crate::decode_refusal(Some(tiling), one_fire, widest, lh * lw) {
            return Err(refused.into());
        }
        // Its frames finished as 8 bits a row of tiles at a time; of a row
        // only what the row below it blends from kept.
        let size = (height as usize, width as usize);
        let mut finished = tile::Finished::new(frames as usize, size);
        let mut above: Option<Vec<tile::Pixels>> = None;
        let rows = tiling.tiles(lh, lw);
        for (at, row) in rows.iter().enumerate() {
            let mut decoded = Vec::with_capacity(row.len());
            for &t in row {
                // Each tile its own decode, its state from none.
                let ws = WorkingSet::new();
                let sets: Vec<WorkingSet> =
                    (0..appended.len()).map(|_| WorkingSet::new()).collect();
                let j = Channel::new([1], dtype::u32).queued();
                let mut values = Vec::new();
                for (i, &(latent, pixel)) in plan.iter().enumerate() {
                    let (pass, pixels) = decode(j, &ws, &sets, t, i == 0, (latent, pixel))?;
                    pass.submit(&pipe)?;
                    values.extend(pixels.take_host::<Vec<f32>>().await?);
                    pixels.release();
                }
                j.release();
                decoded.push(tile::Pixels {
                    frames: frames as usize,
                    height: (t.height * sc) as usize,
                    width: (t.width * sc) as usize,
                    colours: 3,
                    values,
                });
            }
            let keep = |tile: &tile::Pixels, kept| finished.put(tile, kept);
            let made = tile::blend_row_into(&tiling, row, above.as_deref(), decoded, size, keep);
            above = rows.get(at + 1).map(|below| {
                let blend = below.first().map_or(0, |t| t.blend_top as usize);
                made.iter().map(|t| t.last_rows(blend)).collect()
            });
        }
        pipe.close();
        let frames =
            inferlet::frames::Frames::from_rgb8(&finished.rgb8, width, height, frames, fps)?;
        return Ok(Clip {
            frames,
            sound,
            smaller,
            said,
            reply: req.reply,
        });
    }
    let ws = WorkingSet::new();
    let sets: Vec<WorkingSet> = (0..appended.len()).map(|_| WorkingSet::new()).collect();
    let whole = tile::Tile {
        top: 0,
        left: 0,
        height: lh,
        width: lw,
        blend_top: 0,
        blend_left: 0,
        keep_height: lh * sc,
        keep_width: lw * sc,
    };
    let j = Channel::new([1], dtype::u32).queued();
    let mut head = Some(decode(j, &ws, &sets, whole, true, plan[0])?);
    let rest = (plan.get(1))
        .map(|&p| decode(j, &ws, &sets, whole, false, p))
        .transpose()?;
    let mut parts = Vec::with_capacity(plan.len());
    for (i, &(_, pixel)) in plan.iter().enumerate() {
        let (pass, pixels) = match (&rest, &head) {
            (Some(rest), _) if i > 0 => rest,
            (_, Some(head)) => head,
            _ => return Err("a clip's decode has no pass to fire".into()),
        };
        pass.submit(&pipe)?;
        parts.push(pixels.take_frames(width, height, pixel, fps)?);
        // The first pass's program goes before the others' binds: beside the
        // decoder's state the pool may hold one of the two.
        if rest.is_some()
            && let Some((_, pixels)) = head.take()
        {
            pixels.release();
        }
    }
    pipe.close();
    j.release();
    let frames = Frames::concat(&parts.iter().collect::<Vec<_>>())?;
    Ok(Clip {
        frames,
        sound,
        smaller,
        said,
        reply: req.reply,
    })
}

/// The host room a pass's pixels take at most, where more than one tile's are
/// read out in it: an engine lays a tile's pass its room, not a row of them.
const PIXELS_A_PASS: u64 = 256 << 20;

/// The tiles one pass reads out, each `pixels` of three colours as f32: as
/// many as [`PIXELS_A_PASS`] holds, one where it holds none.
fn tiles_a_pass(pixels: u64) -> u32 {
    u32::try_from(PIXELS_A_PASS / (pixels * 12).max(1)).map_or(u32::MAX, |n| n.max(1))
}

/// A row of tiles (`row`) of one run of a clip's latent `x` (`[lt, lh, lw,
/// c]`): its latent frames `start..start + latent`, the clip's last
/// repeated past its end, read out as `pixel` frames a tile, as many tiles a
/// fire of `vae.decode` (on the clip's `stream`) as the load seats it
/// (`one_fire`, latents), each in its own group beside the rows its decode
/// appends (`appended`). A run is a clip of its own: its causal start is its
/// first latent frame. Each tile's pixels, `pixel` frames of its extent at
/// `sc` pixels a latent.
#[allow(clippy::too_many_arguments)]
async fn decode_run_row(
    pipe: &Pipeline,
    stream: &str,
    x: Channel,
    [lt, lh, lw, c]: [u32; 4],
    (start, latent, pixel): (u32, u32, u32),
    row: &[tile::Tile],
    sc: u32,
    (appended, one_fire): (&[(String, u32)], Option<u32>),
) -> std::result::Result<Vec<tile::Pixels>, Failed> {
    let per = 1 + appended.len() as u32;
    let beside: u32 = appended.iter().map(|(_, n)| n).sum();
    let each = row
        .first()
        .map_or(1, |t| latent * t.height * t.width + beside);
    let seats = one_fire.map_or(row.len() as u32, |most| (most / each).max(1));
    let fits = row.first().map_or(1, |t| {
        let frame = u64::from(t.height * sc) * u64::from(t.width * sc);
        seats.min(tiles_a_pass(frame * u64::from(pixel)))
    });
    let mut decoded = Vec::with_capacity(row.len());
    for chunk in row.chunks(fits as usize) {
        let pass = ForwardPass::new();
        let (mut ids, mut indptr) = (Vec::new(), vec![0u32]);
        let mut parts = Vec::with_capacity(chunk.len());
        let mut outs = Vec::with_capacity(chunk.len());
        for (k, t) in chunk.iter().enumerate() {
            let first = k as u32 * per;
            on(&pass, first, "vae.decode", stream)?;
            if !appended.is_empty() {
                pass.group(first, k as u32)?;
                indptr.push(indptr[indptr.len() - 1]);
                for (i, (name, n)) in appended.iter().enumerate() {
                    let at = first + 1 + i as u32;
                    on(&pass, at, "vae.decode", name)?;
                    pass.group(at, k as u32)?;
                    ids.extend(0..*n as i32);
                    indptr.push(indptr[indptr.len() - 1] + n);
                }
            }
            let (th, tw) = (t.height, t.width);
            // The run's cells of the tile, by index: a seed the prologue
            // reads.
            let cells = Channel::from(
                (0..latent)
                    .flat_map(|f| {
                        let at = (start + f).min(lt - 1);
                        (t.top..t.top + th).flat_map(move |y| {
                            (t.left..t.left + tw).map(move |x| (at * lh + y) * lw + x)
                        })
                    })
                    .collect::<Vec<u32>>(),
            );
            let part = Channel::new([latent, th, tw, c], dtype::f32).queued();
            pass.input(first, "latents", &part)?;
            parts.push((part, cells, [th, tw]));
            let rows = pixel * th * sc * tw * sc;
            outs.push((first, rows, Channel::new([rows, 3], dtype::f32)));
        }
        if !appended.is_empty() {
            pass.embed(&Channel::from(ids), &Channel::from(indptr))?;
        }
        let seeds = parts.clone();
        pass.prologue(move || {
            for (part, cells, [th, tw]) in &seeds {
                part.put(reshape(
                    gather(reshape(x.read(), [lt * lh * lw, c]), cells.read()),
                    [latent, *th, *tw, c],
                ));
            }
        });
        let reads = outs.clone();
        let taken: Vec<Channel> = parts.iter().map(|(part, _, _)| *part).collect();
        pass.epilogue(move || {
            for part in &taken {
                part.take();
            }
            for (lane, rows, pixels) in &reads {
                pixels.put(intrinsics::output_rows(*lane, "pixels", *rows));
            }
        });
        pass.submit(pipe)?;
        for ((_, _, pixels), (_, cells, [th, tw])) in outs.into_iter().zip(parts) {
            let values = pixels.take_host::<Vec<f32>>().await?;
            decoded.push(tile::Pixels {
                frames: pixel as usize,
                height: (th * sc) as usize,
                width: (tw * sc) as usize,
                colours: 3,
                values,
            });
            pixels.release();
            cells.release();
        }
    }
    Ok(decoded)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A row of small tiles is read out in one pass, and of tiles whose runs
    /// take more than a pass's room each in a pass of its own.
    #[test]
    fn a_pass_reads_out_the_tiles_its_room_holds() {
        assert_eq!(tiles_a_pass(256 * 256), 341, "tiles of a picture");
        assert_eq!(tiles_a_pass(65 * 256 * 256), 5);
        assert_eq!(tiles_a_pass(73 * 768 * 512), 1, "a run past the room alone");
    }

    /// A run shorter than the latents a pass decodes at the least is
    /// decoded at that least, its last latent repeated, and reads out the
    /// pixel frames of its own latents alone, as a whole clip's pass does.
    #[test]
    fn a_run_shorter_than_a_pass_reads_out_its_own_frames() {
        let grid = FrameGrid {
            first_frames: 1,
            first_latents: 1,
            frame_period: 4,
            latent_period: 1,
        };
        assert_eq!(grid.run_pass(2, 4), (4, 5), "two latents in a pass of four");
        assert_eq!(
            grid.run_pass(5, 4),
            (5, 17),
            "a run past the least is its own"
        );
        assert_eq!(grid.run_pass(1, 0), (1, 1), "one latent, one frame");
        let (latent, pixel) = grid.run_pass(2, 4);
        assert_eq!(
            decode_passes(false, 2, pixel, grid, 4),
            vec![(latent, pixel)],
            "the run is decoded as a clip of its latents is"
        );
    }

    /// A clip's sound is the meta's to state: none stated, none decoded;
    /// one stated without what decodes it, refused by the key it lacks.
    #[test]
    fn a_clips_sound_is_decoded_as_its_meta_states_it_or_not_at_all() {
        assert_eq!(SoundDecode::of(&json!({"latent": {}})), Ok(None));
        let stated = json!({"latent": {"sound": {
            "stream": "audio", "reading": "audio.decode", "output": "audio",
            "rate": 24000, "channels": 2,
        }}});
        assert_eq!(
            SoundDecode::of(&stated),
            Ok(Some(SoundDecode {
                stream: "audio".into(),
                reading: "audio.decode".into(),
                output: "audio".into(),
                rate: 24000,
                channels: 2,
                tracks: 1,
            }))
        );
        for (key, bad) in [("reading", json!(null)), ("rate", json!(0))] {
            let mut meta = stated.clone();
            meta["latent"]["sound"][key] = bad;
            let why = SoundDecode::of(&meta).unwrap_err();
            assert!(why.contains(&format!("`{key}`")), "{key}: {why}");
        }
    }

    /// A sound of a stream of several tracks (MiniMax H3's stereo: 40
    /// rows a second a track, the left's then the right's, each decoded
    /// alone) is decoded a frame of its tracks a latent row: each frame's
    /// rows the left's then the right's,
    /// never a track's row beside its own next; its rows refused by name
    /// where its tracks don't share them. A stream of one track (LTX-2's)
    /// reads as it did.
    #[test]
    fn a_sound_of_tracks_is_decoded_a_frame_of_them_a_row() {
        let meta = |channels: Value| {
            json!({"latent": {
                "stream_channels": channels,
                "sound": {
                    "stream": "audio", "reading": "sound.decode", "output": "wave",
                    "rate": 32000, "channels": 2,
                },
            }})
        };
        let stereo = SoundDecode::of(&meta(json!({"audio": 2})))
            .unwrap()
            .unwrap();
        assert_eq!(stereo.tracks, 2);
        assert_eq!(stereo.track_rows(80), Ok(40));
        let why = stereo.track_rows(81).unwrap_err();
        assert!(why.contains("`audio`") && why.contains("81"), "{why}");
        // Frame `t` reads the left's row `t`, then the right's (row
        // `rows + t`): three frames of two tracks.
        let rows = |frames: u32, tracks: u32| -> Vec<u32> {
            (0..frames * tracks)
                .map(|r| by_frame(r, (frames, tracks)))
                .collect()
        };
        assert_eq!(rows(3, 2), [0, 3, 1, 4, 2, 5]);
        assert_eq!(rows(3, 1), [0, 1, 2]);
        // Another stream's channels, or none stated, leave it one track.
        for channels in [json!({"latents": 2}), json!(null)] {
            let one = SoundDecode::of(&meta(channels.clone())).unwrap().unwrap();
            assert_eq!((one.tracks, one.track_rows(81)), (1, Ok(81)), "{channels}");
        }
        let why = SoundDecode::of(&meta(json!({"audio": 0}))).unwrap_err();
        assert!(why.contains("`latent.stream_channels`"), "{why}");
    }

    /// One clip a request: `n` 1, or none, passes; more is refused by name.
    #[test]
    fn more_than_one_clip_a_request_is_refused_by_name() {
        for n in [json!(null), json!(1)] {
            assert!(parse(&json!({"prompt": "x", "n": n})).is_ok(), "{n}");
        }
        let why = parse(&json!({"prompt": "x", "n": 2})).unwrap_err();
        assert_eq!(why.body["error"]["param"], "n");
    }

    #[test]
    fn a_clip_plays_at_one_rate_its_release_takes() {
        // A release stating no rates takes any; one asked for none plays at
        // the model's, else the default.
        assert_eq!(clip_fps(Some(30.0), Some(24.0), &[]).ok(), Some(30.0));
        assert_eq!(clip_fps(None, Some(25.0), &[]).ok(), Some(25.0));
        assert_eq!(clip_fps(None, None, &[]).ok(), Some(DEFAULT_FPS));
        // A release playing at 24 alone (minimax_h3): 24 and none pass,
        // another is the request's to fix.
        assert_eq!(clip_fps(Some(24.0), Some(24.0), &[24.0]).ok(), Some(24.0));
        assert_eq!(clip_fps(None, Some(24.0), &[24.0]).ok(), Some(24.0));
        let why = clip_fps(Some(30.0), Some(24.0), &[24.0]).unwrap_err();
        assert_eq!(why.body["error"]["param"], "fps");
        assert!(
            why.body["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("24 fps alone, not 30"))
        );
    }

    #[test]
    fn a_stereo_stream_takes_whole_rows_a_channel_for_the_clips_duration() {
        // H3: 40 latents a second a channel at 24 fps, two channels packed
        // one after the other; 56 frames are 93.3 latents, 93 a channel.
        assert_eq!(stream_rows(40.0, 2, 56, 24.0), 186);
        assert_eq!(stream_rows(40.0, 0, 56, 24.0), 93, "one channel by default");
        assert_eq!(stream_rows(40.0, 2, 9, 24.0), 30);
        // LTX-2: 25 latents a second at 24 fps; 9 frames are 9.375, 9.
        assert_eq!(stream_rows(25.0, 1, 9, 24.0), 9);
        assert_eq!(stream_rows(25.0, 1, 17, 24.0), 18);
        // At a half, the even row, as the release's `round` takes it: 9
        // frames at 10 fps are 22.5 latents, 22 (not 23).
        assert_eq!(stream_rows(25.0, 1, 9, 10.0), 22);
        assert_eq!(stream_rows(25.0, 1, 7, 10.0), 18, "17.5 is 18");
    }

    #[test]
    fn a_stream_longer_than_its_lane_reads_is_a_400_naming_frames_and_fps() {
        // LTX-2's longest clip at 24 fps: 257 frames are 267.7 latents, 268,
        // within the 500 its lanes read; at 10 fps the same frames are 642.
        let at = |fps| stream_rows(25.0, 1, 257, fps);
        let named = ("denoise", "audio", "audio");
        assert!(stream_rows_refusal(named, at(24.0), 500, (257, 24.0)).is_none());
        assert_eq!(at(10.0), 642);
        let refused = stream_rows_refusal(named, at(10.0), 500, (257, 10.0))
            .expect("642 rows past 500 are refused");
        assert_eq!((refused.status, refused.param()), (400, Some("frames")));
        let why = refused.message();
        for said in [
            "257 `frames` at 10 `fps` make 642 rows of `audio`",
            "`denoise` reads at most 500",
            "fewer `frames` or a higher `fps`",
        ] {
            assert!(why.contains(said), "{why}");
        }
    }

    #[test]
    fn a_size_the_encoder_takes_not_is_a_400_naming_size_and_the_sizes_it_takes() {
        // An encoder answering 145x49 to 4096x4096, a program's grid of 32.
        let bounds = Encodes::Within(inferlet::frames::FrameBounds {
            min_width: 145,
            min_height: 49,
            max_width: 4096,
            max_height: 4096,
        });
        assert!(encoder_refusal(&bounds, (160, 64), 32).is_none());
        assert!(
            encoder_refusal(&Encodes::Any, (64, 64), 32).is_none(),
            "no bounds, any size"
        );
        for (size, said) in [((64, 64), "64x64"), ((4128, 64), "4128x64")] {
            let refused = encoder_refusal(&bounds, size, 32).expect("refused");
            assert_eq!((refused.status, refused.param()), (400, Some("size")));
            let why = refused.message();
            for part in [
                "from 145x49 to 4096x4096",
                &format!("{said} is not among them"),
                "at least 160x64 and at most 4096x4096",
                "`y4m` or `png`",
            ] {
                assert!(why.contains(part), "{why}");
            }
        }
    }

    /// A server that encodes no `mp4` at all (a browser's) cannot serve one
    /// at any size: the 501 of what the deployment cannot serve, by the
    /// host's own reason, not a server failure.
    #[test]
    fn an_mp4_where_the_server_encodes_none_is_unservable_by_its_reason() {
        let none = Encodes::Nothing("the browser's encodes none. Encode `y4m`".to_string());
        let refused = encoder_refusal(&none, (512, 320), 32).expect("refused");
        assert_eq!((refused.status, refused.param()), (501, None));
        assert!(
            refused.message().contains("the browser's encodes none"),
            "{}",
            refused.message()
        );
    }

    #[test]
    fn a_request_names_its_prompt_and_may_name_its_clip() {
        let req = parse(&json!({"prompt": "an apple", "size": "512x320", "frames": 17})).unwrap();
        assert_eq!((req.width, req.height, req.frames), (512, 320, Some(17)));
        assert_eq!(req.reply, Reply::Mp4);
        let req =
            parse(&json!({"prompt": "an apple", "width": 640, "response_format": "png"})).unwrap();
        assert_eq!((req.width, req.height), (640, DEFAULT_SIZE.1));
        assert_eq!(req.reply, Reply::Png);
        // (a clip naming none of its size is drawn at what is seated of its
        // default; one naming any of it, as asked)
        assert!(req.sized);
        // (a request's own size, steps and guidance over its release's)
        let stated = crate::Sampling {
            steps: Some(8),
            guidance: Some(3.0),
            size: Some((960, 544)),
            frames: None,
            least_frames: None,
        };
        assert_eq!(clip_size(&req, stated), (640, DEFAULT_SIZE.1));
        let named = parse(&json!({"prompt": "a", "steps": 4, "guidance": 1.5})).unwrap();
        for (key, past) in [("guidance", 1e39), ("guidance", 101.0), ("fps", 1e39)] {
            let refused = parse(&json!({"prompt": "a", key: past})).unwrap_err();
            assert_eq!(
                (refused.status, refused.param()),
                (400, Some(key)),
                "{past}"
            );
        }
        assert_eq!(clip_sampling(&named, stated).ok(), Some((4, 1.5)));
        assert_eq!(clip_size(&named, stated), (960, 544));
        assert_eq!(
            clip_sampling(&named, crate::Sampling::default()).ok(),
            Some((4, 1.5))
        );
        let bare = parse(&json!({"prompt": "a"})).unwrap();
        assert_eq!(clip_sampling(&bare, stated).ok(), Some((8, 3.0)));
        assert_eq!(clip_size(&bare, crate::Sampling::default()), DEFAULT_SIZE);
        assert!(clip_sampling(&bare, crate::Sampling::default()).is_err());
        // (a clip guided past 1 runs its negative beside it; at 0.5 its prompt
        // alone, one pass, as at 1)
        let cfg = model::Guidance::Cfg;
        assert_eq!(clip_cfg(cfg, 0.5, &[]).ok(), Some(false));
        assert_eq!(clip_cfg(cfg, 0.5, &[]).ok(), clip_cfg(cfg, 1.0, &[]).ok());
        assert_eq!(clip_cfg(cfg, 1.5, &[]).ok(), Some(true));
        assert_eq!(clip_cfg(cfg, 4.0, &[4.0, 3.0]).ok(), Some(true));
        assert!(clip_cfg(model::Guidance::Unguided, 0.5, &[]).is_err());
        let plain = parse(&json!({"prompt": "an apple", "frames": 81})).unwrap();
        assert_eq!(
            (plain.width, plain.height, plain.sized),
            (DEFAULT_SIZE.0, DEFAULT_SIZE.1, false)
        );
        for (body, param) in [
            (json!({}), "prompt"),
            (json!({"prompt": "a", "size": "big"}), "size"),
            (json!({"prompt": "a", "fps": 0}), "fps"),
            (
                json!({"prompt": "a", "response_format": "gif"}),
                "response_format",
            ),
        ] {
            let why = format!("{:?}", parse(&body).unwrap_err());
            assert!(why.contains(param), "{body}: {why}");
        }
    }

    #[test]
    fn a_stream_of_a_latent_of_its_own_is_a_sample_beside_the_clip() {
        use InputAxis::{Lane, Row, Voxel};
        let clip = [3, 16, 16];
        // The clip: `latents` of voxels, its velocity the model's.
        let video = sample_of(
            "latents",
            &[("latents", Voxel, 24), ("timestep", Lane, 1)],
            &["velocity"],
            clip,
            None,
            BESIDE_A_CLIP,
        );
        assert_eq!(
            video,
            Ok(Some(Sample {
                input: "latents".into(),
                shape: Shape::Clip([3, 16, 16, 24]),
                velocity: "velocity".into(),
            }))
        );
        // A joint model's audio: rows of its own latent, named for its
        // stream, its velocity its own, as many rows as the model states
        // the clip's duration takes.
        let inputs = [("audio", Row, 32), ("timestep", Lane, 1)];
        let audio = sample_of(
            "audio",
            &inputs,
            &["audio.velocity"],
            clip,
            Some(90),
            BESIDE_A_CLIP,
        );
        assert_eq!(
            audio,
            Ok(Some(Sample {
                input: "audio".into(),
                shape: Shape::Rows([90, 32]),
                velocity: "audio.velocity".into(),
            }))
        );
        assert_eq!(Shape::Rows([90, 32]).rows_and_width(), (90, 32));
        assert_eq!(Shape::Clip([3, 16, 16, 24]).rows_and_width(), (768, 24));
        let unstated = sample_of(
            "audio",
            &inputs,
            &["audio.velocity"],
            clip,
            None,
            BESIDE_A_CLIP,
        );
        assert!(
            unstated
                .is_err_and(|e| e.contains("beside the clip") && e.contains("latent.stream_rates"))
        );
        // Beside a picture, the key its refusal names is the caller's.
        let beside = ("a picture", "latent.stream_rows");
        let unstated = sample_of("audio", &inputs, &["audio.velocity"], clip, None, beside);
        assert!(
            unstated
                .is_err_and(|e| e.contains("beside a picture") && e.contains("latent.stream_rows"))
        );
        // A stream reading a value of its own name and stepping none of it
        // conditions the samples; so does the prompt's.
        let reference = sample_of(
            "reference",
            &[("reference", Voxel, 24), ("timestep", Lane, 1)],
            &[],
            clip,
            None,
            BESIDE_A_CLIP,
        );
        assert_eq!(reference, Ok(None));
        let context = sample_of(
            "context",
            &[("context", Row, 5120)],
            &[],
            clip,
            None,
            BESIDE_A_CLIP,
        );
        assert_eq!(context, Ok(None));
    }

    #[test]
    fn a_stream_conditioning_on_what_nothing_makes_is_left_out() {
        let made = |name: &str| name == "context";
        // A clip asked of a prompt alone: no reference frames.
        assert!(left_out(
            "reference",
            false,
            &["reference", "timestep"],
            made
        ));
        // The prompt's stream, and the samples, are kept.
        assert!(!left_out("context", false, &["context"], made));
        assert!(!left_out("audio", true, &["audio", "timestep"], made));
        assert!(!left_out("latents", true, &["latents", "timestep"], made));
        // A stream reading another value nothing makes is not left out: the
        // sampler refuses it by name.
        assert!(!left_out("extra", false, &["mask", "timestep"], made));
    }

    /// wan2's grid: a latent frame its first frame, then one each 4.
    const WAN: FrameGrid = FrameGrid {
        first_frames: 1,
        first_latents: 1,
        frame_period: 4,
        latent_period: 1,
    };

    #[test]
    fn a_stateful_vae_decodes_a_period_a_pass_a_stateless_one_the_clip() {
        assert_eq!(
            decode_passes(true, 5, 17, WAN, 0),
            [(1, 1), (1, 4), (1, 4), (1, 4), (1, 4)]
        );
        assert_eq!(decode_passes(false, 5, 17, WAN, 0), [(5, 17)]);
        assert_eq!(decode_passes(true, 1, 1, WAN, 0), [(1, 1)]);
        // A decode stating 7 latent frames is handed 7 of a clip of 3 (its
        // last repeated) and reads the clip's own 9 pixel frames; a clip of
        // 7 or more is handed as it is, and a stateful decode ignores it.
        assert_eq!(decode_passes(false, 3, 9, WAN, 7), [(7, 9)]);
        assert_eq!(decode_passes(false, 8, 29, WAN, 7), [(8, 29)]);
        assert_eq!(decode_passes(true, 3, 9, WAN, 7), [(1, 1), (1, 4), (1, 4)]);
    }

    #[test]
    fn a_decode_past_its_stated_limits_is_refused_by_the_fact() {
        assert!(within_decode(99, 4096, 4096, None, None).is_ok());
        assert!(within_decode(7, 256, 256, Some(7), Some(256)).is_ok());
        let why = format!(
            "{:?}",
            within_decode(8, 256, 256, Some(7), Some(256)).unwrap_err()
        );
        assert!(why.contains("latent.decode_frames"), "{why}");
        let why = format!(
            "{:?}",
            within_decode(7, 320, 256, Some(7), Some(256)).unwrap_err()
        );
        assert!(why.contains("latent.decode_pixels"), "{why}");
    }

    #[test]
    fn a_decode_carries_the_rows_its_model_states_in_their_own_streams() {
        let named = |pairs: &[(&str, u32)]| -> Vec<(String, u32)> {
            pairs.iter().map(|&(s, n)| (s.to_string(), n)).collect()
        };
        assert_eq!(decode_streams(Vec::new(), |_| false), Ok(Vec::new()));
        assert_eq!(
            decode_streams(named(&[("registers", 5), ("none", 0)]), |s| s
                == "registers"),
            Ok(named(&[("registers", 5)]))
        );
        let why = decode_streams(named(&[("registers", 5)]), |_| false).unwrap_err();
        assert!(why.contains("`registers`"), "{why}");
    }

    #[test]
    fn a_clip_too_long_names_the_most_frames_that_fit_or_that_none_does() {
        // Wan's grid at 832x480: 30x52 patches a latent frame, beside 512
        // context rows; a fire carries at most `max` rows.
        let grid = FrameGrid {
            first_frames: 1,
            first_latents: 1,
            frame_period: 4,
            latent_period: 1,
        };
        let rows = |k: u32, (w, h): (u32, u32)| grid.at(k).1 * w * h + 512;
        let asked = grid.periods(21); // 81 frames
        let check_of = |max: u32, asked: u32, default: bool| {
            let mut probes = 0;
            let at = (SizeStep { sc: 16, grid: 1 }, (832, 480), (52, 30));
            let refusal = clip_refusal((&grid, 24.0), at, asked, default, |k, size| {
                probes += 1;
                let rows = rows(k, size);
                Ok((rows > max)
                    .then(|| images::rows_fit(rows, rows, max, 0).expect_err("past the fire")))
            });
            (refusal.ok().flatten(), probes)
        };
        let check = |max: u32| check_of(max, asked, false);
        // Fits: no refusal, one check.
        let (refusal, probes) = check(40_000);
        assert!(refusal.is_none());
        assert_eq!(probes, 1);
        // Fits with fewer: the count named is the longest clip that fits,
        // one more period past it does not; a handful of checks.
        let (refusal, probes) = check(20_000);
        let refusal = refusal.expect("81 frames past 20000 rows");
        assert_eq!((refusal.status, refusal.param()), (400, Some("frames")));
        assert!(
            (refusal.message()).contains("at most 45 frames at 832x480 and 24 `fps`"),
            "{}",
            refusal.message()
        );
        assert!(
            refusal.message().contains("this one is 81"),
            "{}",
            refusal.message()
        );
        assert!(rows(grid.periods(12), (52, 30)) <= 20_000);
        assert!(rows(grid.periods(13), (52, 30)) > 20_000);
        assert!(probes <= 7, "{probes} checks");
        // Fits none: the size is to blame, no count named; the largest
        // size in its shape the shortest clip fits at is, in pixels: 29x16
        // patches of 16 pixels (464 rows and the context's 512), as 30x17
        // (510) are past 1000.
        let (refusal, _) = check(1_000);
        let refusal = refusal.expect("not even one frame");
        assert_eq!((refusal.status, refusal.param()), (400, Some("size")));
        for said in ["no clip of 832x480 fits", "at most 464x256 in this shape"] {
            assert!(refusal.message().contains(said), "{}", refusal.message());
        }
        // Naming no length, cut to 17 frames at least: past that it names the
        // size they fit at, 38x21 patches (3990 rows and the context's), and
        // the frames that fit at its own; at none, the size alone.
        let (refusal, _) = check_of(4_502, grid.periods(5), true);
        let refusal = refusal.expect("17 frames past 4502 rows");
        assert_eq!((refusal.status, refusal.param()), (400, Some("size")));
        for said in [
            "at most 5 at 832x480",
            "at most 608x336, which it draws 17 frames at",
            "at most 5 `frames`",
        ] {
            assert!(refusal.message().contains(said), "{}", refusal.message());
        }
        let (refusal, _) = check_of(2_000, grid.periods(5), true);
        let refusal = refusal.expect("not even one frame");
        assert!(
            refusal.message().contains("not even its shortest, of 17"),
            "{}",
            refusal.message()
        );
        // Fits none at any size: memory would, no size named.
        let (refusal, _) = check(500);
        let refusal = refusal.expect("not even one patch");
        assert_eq!((refusal.status, refusal.param()), (400, Some("size")));
        for said in ["serves no clip", "budget_device", "not a smaller `size`"] {
            assert!(refusal.message().contains(said), "{}", refusal.message());
        }
    }

    #[test]
    fn a_clip_naming_no_length_is_as_much_of_its_default_as_fits() {
        // Wan's 81 frames at 832x480 (1560 tokens a latent frame) beside 512
        // context rows, and MiniMax-H3's 124 at 1344x768 (1008).
        let h3 = FrameGrid {
            first_frames: 5,
            first_latents: 2,
            frame_period: 17,
            latent_period: 5,
        };
        for (grid, default, least, frame, seats, frames) in [
            (WAN, 81, 17, 1560, 33_272, Some(81)),
            (WAN, 81, 17, 1560, 33_271, Some(77)),
            (WAN, 81, 17, 1560, 20_000, Some(45)),
            (WAN, 81, 17, 1560, 8_312, Some(17)),
            // (fewer than its shortest, though a still fits)
            (WAN, 81, 17, 1560, 8_311, None),
            (WAN, 81, 17, 1560, 2_071, None),
            (h3, 124, 22, 1008, 37 * 1008 + 512, Some(124)),
            (h3, 124, 22, 1008, 37 * 1008 + 511, Some(107)),
            (h3, 124, 22, 1008, 7 * 1008 + 512, Some(22)),
            (h3, 124, 22, 1008, 7 * 1008 + 511, None),
        ] {
            let periods = |frames| grid.periods(grid.clip(Some(frames)).expect("a clip").1);
            let drawn = most_drawn(periods(default), periods(least), |k| {
                Ok(grid.at(k).1 * frame + 512 <= seats)
            });
            assert_eq!(
                drawn.ok().flatten().map(|k| grid.at(k).0),
                frames,
                "{default} frames in {seats} rows"
            );
        }
    }

    #[test]
    fn a_clip_is_cut_then_shrunk_only_where_it_names_neither() {
        // Wan's grid at 832x480, 52x30 patches a latent frame beside 512
        // context rows; 81 frames, 17 the fewest of one naming none.
        let clip = |seats: u32, frames: Option<u32>, sized: bool| {
            let periods = |frames| WAN.periods(WAN.clip(Some(frames)).expect("a clip").1);
            let least = frames.is_none().then(|| periods(17));
            let at = (SizeStep { sc: 16, grid: 1 }, (832, 480), (52, 30));
            let asked = periods(frames.unwrap_or(81));
            drawn_at((&WAN, 24.0), at, asked, least, sized, |k, (w, h)| {
                let rows = WAN.at(k).1 * w * h + 512;
                Ok((rows > seats)
                    .then(|| images::rows_fit(rows, rows, seats, 0).expect_err("past the fire")))
            })
            .ok()
            .expect("the clip is checked")
            .map(|(k, (w, h))| (WAN.at(k).0, w * 16, h * 16))
            .map_err(|refused| {
                (
                    refused.param().map(String::from),
                    refused.message().to_owned(),
                )
            })
        };
        let whole = 81 / 4 * 1560 + 1560 + 512;
        for sized in [false, true] {
            assert_eq!(clip(whole, None, sized), Ok((81, 832, 480)));
            assert_eq!(clip(whole, Some(81), sized), Ok((81, 832, 480)));
            // cut, its size kept
            assert_eq!(clip(20_000, None, sized), Ok((45, 832, 480)));
            assert_eq!(clip(8_312, None, sized), Ok((17, 832, 480)));
        }
        // past its shortest: the size shrinks where none is named
        assert_eq!(clip(4_502, None, false), Ok((17, 608, 336)));
        let (param, why) = clip(4_502, None, true).expect_err("its size is named");
        assert_eq!(param.as_deref(), Some("size"));
        assert!(
            why.contains("at most 608x336, which it draws 17 frames"),
            "{why}"
        );
        // a named length is never cut: its size shrinks, or it is refused
        let (frames, width, height) = clip(20_000, Some(81), false).expect("a smaller size");
        assert_eq!(frames, 81);
        assert!(width < 832 && height < 480, "{width}x{height}");
        let (param, why) = clip(20_000, Some(81), true).expect_err("both are named");
        assert_eq!(param.as_deref(), Some("frames"));
        assert!(why.contains("at most 45 frames at 832x480"), "{why}");
    }

    /// Wan 2.2 5B's denoiser seats 111616 latents a clip where its default
    /// fits, 121 frames of 1280x704: a longer one is refused by its length,
    /// naming the longest drawn, not by the host's voxels.
    #[test]
    fn a_clip_longer_than_its_denoiser_seats_names_the_longest_drawn() {
        let drawn = |size: (u32, u32), frames, sized| {
            let at = (
                SizeStep { sc: 16, grid: 2 },
                size,
                (size.0 / 16, size.1 / 16),
            );
            let asked = WAN.periods(WAN.clip(Some(frames)).expect("a clip").1);
            drawn_at((&WAN, 24.0), at, asked, None, sized, |k, (w, h)| {
                Ok(seat_refusal(Some(111_616), WAN.at(k).1 * w * h))
            })
            .ok()
            .expect("the clip is checked")
            .map(|(k, at)| (WAN.at(k).0, at))
        };
        assert_eq!(drawn((1280, 704), 121, true).ok(), Some((121, (80, 44))));
        let refused = drawn((1280, 704), 961, true).expect_err("past its seats");
        assert_eq!(refused.param(), Some("frames"));
        let why = refused.message();
        assert!(why.contains("at most 121 frames at 1280x704"), "{why}");
        // (a smaller size takes a longer clip)
        assert_eq!(drawn((640, 352), 481, true).ok(), Some((481, (40, 22))));
        assert!(seat_refusal(None, u32::MAX).is_none());
    }

    #[test]
    fn a_clip_its_untiled_decode_cannot_seat_is_refused_by_the_size_it_draws() {
        // wan2 ti2v_5b: no decode tile stated, one fire of its decode seats
        // 3520 latents; 1280x1280 at 16 pixels a latent is 80x80 (6400).
        // Refused before any step, naming the largest square it decodes
        // whole: 59x59 (3481) latents, 944x944.
        let grid = FrameGrid {
            first_frames: 1,
            first_latents: 1,
            frame_period: 4,
            latent_period: 1,
        };
        let at = (SizeStep { sc: 16, grid: 1 }, (1280, 1280), (80, 80));
        let refusal = clip_refusal((&grid, 24.0), at, grid.periods(21), false, |_, (w, h)| {
            Ok(crate::decode_refusal(None, Some(3520), 1, w * h))
        })
        .ok()
        .flatten()
        .expect("6400 latents past a 3520 seat");
        assert_eq!((refusal.status, refusal.param()), (400, Some("size")));
        assert!(
            refusal.message().contains("at most 944x944 in this shape"),
            "{}",
            refusal.message()
        );
        // Within the seat, a frame at a time: drawn.
        assert!(crate::decode_refusal(None, Some(3520), 1, 3520).is_none());
        // Three latent frames a pass decoded whole: 3 x 1200 past 3520.
        let said = crate::decode_refusal(None, Some(3520), 3, 1200).map(|r| r.message().to_owned());
        assert_eq!(
            said.as_deref(),
            Some(
                "this deployment seats 3520 latents a decode, less than 3 frames of 1200, decoded whole"
            )
        );
    }

    #[test]
    fn a_clip_off_its_grid_names_only_the_sizes_beside_it_that_are_drawn() {
        // A grid of 2 latents of 8 pixels; a fire seating `seat` latents a
        // frame. 840x472 is 105x59 latents: 832x464 and 848x480 beside it.
        let grid = FrameGrid {
            first_frames: 1,
            first_latents: 1,
            frame_period: 4,
            latent_period: 1,
        };
        let step = SizeStep { sc: 8, grid: 2 };
        let said = |seat: u32| {
            clip_refusal(
                (&grid, 24.0),
                (step, (840, 472), (105, 59)),
                0,
                false,
                |_, (w, h)| {
                    assert!(w % 2 == 0 && h % 2 == 0, "{w}x{h} off the grid");
                    Ok((w * h > seat).then(|| invalid("past the seat", "size")))
                },
            )
            .ok()
            .flatten()
            .map(|r| r.message().to_owned())
            .expect("off its grid")
        };
        assert!(said(1_000_000).ends_with("ask for a `size` of 832x464 or 848x480"));
        assert!(said(104 * 58).ends_with("ask for a `size` of 832x464"));
        // Neither: the largest drawn in its shape, not a neighbour.
        let none = said(2000);
        assert!(none.contains("at most "), "{none}");
        assert!(!none.contains("ask for a `size` of 832x464"), "{none}");
        assert!(!none.contains("848x480"), "{none}");
    }

    #[test]
    fn a_clip_past_what_a_u32_counts_is_refused_not_wrapped() {
        // 4·(2^32/4) frames past the first: the frame count wraps.
        let refused = WAN.clip(Some(u32::MAX)).expect_err("past a u32");
        assert_eq!((refused.status, refused.param()), (400, Some("frames")));
        assert_eq!(WAN.clip(Some(81)).ok(), Some((81, 21)));
        // 21 latent frames of 2^16 x 2^16 latents: past a u32.
        let refused = clip_cells(21, (1 << 16, 1 << 16), (1 << 19, 1 << 19)).expect_err("wraps");
        assert_eq!((refused.status, refused.param()), (400, Some("size")));
        assert_eq!(
            clip_cells(21, (104, 60), (832, 480)).ok(),
            Some(21 * 104 * 60)
        );
    }

    #[test]
    fn a_clip_is_snapped_up_to_its_models_frame_grid() {
        // No grid stated: wan2's, from its first frames and compression.
        let latent = json!({"first_frames": 1, "temporal_compression": 4});
        assert_eq!(FrameGrid::of(Some(&latent), 1, 4), WAN);
        assert_eq!(WAN.clip(Some(17)).unwrap(), (17, 5));
        assert_eq!(WAN.clip(None).unwrap(), (17, 5));
        assert_eq!(WAN.clip(Some(16)).unwrap(), (17, 5));
        assert_eq!(WAN.clip(Some(1)).unwrap(), (1, 1));
        assert!(WAN.clip(Some(0)).is_err());
        // A grid of 17n+5 frames to 5n+2 latent frames.
        let latent = json!({"first_frames": 5, "first_latents": 2, "frame_period": 17,
                            "latent_period": 5});
        let grid = FrameGrid::of(Some(&latent), 5, 4);
        assert_eq!(grid.clip(Some(22)).unwrap(), (22, 7));
        assert_eq!(grid.clip(Some(20)).unwrap(), (22, 7));
        assert_eq!(grid.clip(Some(5)).unwrap(), (5, 2));
        assert_eq!(grid.clip(None).unwrap(), (22, 7));
        assert_eq!(decode_passes(false, 7, 22, grid, 7), [(7, 22)]);
        assert_eq!(decode_passes(true, 7, 22, grid, 0), [(2, 5), (5, 17)]);
    }
}
