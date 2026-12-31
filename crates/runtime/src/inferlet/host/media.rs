pub mod decode;

use super::blob::Blob;
use crate::inferlet::ProcessCtx;
use crate::inferlet::host::pie;
use anyhow::Result;
use media::front::{EncodedSpan, Fault, Rgb8};
use std::sync::{Arc, OnceLock};
use wasmtime::component::Resource;
use wasmtime_wasi::WasiView;

#[derive(Clone)]
pub struct Image {
    pub span: Arc<EncodedSpan>,
}

/// A clip as its model hears it: its log-mel, `[mels][frames]` row-major;
/// and its samples as decoded, at the model's rate, and that hearing, so a
/// span of them is heard as a clip of its own ([`Audio::piece`]).
#[derive(Clone, Debug)]
pub struct Audio {
    pub mel: Arc<Vec<f32>>,
    pub mels: u32,
    pub frames: u32,
    pub seconds: f64,
    pub samples: Arc<Vec<f32>>,
    pub hearing: Hearing,
    /// Its [`Audio::digest`], taken once: a pass names it for every run.
    digest: Arc<OnceLock<[u8; 32]>>,
}

/// What a model hears a clip as, as its program's `meta.audio` states it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hearing {
    /// The rate it hears, in Hz.
    pub rate: u32,
    /// Its log-mel; none where it hears the samples themselves (`"features":
    /// "samples"`), one band of a frame a sample.
    pub mel: Option<media::mel::Spec>,
    /// The samples normalized over the clip (`"scale": "normalized"`),
    /// where it hears them ([`media::mel::normalize_bands`]).
    pub normalize: Option<media::mel::Normalization>,
    /// What a clip of another rate is resampled through; torchaudio's filter
    /// where none.
    pub resample: Option<media::clip::Kaiser>,
    /// The samples a clip is padded with silence to a multiple of (Whisper's
    /// 30-second window); 0 for none.
    pub pad_to: usize,
}

/// The bound model's hearing, as its program's `meta.audio` states it:
/// `{"rate", "mels", "n_fft", "hop"}` for Whisper's log-mel, and past those
/// `"window_length"`, `"symmetric"`, `"preemphasis"`, `"edge"` (`"reflect"`,
/// `"zeros"`, `"within"` or `"before"`), `"trim"`, `"spectrum"` (`"power"`,
/// or `"magnitude"` of powers no lower than `"spectrum_least"`), `"bank"`
/// (`"slaney"` or `"htk"`) and `"scale"` (`"peak"`, `"floored"` at
/// `"floor"`, `"ln"` of a band and `"offset"`, `"log10"` of a band no lower
/// than `"least"`, or `"normalized"`) for another ([`media::mel::Spec`]); or
/// `{"rate", "features": "samples"}`,
/// and `"scale": "normalized"` where it hears them normalized over the
/// clip. A scale `"normalized"` states its form, its release's:
/// `"normalize": {"eps", "eps_on": "variance" | "deviation", "unbiased"}`.
/// Either may state `"pad_to"`, and `"resample": {"taps", "cutoff",
/// "beta"}`, the Kaiser window a clip of another rate is resampled through.
fn hearing() -> Result<Hearing, String> {
    let m = crate::model::model();
    let none = || {
        Fault::NoAudioFrontEnd {
            model: m.name().to_string(),
        }
        .to_string()
    };
    let meta: serde_json::Value = serde_json::from_str(m.meta()).map_err(|_| none())?;
    let audio = meta.get("audio").ok_or_else(none)?;
    hearing_of(audio)
}

/// Refuses a `meta` whose `audio` states a hearing this host does not know;
/// one that states none (what a model writes, say) passes.
pub(crate) fn hears(meta: &serde_json::Value) -> Result<(), String> {
    match meta.get("audio") {
        Some(audio) if audio.get("n_fft").or(audio.get("features")).is_some() => {
            hearing_of(audio).map(|_| ())
        }
        _ => Ok(()),
    }
}

fn hearing_of(audio: &serde_json::Value) -> Result<Hearing, String> {
    let stated = |key: &str| audio.get(key).filter(|v| !v.is_null());
    let figure = |key: &str| {
        stated(key)
            .and_then(serde_json::Value::as_u64)
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("the model's `meta.audio` states no `{key}`"))
    };
    // A number of 0 or more, `default` where it is not stated.
    let number = |key: &str, default: Option<f64>| match stated(key) {
        None => default.ok_or_else(|| format!("the model's `meta.audio` states no `{key}`")),
        Some(v) => (v.as_f64().filter(|n| *n >= 0.0))
            .ok_or_else(|| format!("the model's `meta.audio.{key}` is no number of 0 or more")),
    };
    let word = |key: &str, default: &'static str| match stated(key) {
        None => Ok(default.to_string()),
        Some(v) => v
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| format!("the model's `meta.audio.{key}` is no word")),
    };
    let rate = u32::try_from(figure("rate")?).map_err(|e| e.to_string())?;
    let pad_to = match stated("pad_to") {
        None => 0,
        Some(_) => figure("pad_to")? as usize,
    };
    let resample = match stated("resample") {
        None => None,
        Some(by) => {
            let number = |key: &str| {
                (by.get(key).and_then(serde_json::Value::as_f64))
                    .filter(|n| *n > 0.0)
                    .ok_or_else(|| format!("the model's `meta.audio.resample` states no `{key}`"))
            };
            Some(media::clip::Kaiser {
                taps: number("taps")?,
                cutoff: number("cutoff")?,
                beta: number("beta")?,
            })
        }
    };
    let mel = match word("features", "log_mel")?.as_str() {
        "samples" => None,
        "log_mel" => {
            let n_fft = figure("n_fft")? as usize;
            let window = match stated("window_length") {
                None => n_fft,
                Some(_) => figure("window_length")? as usize,
            };
            if window > n_fft {
                return Err(format!(
                    "the model's `meta.audio` states a window of {window} samples, past its \
                     `n_fft` of {n_fft}"
                ));
            }
            let preemphasis = match stated("preemphasis") {
                None => None,
                Some(v) => Some(
                    v.as_f64()
                        .ok_or("the model's `meta.audio.preemphasis` is no number")?
                        as f32,
                ),
            };
            let edge = match word("edge", "reflect")?.as_str() {
                "reflect" => media::mel::Edge::Reflect,
                "zeros" => media::mel::Edge::Zeros,
                "within" => media::mel::Edge::Within,
                "before" => media::mel::Edge::Before,
                other => {
                    return Err(format!(
                        "the model's `meta.audio.edge` `{other}` is none of `reflect`, `zeros`, \
                         `within` and `before`"
                    ));
                }
            };
            let spectrum = match word("spectrum", "power")?.as_str() {
                "power" => media::mel::Spectrum::Power,
                "magnitude" => media::mel::Spectrum::Magnitude {
                    least: number("spectrum_least", Some(0.0))?,
                },
                other => {
                    return Err(format!(
                        "the model's `meta.audio.spectrum` `{other}` is neither `power` nor \
                         `magnitude`"
                    ));
                }
            };
            let bank = match word("bank", "slaney")?.as_str() {
                "slaney" => media::mel::Bank::Slaney,
                "htk" => media::mel::Bank::Htk,
                other => {
                    return Err(format!(
                        "the model's `meta.audio.bank` `{other}` is neither `slaney` nor `htk`"
                    ));
                }
            };
            let scale = match word("scale", "peak")?.as_str() {
                "peak" => media::mel::Scale::Peak,
                "floored" => media::mel::Scale::Floored(
                    stated("floor")
                        .and_then(serde_json::Value::as_f64)
                        .ok_or("the model's `meta.audio.scale` `floored` states no `floor`")?
                        as f32,
                ),
                "ln" => media::mel::Scale::Ln {
                    offset: number("offset", Some(media::mel::LN_OFFSET))?,
                },
                "log10" => media::mel::Scale::Log10 {
                    least: number("least", None)?,
                },
                "normalized" => media::mel::Scale::Normalized(normalization(audio)?),
                other => {
                    return Err(format!(
                        "the model's `meta.audio.scale` `{other}` is none of `peak`, `floored`, \
                         `ln`, `log10` and `normalized`"
                    ));
                }
            };
            Some(media::mel::Spec {
                rate,
                mels: figure("mels")? as usize,
                n_fft,
                hop: figure("hop")? as usize,
                window,
                symmetric: stated("symmetric")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false),
                preemphasis,
                edge,
                spectrum,
                bank,
                scale,
                trim: match stated("trim") {
                    None => 0,
                    Some(_) => figure("trim")? as usize,
                },
            })
        }
        other => {
            return Err(format!(
                "the model's `meta.audio.features` `{other}` is neither `log_mel` nor `samples`"
            ));
        }
    };
    let normalize = match (mel, stated("scale")) {
        (Some(_), _) | (None, None) => None,
        (None, Some(_)) => match word("scale", "")?.as_str() {
            "normalized" => Some(normalization(audio)?),
            other => {
                return Err(format!(
                    "the model's `meta.audio.scale` `{other}` is no scale of the samples: they \
                     are heard as they are, or `normalized`"
                ));
            }
        },
    };
    Ok(Hearing {
        rate,
        mel,
        normalize,
        resample,
        pad_to,
    })
}

/// The form of `meta.audio`'s normalization, as `meta.audio.normalize`
/// states it.
fn normalization(audio: &serde_json::Value) -> Result<media::mel::Normalization, String> {
    let stated = audio.get("normalize").ok_or(
        "the model's `meta.audio.scale` `normalized` states no form (`normalize`: `eps`, \
         `eps_on`, `unbiased`)",
    )?;
    let eps = stated
        .get("eps")
        .and_then(serde_json::Value::as_f64)
        .filter(|e| *e >= 0.0)
        .ok_or("the model's `meta.audio.normalize` states no `eps`")?;
    let eps_on = match stated.get("eps_on").and_then(serde_json::Value::as_str) {
        Some("variance") => media::mel::EpsOn::Variance,
        Some("deviation") => media::mel::EpsOn::Deviation,
        _ => {
            return Err(
                "the model's `meta.audio.normalize.eps_on` is neither `variance` nor `deviation`"
                    .to_string(),
            );
        }
    };
    let unbiased = stated
        .get("unbiased")
        .and_then(serde_json::Value::as_bool)
        .ok_or("the model's `meta.audio.normalize` states no `unbiased`")?;
    Ok(media::mel::Normalization {
        eps,
        eps_on,
        unbiased,
    })
}

/// `bytes`, a WAV file, as `hearing` hears it.
pub fn hear(bytes: &[u8], hearing: Hearing) -> Result<Audio, String> {
    let filter = |from: u32| match hearing.resample {
        None => media::clip::Filter::HANN,
        Some(by) => by.between(from, hearing.rate),
    };
    let samples = media::clip::at_rate(bytes, hearing.rate, filter).map_err(|f| f.to_string())?;
    hear_samples(Arc::new(samples), hearing)
}

/// `clip`, samples at `hearing`'s rate, as `hearing` hears them.
fn hear_samples(clip: Arc<Vec<f32>>, hearing: Hearing) -> Result<Audio, String> {
    let mut samples = clip.to_vec();
    let seconds = samples.len() as f64 / f64::from(hearing.rate);
    if hearing.pad_to > 0 && !samples.is_empty() {
        samples.resize(samples.len().next_multiple_of(hearing.pad_to), 0.0);
    }
    let Some(spec) = hearing.mel else {
        if samples.is_empty() {
            return Err(Fault::Empty("the clip holds no samples".to_string()).to_string());
        }
        if let Some(norm) = hearing.normalize {
            let frames = samples.len();
            media::mel::normalize_bands(&mut samples, frames, norm);
        }
        return Ok(Audio {
            frames: samples.len() as u32,
            mel: Arc::new(samples),
            mels: 1,
            seconds,
            samples: clip,
            hearing,
            digest: Arc::default(),
        });
    };
    let (mel, frames) = media::mel::log_mel(&samples, spec);
    if frames == 0 {
        return Err(Fault::Empty(format!(
            "the clip's {} samples are shorter than one frame of {}",
            samples.len(),
            spec.hop
        ))
        .to_string());
    }
    Ok(Audio {
        mel: Arc::new(mel),
        mels: spec.mels as u32,
        frames: frames as u32,
        seconds,
        samples: clip,
        hearing,
        digest: Arc::default(),
    })
}

impl Audio {
    /// `count` runs of `len` frames from `start`, one after the next, each
    /// `[mels][len]` row-major or, `by_frame`, `[len][mels]`: the cell
    /// `to-channel` puts. Frames past the clip's last are zeros, as a
    /// release pads a batch of runs.
    pub fn runs(
        &self,
        start: u32,
        len: u32,
        count: u32,
        by_frame: bool,
    ) -> Result<Vec<f32>, String> {
        let (start, len, count) = (start as usize, len as usize, count as usize);
        let (frames, mels) = (self.frames as usize, self.mels as usize);
        if len == 0 || count == 0 || start + len * (count - 1) >= frames {
            return Err(format!(
                "audio.to-channel: {count} runs of {len} frames from {start} are no part of the clip's {frames}"
            ));
        }
        let mut out = Vec::with_capacity(count * mels * len);
        for c in 0..count {
            let from = start + c * len;
            if by_frame {
                for t in from..from + len {
                    out.extend((0..mels).map(|m| {
                        if t < frames {
                            self.mel[m * frames + t]
                        } else {
                            0.0
                        }
                    }));
                }
            } else {
                for m in 0..mels {
                    let at = m * frames + from;
                    let held = len.min(frames - from);
                    out.extend_from_slice(&self.mel[at..at + held]);
                    out.resize(out.len() + len - held, 0.0);
                }
            }
        }
        Ok(out)
    }

    /// The span of `len` samples from `start`, refused where it is no part
    /// of the clip.
    fn span(&self, start: u32, len: u32) -> Result<std::ops::Range<usize>, String> {
        let (start, len) = (start as usize, len as usize);
        let total = self.samples.len();
        if len == 0 || start + len > total {
            return Err(format!(
                "audio: {len} samples from {start} are no part of the clip's {total}"
            ));
        }
        Ok(start..start + len)
    }

    /// `len` of its samples from `start`, as decoded.
    pub fn samples(&self, start: u32, len: u32) -> Result<Vec<f32>, String> {
        Ok(self.samples[self.span(start, len)?].to_vec())
    }

    /// The samples `start..start + len` heard as a clip of their own.
    pub fn piece(&self, start: u32, len: u32) -> Result<Audio, String> {
        let span = self.span(start, len)?;
        hear_samples(Arc::new(self.samples[span].to_vec()), self.hearing)
    }

    #[must_use]
    pub fn digest(&self) -> Vec<u8> {
        let taken = self.digest.get_or_init(|| {
            let mut h = blake3::Hasher::new();
            h.update(b"pie:media-audio:v1");
            h.update(&self.mels.to_le_bytes());
            h.update(&self.frames.to_le_bytes());
            let mut bytes = Vec::new();
            for some in self.mel.chunks(1 << 14) {
                bytes.clear();
                bytes.extend(some.iter().flat_map(|v| v.to_le_bytes()));
                h.update(&bytes);
            }
            *h.finalize().as_bytes()
        });
        taken.to_vec()
    }
}

/// The most blocks one picture may carry on engine 0: its patch limit over
/// a block's patches and, where no fire may hold part of a picture, its
/// widest fire; 0 when nothing bounds it.
///
/// # Errors
///
/// A patch limit under one block's patches: no picture fits.
pub(crate) fn picture_blocks() -> Result<u32, String> {
    let m = crate::model::model();
    let (Some(spec), Ok(engine)) = (m.image(), crate::engine::get_spec(0)) else {
        return Ok(0);
    };
    let limits = engine.limits;
    let per_block = (spec.block * spec.block).max(1) as usize;
    let patches = match limits.max_patch_rows {
        0 => usize::MAX,
        rows if rows < per_block => {
            return Err(format!(
                "no picture fits this engine: one block of {per_block} patches is more than \
                 its limit of {rows} patches a forward step"
            ));
        }
        rows => rows / per_block,
    };
    let split = engine.picture_row_cuts && m.splits_picture_rows();
    let fire = match limits.max_forward_tokens {
        0 => usize::MAX,
        _ if split => usize::MAX,
        // A still's rows close with `row_end` tokens each and the still with
        // `end`: the blocks of a still that fits the fire, as many rows as
        // blocks at worst.
        tokens => tokens.saturating_sub(spec.end as usize) / (1 + spec.row_end as usize),
    };
    Ok(match patches.min(fire) {
        usize::MAX => 0,
        blocks => u32::try_from(blocks).unwrap_or(u32::MAX),
    })
}

/// A still, or the frames of a clip its patches hold together, cut as this
/// model cuts them, at the size they arrive.
fn cut(frames: &[Rgb8]) -> Result<EncodedSpan, String> {
    let m = crate::model::model();
    let Some(spec) = m.image() else {
        return Err(Fault::NoVisionFrontEnd {
            model: m.name().to_string(),
        }
        .to_string());
    };
    picture_blocks()?;
    media::front::Image {
        patch: spec.patch,
        frames: spec.frames,
        block: spec.block,
        mrope: spec.mrope,
        row_end: spec.row_end,
        end: spec.end,
    }
    .cut_frames(frames)
    .map_err(|fault| fault.to_string())
}

/// What the span is, hashed: once, for as long as the span is held.
#[must_use]
pub fn span_digest(span: &EncodedSpan) -> Vec<u8> {
    span.digest.get_or_init(|| hashed(span)).to_vec()
}

fn hashed(span: &EncodedSpan) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"pie:media-span:v1");
    for n in [
        span.token_count,
        span.position_span,
        span.rows,
        span.grid.t,
        span.grid.h,
        span.grid.w,
        span.patch_grid.t,
        span.patch_grid.h,
        span.patch_grid.w,
    ] {
        h.update(&n.to_le_bytes());
    }
    h.update(&[u8::from(span.uses_mrope)]);
    // A span with marked rows hashes them; one without hashes as it always
    // has.
    if span.is_marked() {
        h.update(&span.row_end.to_le_bytes());
        h.update(&span.end.to_le_bytes());
    }
    h.update(&span.payload);
    for p in &span.positions {
        h.update(&p.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// The cut still `image` names.
pub(crate) fn still(ctx: &mut ProcessCtx, image: &Resource<Image>) -> Result<Arc<EncodedSpan>> {
    let handle: Resource<Image> = Resource::new_borrow(image.rep());
    Ok(Arc::clone(&ctx.ctx().table.get(&handle)?.span))
}

/// The run a guest states, refused by name where it is none.
pub(crate) fn stated(
    ctx: &mut ProcessCtx,
    run: &pie::inferlet::media::StillsRun,
) -> Result<std::result::Result<Arc<crate::pipeline::media::Run>, crate::pipeline::media::RunRefusal>>
{
    use crate::pipeline::media::{Laid, Lay, Run, Strided};
    use pie::inferlet::media::Lay as Stated;
    let mut stills = Vec::with_capacity(run.stills.len());
    for laid in &run.stills {
        stills.push(Laid {
            span: still(ctx, &laid.still)?,
            lay: match laid.laid {
                Stated::At(at) => Lay::At(Strided {
                    offset: at.offset,
                    stride: at.stride,
                }),
                Stated::Placed(place) => Lay::Placed {
                    row: place.row,
                    col: place.col,
                },
            },
            time: laid.time,
        });
    }
    Ok(Run::stated(
        run.rows,
        stills,
        &run.row_ends,
        &run.ends,
        &run.text,
    ))
}

impl pie::inferlet::media::Host for ProcessCtx {
    async fn stills_digest(&mut self, run: pie::inferlet::media::StillsRun) -> Result<Vec<u8>> {
        let mut h = blake3::Hasher::new();
        h.update(b"pie:media-run:v2");
        h.update(&run.rows.to_le_bytes());
        for laid in &run.stills {
            let span = still(self, &laid.still)?;
            h.update(&span_digest(&span));
            match laid.laid {
                pie::inferlet::media::Lay::At(at) => {
                    h.update(&[1]);
                    h.update(&at.offset.to_le_bytes());
                    h.update(&at.stride.to_le_bytes());
                }
                pie::inferlet::media::Lay::Placed(place) => {
                    h.update(&[2]);
                    h.update(&place.row.to_le_bytes());
                    h.update(&place.col.to_le_bytes());
                }
            }
            h.update(&laid.time.to_le_bytes());
        }
        for of in [&run.row_ends, &run.ends, &run.text] {
            h.update(&(of.len() as u64).to_le_bytes());
            for row in of {
                h.update(&row.to_le_bytes());
            }
        }
        Ok(h.finalize().as_bytes().to_vec())
    }
}

impl pie::inferlet::media::HostImage for ProcessCtx {
    async fn from_frames(
        &mut self,
        f: Resource<crate::inferlet::host::frames::Frames>,
    ) -> Result<Result<Resource<Image>, String>> {
        let frames = self.ctx().table.get(&f)?;
        let (height, width) = (frames.height, frames.width);
        let one = height as usize * width as usize * 3;
        let span = frames.rgb8().and_then(|rgb| {
            let each = rgb.chunks_exact(one);
            let each = each.map(|rgb| Rgb8::new(height, width, rgb.to_vec()));
            let each = each.collect::<std::result::Result<Vec<_>, _>>();
            cut(&each.map_err(|fault| fault.to_string())?)
        });
        Ok(match span {
            Ok(span) => Ok(self.ctx().table.push(Image {
                span: Arc::new(span),
            })?),
            Err(why) => Err(why),
        })
    }

    async fn digest(&mut self, this: Resource<Image>) -> Result<Vec<u8>> {
        Ok(span_digest(&self.ctx().table.get(&this)?.span))
    }

    async fn token_count(&mut self, this: Resource<Image>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.span.token_count)
    }

    async fn position_span(&mut self, this: Resource<Image>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.span.position_span)
    }

    async fn grid(&mut self, this: Resource<Image>) -> Result<pie::inferlet::media::MergedGrid> {
        let g = self.ctx().table.get(&this)?.span.grid;
        Ok(pie::inferlet::media::MergedGrid {
            t: g.t,
            h: g.h,
            w: g.w,
        })
    }

    async fn drop(&mut self, this: Resource<Image>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

impl pie::inferlet::media::HostAudio for ProcessCtx {
    async fn decode(&mut self, b: Resource<Blob>) -> Result<Result<Resource<Audio>, String>> {
        let bytes = self.ctx().table.get(&b)?.data.clone();
        let heard =
            super::reading::reading(self.reads_as(), move |_| hear(&bytes, hearing()?)).await;
        Ok(match heard {
            Ok(audio) => Ok(self.ctx().table.push(audio)?),
            Err(why) => Err(why),
        })
    }

    async fn digest(&mut self, this: Resource<Audio>) -> Result<Vec<u8>> {
        Ok(self.ctx().table.get(&this)?.digest())
    }

    async fn mels(&mut self, this: Resource<Audio>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.mels)
    }

    async fn frames(&mut self, this: Resource<Audio>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.frames)
    }

    async fn seconds(&mut self, this: Resource<Audio>) -> Result<f64> {
        Ok(self.ctx().table.get(&this)?.seconds)
    }

    async fn length(&mut self, this: Resource<Audio>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.samples.len() as u32)
    }

    async fn samples(
        &mut self,
        this: Resource<Audio>,
        start: u32,
        len: u32,
    ) -> Result<Result<Vec<f32>, String>> {
        Ok(self.ctx().table.get(&this)?.samples(start, len))
    }

    async fn piece(
        &mut self,
        this: Resource<Audio>,
        start: u32,
        len: u32,
    ) -> Result<Result<Resource<Audio>, String>> {
        let piece = self.ctx().table.get(&this)?.piece(start, len);
        Ok(match piece {
            Ok(audio) => Ok(self.ctx().table.push(audio)?),
            Err(why) => Err(why),
        })
    }

    async fn to_channel(
        &mut self,
        this: Resource<Audio>,
        ch: Resource<super::forward::Channel>,
        start: u32,
        len: u32,
        count: u32,
        by_frame: bool,
    ) -> Result<Result<(), String>> {
        let cell = self.ctx().table.get(&ch)?.cell.clone();
        let values = match self
            .ctx()
            .table
            .get(&this)?
            .runs(start, len, count, by_frame)
        {
            Ok(values) => values,
            Err(why) => return Ok(Err(why)),
        };
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in &values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let result = cell
            .lock()
            .unwrap()
            .put_ref(&bytes)
            .map_err(|error| format!("audio.to-channel: {error}"));
        Ok(result)
    }

    async fn drop(&mut self, this: Resource<Audio>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_every_case() {
        a_clip_is_heard_as_its_spec_states();
        runs_are_cut_band_by_band();
        a_hearing_is_read_from_the_meta();
        a_piece_is_heard_as_a_clip_of_its_own();
    }

    fn a_piece_is_heard_as_a_clip_of_its_own() {
        let audio = hear(&wav(4800), SPEC).unwrap();
        assert_eq!(audio.samples.len(), 4800);
        let piece = audio.piece(1600, 1600).unwrap();
        assert_eq!((piece.mels, piece.frames), (8, 10));
        assert!((piece.seconds - 0.1).abs() < 1e-9);
        assert_eq!(*piece.samples, audio.samples(1600, 1600).unwrap());
        // Heard alone: its first frame is no frame of the whole's.
        let alone = hear_samples(piece.samples.clone(), SPEC).unwrap();
        assert_eq!(piece.mel, alone.mel);
        assert!(audio.piece(4000, 1600).unwrap_err().contains("no part"));
        assert!(audio.samples(0, 0).is_err());
    }

    fn a_hearing_is_read_from_the_meta() {
        let whisper = serde_json::json!({"rate": 16000, "mels": 80, "n_fft": 400, "hop": 160, "pad_to": 480000});
        let heard = hearing_of(&whisper).unwrap();
        assert_eq!(heard.mel, Some(spec(80)));
        assert_eq!(heard.pad_to, 480_000);
        let padded = hear(&wav(1600), heard).unwrap();
        assert_eq!((padded.frames, padded.mels), (3000, 80));
        assert!((padded.seconds - 0.1).abs() < 1e-9);

        let raw = hearing_of(&serde_json::json!({"rate": 16000, "features": "samples"})).unwrap();
        let samples = hear(&wav(1600), raw).unwrap();
        assert_eq!((samples.frames, samples.mels), (1600, 1));
        let even = serde_json::json!({"rate": 16000, "features": "samples", "scale": "normalized",
            "normalize": {"eps": 1e-7, "eps_on": "variance", "unbiased": false}});
        let even = hear(&wav(1600), hearing_of(&even).unwrap()).unwrap();
        let mean = even.mel.iter().sum::<f32>() / 1600.0;
        assert!(mean.abs() < 1e-4, "mean {mean}");
        let ln =
            serde_json::json!({"rate": 16000, "mels": 8, "n_fft": 400, "hop": 160, "scale": "ln"});
        assert_eq!(
            hearing_of(&ln).unwrap().mel.unwrap().scale,
            media::mel::Scale::Ln {
                offset: media::mel::LN_OFFSET
            }
        );
        let peak = serde_json::json!({"rate": 16000, "features": "samples", "scale": "peak"});
        assert!(hearing_of(&peak).is_err());
        let unstated =
            serde_json::json!({"rate": 16000, "features": "samples", "scale": "normalized"});
        assert!(
            hearing_of(&unstated)
                .unwrap_err()
                .contains("states no form")
        );

        let nemo = serde_json::json!({"rate": 16000, "mels": 128, "n_fft": 512, "hop": 160,
            "window_length": 400, "symmetric": true, "preemphasis": 0.97, "edge": "zeros",
            "scale": "normalized",
            "normalize": {"eps": 1e-5, "eps_on": "deviation", "unbiased": true}});
        let spec = hearing_of(&nemo).unwrap().mel.unwrap();
        assert_eq!((spec.window, spec.edge), (400, media::mel::Edge::Zeros));
        assert_eq!(
            spec.scale,
            media::mel::Scale::Normalized(media::mel::Normalization {
                eps: 1e-5,
                eps_on: media::mel::EpsOn::Deviation,
                unbiased: true,
            })
        );
        assert!(hearing_of(&serde_json::json!({"rate": 16000, "features": "pitch"})).is_err());

        let unknown = serde_json::json!({"audio": {"rate": 16000, "mels": 8, "n_fft": 512,
            "hop": 160, "bank": "bark"}});
        assert!(hears(&unknown).unwrap_err().contains("`bark`"));
        assert!(hears(&serde_json::json!({"audio": {"sample_rate": 44100}})).is_ok());
    }

    /// Whisper's log-mel of `mels` bands.
    const fn spec(mels: usize) -> media::mel::Spec {
        media::mel::Spec {
            rate: 16_000,
            mels,
            n_fft: 400,
            hop: 160,
            window: 400,
            symmetric: false,
            preemphasis: None,
            edge: media::mel::Edge::Reflect,
            spectrum: media::mel::Spectrum::Power,
            bank: media::mel::Bank::Slaney,
            scale: media::mel::Scale::Peak,
            trim: 0,
        }
    }

    const SPEC: Hearing = Hearing {
        rate: 16_000,
        mel: Some(spec(8)),
        normalize: None,
        resample: None,
        pad_to: 0,
    };

    fn wav(samples: usize) -> Vec<u8> {
        let pcm: Vec<f32> = (0..samples).map(|i| (i as f32 * 0.3).sin() * 0.5).collect();
        media::wav::encode(&pcm, 16_000, 1)
    }

    fn a_clip_is_heard_as_its_spec_states() {
        let audio = hear(&wav(1600), SPEC).unwrap();
        assert_eq!((audio.mels, audio.frames), (8, 10));
        assert!((audio.seconds - 0.1).abs() < 1e-9);
        assert_eq!(audio.digest().len(), 32);
        assert!(
            hear(&wav(100), SPEC)
                .unwrap_err()
                .contains("shorter than one frame")
        );
        assert!(hear(b"fLaC\0\0\0\x22", SPEC).unwrap_err().contains("FLAC"));
    }

    fn runs_are_cut_band_by_band() {
        let audio = Audio {
            mel: Arc::new((0..2 * 6).map(|v| v as f32).collect()),
            mels: 2,
            frames: 6,
            seconds: 0.0,
            samples: Arc::new(Vec::new()),
            hearing: SPEC,
            digest: Arc::default(),
        };
        // Band 0 is 0..6, band 1 is 6..12: two runs of 2 from frame 1.
        assert_eq!(
            audio.runs(1, 2, 2, false).unwrap(),
            [1.0, 2.0, 7.0, 8.0, 3.0, 4.0, 9.0, 10.0]
        );
        // Frame by frame: each frame's two bands together.
        assert_eq!(audio.runs(1, 2, 1, true).unwrap(), [1.0, 7.0, 2.0, 8.0]);
        // Past the clip's last frame, zeros; a run of nothing else is refused.
        assert_eq!(audio.runs(5, 2, 1, false).unwrap(), [5.0, 0.0, 11.0, 0.0]);
        assert!(audio.runs(6, 2, 1, false).is_err());
        assert!(audio.runs(0, 0, 1, false).is_err());
    }
}
