pub mod decode;

use crate::inferlet::ProcessCtx;
use crate::inferlet::host::pie;
use anyhow::Result;
use media::front::{Budget, EncodedSpan, Fault, Rgb8};
use std::sync::Arc;
use wasmtime::component::Resource;
use wasmtime_wasi::WasiView;

#[derive(Clone)]
pub struct Image {
    pub span: Arc<EncodedSpan>,
}

pub struct Video {
    pub frames: Vec<Image>,
    pub timestamps: Vec<f32>,
}

#[derive(Clone)]
pub struct Audio {
    pub span: Arc<EncodedSpan>,
}

/// A still `rgb` as this model reads it under `budget`: framed by the
/// package, cut, and spelled.
fn encode(rgb: &Rgb8, budget: Budget) -> Result<EncodedSpan, String> {
    let m = crate::model::model();
    let Some(spec) = m.image() else {
        return Err(Fault::NoVisionFrontEnd {
            model: m.name().to_string(),
        }
        .to_string());
    };
    let mut framed = m
        .frame(rgb.h, rgb.w, budget.word())
        .map_err(|why| Fault::Frame(format!("{why:#}")).to_string())?;
    if let Ok(engine) = crate::engine::get_spec(0)
        && engine.kind == "metal"
    {
        let step = if m.splits_picture_rows() {
            0
        } else {
            engine.limits.max_forward_tokens
        };
        // The model's smallest reading of this picture: its video-frame framing,
        // unless its framing ignores the budget word and so states none.
        let least = || {
            let frame = |budget: Budget| {
                m.frame(rgb.h, rgb.w, budget.word())
                    .map_err(|why| Fault::Frame(format!("{why:#}")).to_string())
            };
            let small = frame(Budget::VideoFrame)?;
            Ok((small != frame(Budget::Still)?).then_some(small))
        };
        framed = fit_picture(framed, spec, engine.limits.max_patch_rows, step, least)?;
    }
    let image = media::front::Image {
        patch: spec.patch,
        block: spec.block,
        mrope: spec.mrope,
    };
    let mut span = image
        .encode(rgb, framed, decode::resize_exact)
        .map_err(|fault| fault.to_string())?;
    spell(&mut span, &spec.prefix, &spec.placeholder, &spec.suffix)?;
    Ok(span)
}

/// Shrink a framed picture by whole blocks until its patches fit
/// `max_patch_rows` and, for a picture read in one forward step, its
/// placeholder rows (one a block) fit `step` (each 0: no limit). A picture
/// shrunk to fit a step is kept at or above `least`, the model's smallest
/// reading, or refused when that does not fit.
fn fit_picture(
    framed: (u32, u32),
    spec: &poem::star::ImageSpec,
    max_patch_rows: usize,
    step: usize,
    least: impl FnOnce() -> Result<Option<(u32, u32)>, String>,
) -> Result<(u32, u32), String> {
    let blocks = |limit: usize, per_block: u32| match limit {
        0 => u32::MAX,
        _ => u32::try_from(limit / per_block as usize).unwrap_or(u32::MAX),
    };
    let patches_per_block = spec.block * spec.block;
    let limit = blocks(max_patch_rows, patches_per_block).min(blocks(step, 1));
    if limit == 0 {
        return Err(format!(
            "no picture fits this engine: one block of {patches_per_block} patches is more than its \
             limit of {max_patch_rows} patches a forward step"
        ));
    }
    let edge = spec.patch * spec.block;
    let fitted = fit_frame(framed, edge, limit);
    if step > 0
        && fitted != framed
        && let Some((h, w)) = least()?
    {
        let rows = (h / edge) * (w / edge);
        if (fitted.0 / edge) * (fitted.1 / edge) < rows {
            if rows <= limit {
                return Ok((h, w));
            }
            return Err(format!(
                "this model cannot read this picture at this memory setting: shrunk to \
                 fit, it would be smaller than the model can read ({h} x {w} pixels at least)"
            ));
        }
    }
    Ok(fitted)
}

/// Reduce an already framed shape by whole merge blocks before resampling.
fn fit_frame((h, w): (u32, u32), edge: u32, limit: u32) -> (u32, u32) {
    let (rows, cols) = (h / edge, w / edge);
    let blocks = u64::from(rows) * u64::from(cols);
    if limit == 0 || blocks <= u64::from(limit) {
        return (h, w);
    }
    let scale = (f64::from(limit) / blocks as f64).sqrt();
    let short = rows.min(cols);
    let long = rows.max(cols);
    let short = ((f64::from(short) * scale) as u32).max(1);
    let long = ((f64::from(long) * scale) as u32).clamp(1, limit / short);
    if h <= w {
        (short * edge, long * edge)
    } else {
        (long * edge, short * edge)
    }
}

fn spell(
    span: &mut EncodedSpan,
    prefix: &str,
    placeholder: &str,
    suffix: &str,
) -> Result<(), String> {
    let encode = |s: &str| -> Vec<u32> {
        if s.is_empty() {
            Vec::new()
        } else {
            crate::model::model().tokenize(s)
        }
    };
    let pad = encode(placeholder);
    let [id] = pad[..] else {
        return Err(format!(
            "MediaSpelling: this model's tokenizer spells the placeholder \
             '{placeholder}' as {} tokens; a media run is one reserved id repeated, so a \
             span it cannot spell has no run the submission scan could match",
            pad.len()
        ));
    };
    span.spell_with(encode(prefix), id, encode(suffix));
    Ok(())
}

#[must_use]
pub fn span_digest(span: &EncodedSpan) -> Vec<u8> {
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
    h.update(&span.payload);
    for p in &span.positions {
        h.update(&p.to_le_bytes());
    }
    h.finalize().as_bytes().to_vec()
}

fn sample_indices(n: usize, max_frames: usize) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    let k = max_frames.clamp(1, n);
    if k == 1 {
        return vec![0];
    }
    if k >= n {
        return (0..n).collect();
    }
    (0..k).map(|i| i * (n - 1) / (k - 1)).collect()
}

impl pie::inferlet::media::Host for ProcessCtx {}

impl pie::inferlet::media::HostImage for ProcessCtx {
    async fn from_bytes(&mut self, bytes: Vec<u8>) -> Result<Result<Resource<Image>, String>> {
        let rgb = match decode::decode(&bytes) {
            Ok(rgb) => rgb,
            Err(fault) => return Ok(Err(fault.to_string())),
        };
        let span = match encode(&rgb, Budget::Still) {
            Ok(span) => span,
            Err(refusal) => return Ok(Err(refusal)),
        };
        let image = Image {
            span: Arc::new(span),
        };
        Ok(Ok(self.ctx().table.push(image)?))
    }

    async fn from_frames(
        &mut self,
        f: Resource<crate::inferlet::host::frames::Frames>,
    ) -> Result<Result<Resource<Image>, String>> {
        let frames = self.ctx().table.get(&f)?;
        if frames.count != 1 {
            return Ok(Err(format!(
                "image.from-frames: {} frames are not a still",
                frames.count
            )));
        }
        let (height, width) = (frames.height, frames.width);
        let rgb = match frames.rgb8() {
            Ok(rgb) => rgb.to_vec(),
            Err(why) => return Ok(Err(why)),
        };
        let span = Rgb8::new(height, width, rgb)
            .map_err(|fault| fault.to_string())
            .and_then(|rgb| encode(&rgb, Budget::Still));
        Ok(match span {
            Ok(span) => Ok(self.ctx().table.push(Image {
                span: Arc::new(span),
            })?),
            Err(why) => Err(why),
        })
    }

    async fn tokens(&mut self, this: Resource<Image>) -> Result<Vec<u32>> {
        Ok(self.ctx().table.get(&this)?.span.tokens())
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

    async fn prefix_tokens(&mut self, this: Resource<Image>) -> Result<Vec<u32>> {
        Ok(self.ctx().table.get(&this)?.span.prefix.clone())
    }

    async fn suffix_tokens(&mut self, this: Resource<Image>) -> Result<Vec<u32>> {
        Ok(self.ctx().table.get(&this)?.span.suffix.clone())
    }

    async fn drop(&mut self, this: Resource<Image>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

impl pie::inferlet::media::HostVideo for ProcessCtx {
    async fn from_bytes(
        &mut self,
        bytes: Vec<u8>,
        max_frames: u32,
    ) -> Result<Result<Resource<Video>, String>> {
        let mut decoded = match media::gif::frames(&bytes) {
            Ok(f) => f,
            Err(e) => return Ok(Err(Fault::Decode(e).to_string())),
        };
        let sel = sample_indices(decoded.len(), max_frames as usize);
        let mut frames = Vec::with_capacity(sel.len());
        let mut timestamps = Vec::with_capacity(sel.len());
        for &i in &sel {
            let picture = &mut decoded[i];
            let (height, width, timestamp) = (picture.height, picture.width, picture.timestamp);
            let frame = match Rgb8::new(height, width, std::mem::take(&mut picture.rgb)) {
                Ok(frame) => frame,
                Err(fault) => return Ok(Err(fault.to_string())),
            };
            let span = match encode(&frame, Budget::VideoFrame) {
                Ok(span) => span,
                Err(refusal) => return Ok(Err(refusal)),
            };
            frames.push(Image {
                span: Arc::new(span),
            });
            timestamps.push(timestamp);
        }
        let video = Video { frames, timestamps };
        Ok(Ok(self.ctx().table.push(video)?))
    }

    async fn frame_count(&mut self, this: Resource<Video>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.frames.len() as u32)
    }

    async fn frame(
        &mut self,
        this: Resource<Video>,
        index: u32,
    ) -> Result<Result<Resource<Image>, String>> {
        let img = {
            let v = self.ctx().table.get(&this)?;
            match v.frames.get(index as usize) {
                Some(f) => f.clone(),
                None => {
                    return Ok(Err(format!(
                        "video frame index {index} out of range ({} frames)",
                        v.frames.len()
                    )));
                }
            }
        };
        Ok(Ok(self.ctx().table.push(img)?))
    }

    async fn timestamp(&mut self, this: Resource<Video>, index: u32) -> Result<f32> {
        Ok(self
            .ctx()
            .table
            .get(&this)?
            .timestamps
            .get(index as usize)
            .copied()
            .unwrap_or(0.0))
    }

    async fn drop(&mut self, this: Resource<Video>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

impl pie::inferlet::media::HostAudio for ProcessCtx {
    async fn from_bytes(&mut self, _bytes: Vec<u8>) -> Result<Result<Resource<Audio>, String>> {
        Ok(Err(Fault::NoAudioFrontEnd {
            model: crate::model::model().name().to_string(),
        }
        .to_string()))
    }

    async fn tokens(&mut self, this: Resource<Audio>) -> Result<Vec<u32>> {
        Ok(self.ctx().table.get(&this)?.span.tokens())
    }

    async fn digest(&mut self, this: Resource<Audio>) -> Result<Vec<u8>> {
        Ok(span_digest(&self.ctx().table.get(&this)?.span))
    }

    async fn token_count(&mut self, this: Resource<Audio>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.span.token_count)
    }

    async fn position_span(&mut self, this: Resource<Audio>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.span.position_span)
    }

    async fn prefix_tokens(&mut self, this: Resource<Audio>) -> Result<Vec<u32>> {
        Ok(self.ctx().table.get(&this)?.span.prefix.clone())
    }

    async fn suffix_tokens(&mut self, this: Resource<Audio>) -> Result<Vec<u32>> {
        Ok(self.ctx().table.get(&this)?.span.suffix.clone())
    }

    async fn drop(&mut self, this: Resource<Audio>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::fit_picture;

    fn spec(patch: u32, block: u32) -> poem::star::ImageSpec {
        poem::star::ImageSpec {
            patch,
            block,
            mrope: false,
            split_rows: false,
            prefix: String::new(),
            placeholder: String::new(),
            suffix: String::new(),
        }
    }

    #[test]
    fn a_picture_is_fitted_to_the_patch_limit_and_to_one_step_unless_split() {
        let blocks = |(h, w): (u32, u32), edge: u32| (h / edge) * (w / edge);
        // Qwen (2x2 merge), split across steps: only the 4,096-patch limit holds.
        let qwen = spec(16, 2);
        let never = || -> Result<Option<(u32, u32)>, String> { unreachable!() };
        let fitted = fit_picture((4096, 4096), &qwen, 4096, 0, never).unwrap();
        assert_eq!(fitted, (1024, 1024));
        assert_eq!(blocks(fitted, 32) * 4, 4096);
        // Gemma (3x3 pool), read in one step: 448 rows fitted to a 128-row step,
        // above its smallest reading (the 70-token video framing, 66 rows).
        let gemma = spec(16, 3);
        let least = || Ok(Some((288, 528)));
        let fitted = fit_picture((768, 1344), &gemma, 4096, 128, least).unwrap();
        assert_eq!(fitted, (384, 672));
        assert!(blocks(fitted, 48) <= 128);
        // A 1-row step would leave one block, below the smallest reading.
        let refusal = fit_picture((768, 1344), &gemma, 4096, 1, least).unwrap_err();
        assert!(refusal.contains("at this memory setting"), "{refusal}");
        assert!(refusal.contains("(288 x 528 pixels at least)"), "{refusal}");
        // A 66-row step holds the 66-row smallest reading, which rounding
        // down alone (60 rows) would miss: the smallest reading is used.
        assert_eq!(
            fit_picture((768, 1344), &gemma, 4096, 66, least).unwrap(),
            (288, 528)
        );
        // A model whose framing states no smaller reading is fitted, not refused.
        let none = || Ok(None);
        assert_eq!(
            fit_picture((768, 1344), &gemma, 4096, 1, none).unwrap(),
            (48, 48)
        );
        // A patch limit below one block fits no picture: refused by name.
        let refusal = fit_picture((768, 1344), &gemma, 8, 128, least).unwrap_err();
        assert!(refusal.contains("one block of 9 patches"), "{refusal}");
        assert!(refusal.contains("limit of 8 patches"), "{refusal}");
    }
}
