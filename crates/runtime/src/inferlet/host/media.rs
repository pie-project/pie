pub mod decode;

use super::blob::Blob;
use crate::inferlet::ProcessCtx;
use crate::inferlet::host::pie;
use anyhow::Result;
use media::front::{EncodedSpan, Fault, Rgb8};
use std::sync::Arc;
use wasmtime::component::Resource;
use wasmtime_wasi::WasiView;

#[derive(Clone)]
pub struct Image {
    pub span: Arc<EncodedSpan>,
}

#[derive(Clone)]
pub struct Audio {
    pub span: Arc<EncodedSpan>,
}

/// A still `rgb` cut as this model cuts it, at the size it arrives.
fn cut(rgb: &Rgb8) -> Result<EncodedSpan, String> {
    let m = crate::model::model();
    let Some(spec) = m.image() else {
        return Err(Fault::NoVisionFrontEnd {
            model: m.name().to_string(),
        }
        .to_string());
    };
    media::front::Image {
        patch: spec.patch,
        block: spec.block,
        mrope: spec.mrope,
        row_end: spec.row_end,
        end: spec.end,
    }
    .cut(rgb)
    .map_err(|fault| fault.to_string())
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
    h.finalize().as_bytes().to_vec()
}

impl pie::inferlet::media::Host for ProcessCtx {}

impl pie::inferlet::media::HostImage for ProcessCtx {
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
            .and_then(|rgb| cut(&rgb));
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
        self.ctx().table.get(&b)?;
        Ok(Err(Fault::NoAudioFrontEnd {
            model: crate::model::model().name().to_string(),
        }
        .to_string()))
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

    async fn drop(&mut self, this: Resource<Audio>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}
