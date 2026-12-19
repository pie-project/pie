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

/// A clip as its model hears it: its log-mel, `[mels][frames]` row-major.
#[derive(Clone, Debug)]
pub struct Audio {
    pub mel: Arc<Vec<f32>>,
    pub mels: u32,
    pub frames: u32,
    pub seconds: f64,
}

/// The log-mel the bound model hears, as its program's `meta.audio` states
/// it: `{"rate", "mels", "n_fft", "hop"}`.
fn hearing() -> Result<media::mel::Spec, String> {
    let m = crate::model::model();
    let none = || {
        Fault::NoAudioFrontEnd {
            model: m.name().to_string(),
        }
        .to_string()
    };
    let meta: serde_json::Value = serde_json::from_str(m.meta()).map_err(|_| none())?;
    let audio = meta.get("audio").ok_or_else(none)?;
    let figure = |key: &str| {
        audio
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("the model's `meta.audio` states no `{key}`"))
    };
    Ok(media::mel::Spec {
        rate: u32::try_from(figure("rate")?).map_err(|e| e.to_string())?,
        mels: figure("mels")? as usize,
        n_fft: figure("n_fft")? as usize,
        hop: figure("hop")? as usize,
    })
}

/// `bytes`, a WAV file, as `spec` hears it.
pub fn hear(bytes: &[u8], spec: media::mel::Spec) -> Result<Audio, String> {
    let samples = media::clip::wav(bytes, spec.rate).map_err(|f| f.to_string())?;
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
        seconds: samples.len() as f64 / f64::from(spec.rate),
    })
}

impl Audio {
    /// `count` runs of `len` frames from `start`, each `[mels][len]`
    /// row-major, one after the next: the cell `to-channel` puts.
    pub fn runs(&self, start: u32, len: u32, count: u32) -> Result<Vec<f32>, String> {
        let (start, len, count) = (start as usize, len as usize, count as usize);
        let frames = self.frames as usize;
        if len == 0 || count == 0 || start + len * count > frames {
            return Err(format!(
                "audio.to-channel: {count} runs of {len} frames from {start} are no part of the clip's {frames}"
            ));
        }
        let mut out = Vec::with_capacity(count * self.mels as usize * len);
        for c in 0..count {
            for m in 0..self.mels as usize {
                let at = m * frames + start + c * len;
                out.extend_from_slice(&self.mel[at..at + len]);
            }
        }
        Ok(out)
    }

    #[must_use]
    pub fn digest(&self) -> Vec<u8> {
        let mut h = blake3::Hasher::new();
        h.update(b"pie:media-audio:v1");
        h.update(&self.mels.to_le_bytes());
        h.update(&self.frames.to_le_bytes());
        for v in self.mel.iter() {
            h.update(&v.to_le_bytes());
        }
        h.finalize().as_bytes().to_vec()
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
        tokens => tokens,
    };
    Ok(match patches.min(fire) {
        usize::MAX => 0,
        blocks => u32::try_from(blocks).unwrap_or(u32::MAX),
    })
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
    picture_blocks()?;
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
        let bytes = self.ctx().table.get(&b)?.data.clone();
        let heard = hearing().and_then(|spec| hear(&bytes, spec));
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

    async fn to_channel(
        &mut self,
        this: Resource<Audio>,
        ch: Resource<super::forward::Channel>,
        start: u32,
        len: u32,
        count: u32,
    ) -> Result<Result<(), String>> {
        let values = match self.ctx().table.get(&this)?.runs(start, len, count) {
            Ok(values) => values,
            Err(why) => return Ok(Err(why)),
        };
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in &values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let cell = self.ctx().table.get(&ch)?.cell.clone();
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
    }

    const SPEC: media::mel::Spec = media::mel::Spec {
        rate: 16_000,
        mels: 8,
        n_fft: 400,
        hop: 160,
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
        };
        // Band 0 is 0..6, band 1 is 6..12: two runs of 2 from frame 1.
        assert_eq!(
            audio.runs(1, 2, 2).unwrap(),
            [1.0, 2.0, 7.0, 8.0, 3.0, 4.0, 9.0, 10.0]
        );
        assert!(audio.runs(5, 2, 1).is_err());
        assert!(audio.runs(0, 0, 1).is_err());
    }
}
