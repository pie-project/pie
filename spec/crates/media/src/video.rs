use super::{Codecs, Error, Filter, Frames, Job, Pcm, Size, Support, Time};
use spec_macros::{sketch, spec};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Auto,
    H264,
    Av1,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    Y4m,
    Mp4(Codec),
}

#[derive(Clone, Copy)]
pub struct Bounds {
    pub min: Size,
    pub max: Size,
    pub multiple: Size,
}

impl Bounds {
    pub fn admits(&self, s: Size) -> bool {
        let valid = |n: u32, lo, hi, step: u32| {
            n > 0 && n >= lo && n <= hi && step > 0 && n.is_multiple_of(step)
        };
        valid(s.width, self.min.width, self.max.width, self.multiple.width)
            && valid(
                s.height,
                self.min.height,
                self.max.height,
                self.multiple.height,
            )
    }
}

pub struct Capability {
    pub support: Support,
    pub bounds: Option<Bounds>,
}

#[spec(
    "An injected hardware codec accepts host RGB. Keep device selection, probe lifetime, sessions and native errors inside the instance. Verify actual size and pixel format on use."
)]
pub trait H264: Send + Sync {
    fn capability(&self) -> Result<Capability, Error>;
    fn encode(&self, frames: &Frames, job: &mut Job<'_>) -> Result<Vec<Vec<u8>>, Error>;
}

#[spec(
    "Optional decoder supplied by the application. For FFmpeg the application provides the executable, scratch location and process limits. No PATH search. On cancellation terminate and reap helpers."
)]
pub trait Decoder: Send + Sync {
    fn open(&self, source: Arc<[u8]>, job: &mut Job<'_>) -> Result<Box<dyn Reader>, Error>;
}

pub struct Providers {
    pub h264: Option<Box<dyn H264>>,
    pub software_av1: bool,
    pub external: Option<Box<dyn Decoder>>,
}

pub struct Info {
    pub size: Size,
    pub count: u32,
    pub frame_period: Option<Time>,
    pub has_audio: bool,
}

pub trait Reader {
    fn info(&self) -> &Info;
    fn read(
        &self,
        indices: &[u32],
        resize: Option<(Size, Filter)>,
        job: &mut Job<'_>,
    ) -> Result<Frames, Error>;
}

pub struct Clip {
    source: Arc<[u8]>,
    reader: Box<dyn Reader>,
}

impl Clip {
    pub fn info(&self) -> &Info {
        self.reader.info()
    }
    #[spec(
        "Use display indices. Validate the entire selection, preserve order and duplicates. Honor edit lists, decode reordering, keyframes, rotation and presentation times. Report geometry after rotation.",
        "Charge every decoded source frame including preroll. Resize only as requested. A failure yields no partial selection."
    )]
    pub fn frames(
        &self,
        indices: &[u32],
        resize: Option<(Size, Filter)>,
        job: &mut Job<'_>,
    ) -> Result<Frames, Error> {
        sketch!("Read only from the indexed source, restoring caller order after decode.")
    }
}

impl Codecs {
    #[spec(
        "Index without expanding the entire video. Read Y4M, MP4 and QuickTime, plus stills and animated GIF when enabled. Preserve absent frame rate and track metadata.",
        "Support progressive H.264 8-bit 4:2:0 including WebAssembly and native AV1 8/10-bit 4:2:0. Only Unsupported may try the explicitly supplied external reader."
    )]
    pub fn open(&self, source: Arc<[u8]>, job: &mut Job<'_>) -> Result<Clip, Error> {
        sketch!("Validate offsets and lengths and pin the immutable source to its reader.")
    }

    #[spec(
        "Probe this RGB output request. Report known min, max and alignment independently of unknown restrictions. Even dimensions are required for these 4:2:0 encoders. Unknown is no guarantee.",
        "Auto permits H.264 when available and native software AV1 otherwise. An explicit codec cannot change. Browser MP4 output is unsupported without an enabled writer."
    )]
    pub fn capability(&self, format: Container, size: Size) -> Result<Capability, Error> {
        sketch!("Use the same selection and constraints as encoding. Surface probe failures.")
    }

    #[spec(
        "Require explicit usable timing. Reject audio outside MP4. Preserve timing and keys, mux H.264 Annex B including SPS/PPS as avcC or AV1 with av1C. Fit interleaved PCM16 ipcm to video duration by trimming or silence.",
        "Composite alpha over white for legacy opaque formats. Respect plane strides, color matrix, chroma, range and rounding for RGB, I420 and NV12. Reject unsupported conversions."
    )]
    pub fn encode_video(
        &self,
        frames: &Frames,
        format: Container,
        audio: Option<&Pcm>,
        job: &mut Job<'_>,
    ) -> Result<Vec<u8>, Error> {
        sketch!(
            "Check admission again, encode and finalize the bounded container. Propagate failures after selection."
        )
    }
}
