//! Session resources. The SDK never needs a native codec or a device pointer.
use super::{Error, Session, Tensor};
use spec_macros::{sketch, spec};
use std::ops::Range;

pub struct Blob(u64);
pub struct Clip(u64);
pub struct Frames(u64);
pub struct Pcm(u64);

pub enum Resource {
    Frames(Frames),
    Pcm(Pcm),
}
pub enum Kind {
    Frames,
    Pcm,
}
pub enum Video {
    Auto,
    H264,
    Av1,
}
pub enum Format {
    Png,
    Jpeg,
    WebP,
    RawRgb8,
    Y4m,
    Mp4(Video),
    Wav16,
    RawF32Le,
}
pub enum Filter {
    Box,
    Bilinear,
    Hamming,
    Bicubic,
    Lanczos,
    BilinearNoAntialias,
    BicubicNoAntialias,
}
pub enum Border {
    Color([u8; 4]),
    Reflect,
    Symmetric,
}
pub enum Transform {
    Resize(u32, u32, Filter),
    Crop {
        left: i64,
        top: i64,
        width: u32,
        height: u32,
        border: Border,
    },
    Over([u8; 3], bool),
    Checkers([u8; 2], u32, bool),
}
pub struct Geometry {
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub frame_period: Option<(u64, u32)>,
}

pub enum Pixels {
    Rgb8,
    Rgba8,
    RgbSignedF32,
    RgbaSignedF32,
}

pub enum Support {
    Unsupported,
    Unknown,
    Supported,
}
pub struct Capability {
    pub status: Support,
    pub min: Option<(u32, u32)>,
    pub max: Option<(u32, u32)>,
    pub multiple: Option<(u32, u32)>,
}

impl Blob {
    pub fn info(&self) -> Result<(u64, String), Error> {
        sketch!("Return this view's length and content type.")
    }
    #[spec(
        "Share immutable backing. Preserve MIME type, bounded find, partial reads and explicit export of original bytes. Reject invalid slice bounds."
    )]
    pub fn slice(&self, range: Range<u64>, mime: &str) -> Result<Self, Error> {
        sketch!("Validate the range in this view and retain the backing.")
    }
    pub fn read(&self, offset: u64, limit: u64) -> Result<Vec<u8>, Error> {
        sketch!("Return at most the requested bytes from this offset.")
    }
    pub fn find(&self, bytes: &[u8], start: u64) -> Result<Option<u64>, Error> {
        sketch!("Search within this view only.")
    }
    pub async fn open(&self) -> Result<Clip, Error> {
        sketch!("Pin the encoded source and open its index.")
    }
    pub async fn image(&self, alpha: bool) -> Result<Frames, Error> {
        sketch!("Decode at the original geometry.")
    }
    pub async fn audio(&self, mono: bool) -> Result<Pcm, Error> {
        sketch!("Decode at the original sample rate.")
    }
}
impl Clip {
    pub fn info(&self) -> Result<(Geometry, bool), Error> {
        sketch!("Return oriented geometry, rate if known and audio presence.")
    }
    pub async fn frames(
        &self,
        indices: &[u32],
        resize: Option<(u32, u32, Filter)>,
    ) -> Result<Frames, Error> {
        sketch!("Select display indices including duplicates. Preserve timing.")
    }
}
impl Frames {
    pub fn presentation(&self, index: u32) -> Result<Option<(i64, u32)>, Error> {
        sketch!("Return the original presentation tick and positive time base if known.")
    }
    pub fn geometry(&self) -> Result<Geometry, Error> {
        sketch!("Return dimensions, count and known period.")
    }
    pub async fn transform(&self, op: Transform) -> Result<Self, Error> {
        sketch!("Apply only this operation. Signed crops also express padding.")
    }
    pub async fn select(&self, indices: &[u32]) -> Result<Self, Error> {
        sketch!("Retain timing and alpha for each requested frame.")
    }
    pub async fn concat(parts: &[Frames]) -> Result<Self, Error> {
        sketch!("Validate compatibility before joining in order.")
    }
    #[spec(
        "Expose THWC with the selected channels and range. Fill absent alpha with opaque. Signed f32 maps byte endpoints to -1 and 1."
    )]
    pub async fn tensor(&self, pixels: Pixels) -> Result<Tensor, Error> {
        sketch!("Bind an authorized tensor without a guest-memory round trip.")
    }
    pub async fn encode(&self, format: Format, audio: Option<&Pcm>) -> Result<Blob, Error> {
        sketch!("Validate frame count and requested codec. Only MP4 accepts audio.")
    }
}
impl Pcm {
    pub fn samples(&self, range: Range<u64>) -> Result<Vec<f32>, Error> {
        sketch!("Export only the requested valid time steps across all channels.")
    }
    pub fn info(&self) -> Result<(u32, u32, u64), Error> {
        sketch!("Return rate, channels and valid time steps.")
    }
    pub async fn slice(&self, range: Range<u64>) -> Result<Self, Error> {
        sketch!("Return the waveform interval for a new independent analysis.")
    }
    pub async fn tensor(&self) -> Result<Tensor, Error> {
        sketch!("Expose valid interleaved f32 as time by channel. Keep rate explicit.")
    }
    pub async fn encode(&self, format: Format) -> Result<Blob, Error> {
        sketch!("Write WAV16 or interleaved raw f32 LE.")
    }
}

impl Resource {
    #[spec(
        "Allow a content hint for application caches. Include geometry, channels, timing and actual data. An application combines ordered transforms, placement and options separately. This hint grants no state reuse."
    )]
    pub async fn digest(&self) -> Result<Vec<u8>, Error> {
        sketch!("Compute over the immutable value without exporting its full contents.")
    }
}

impl Session {
    #[spec(
        "Use the same checks as encoding to a blob. Honor backpressure. Never retry an interrupted stream implicitly."
    )]
    pub async fn send_media(
        &self,
        source: &Resource,
        format: Format,
        audio: Option<&Pcm>,
        name: Option<&str>,
    ) -> Result<(), Error> {
        sketch!("Encode directly to an authorized attachment sink and finish once.")
    }
    #[spec(
        "Check the exact requested output, including codec, geometry and sound. Unknown never guarantees admission. This query cannot reserve resources or launch work."
    )]
    pub fn encode_capability(
        &self,
        format: Format,
        geometry: Option<&Geometry>,
        sound: bool,
    ) -> Result<Capability, Error> {
        sketch!("Query only enabled providers on this host. Preserve probe failures.")
    }
    pub async fn receive_file(&self, name: Option<&str>) -> Result<Option<Blob>, Error> {
        sketch!(
            "Look up a named attachment or await the next file. Preserve MIME and cancellation."
        )
    }
    pub async fn send_file(&self, body: &Blob, name: Option<&str>) -> Result<(), Error> {
        sketch!(
            "Send the host-backed file under flow control without exporting its bytes to the guest."
        )
    }
    pub fn rgb8(&self, bytes: &[u8], geometry: Geometry) -> Result<Frames, Error> {
        sketch!("Validate and admit exactly three bytes per pixel.")
    }
    pub fn samples(&self, data: &[f32], rate: u32, channels: u32) -> Result<Pcm, Error> {
        sketch!("Validate whole interleaved time steps before creating the resource.")
    }
    pub fn blob(&self, data: &[u8], mime: &str) -> Result<Blob, Error> {
        sketch!("Create a bounded immutable attachment.")
    }
    #[spec(
        "Validate THWC geometry and type. Clamp signed channels to [-1,1] and round to the nearest byte. Preserve alpha where requested."
    )]
    pub async fn frames(
        &self,
        data: &Tensor,
        pixels: Pixels,
        geometry: Geometry,
    ) -> Result<Frames, Error> {
        sketch!("Wait for authorized completion. Propagate failure without publishing a handle.")
    }
    pub async fn pcm(&self, data: &Tensor, rate: u32) -> Result<Pcm, Error> {
        sketch!("Check time by channel f32 and nonzero sample rate.")
    }
    #[spec("A wrong type leaves the slot unchanged. A successful take removes it once.")]
    pub fn take_media(&self, name: &str, kind: Kind) -> Result<Option<Resource>, Error> {
        sketch!("Resolve the named authorized loan in this session.")
    }
    #[spec(
        "Consume the local handle even on failure. Never replace an occupied or mismatched slot."
    )]
    pub fn give_media(&self, name: &str, resource: Resource) -> Result<(), Error> {
        sketch!("Return to the named session slot after outstanding operations finish.")
    }
}
