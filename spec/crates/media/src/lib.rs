//! Standalone codecs and signal processing. Callers choose every transformation.
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

#[cfg(any(feature = "audio", feature = "video", feature = "dsp"))]
mod pcm;
#[cfg(any(feature = "audio", feature = "video", feature = "dsp"))]
pub use pcm::*;
#[cfg(any(feature = "image", feature = "video"))]
mod frames;
#[cfg(any(feature = "image", feature = "video"))]
pub use frames::*;
#[cfg(feature = "video")]
mod video;
#[cfg(feature = "video")]
pub use video::*;
#[cfg(feature = "dsp")]
pub mod dsp;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    Unsupported,
    Limit,
    Cancelled,
    Closed,
    Failed(String),
}

#[derive(Clone, Copy)]
pub struct Limits {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub peak_bytes: u64,
    pub pixels: u64,
    pub samples: u64,
    pub frames: u64,
}

/// One budget across all stages of a request, including retries and preroll.
#[spec_macros::spec(
    "All limits are inclusive. Check products, offsets, peak live storage and cumulative work before allocation or decode. Count skipped pictures, temporary planes, resampling and flush. Zero grants zero.",
    "Poll cancellation between bounded units and while blocked. Stop helpers, release working storage and return Cancelled. Never present a partial value as complete."
)]
pub struct Job<'a> {
    remaining: Limits,
    cancelled: &'a dyn Fn() -> bool,
}
impl<'a> Job<'a> {
    pub fn new(limits: Limits, cancelled: &'a dyn Fn() -> bool) -> Self {
        Self {
            remaining: limits,
            cancelled,
        }
    }
    pub fn check(&self) -> Result<(), Error> {
        if (self.cancelled)() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
    pub fn charge_pixels(&mut self, n: u64) -> Result<(), Error> {
        self.check()?;
        self.remaining.pixels = self.remaining.pixels.checked_sub(n).ok_or(Error::Limit)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Support {
    Supported,
    Unsupported,
    Unknown,
}

#[cfg(any(feature = "image", feature = "video", feature = "audio"))]
#[spec_macros::spec(
    "Construct per instance from explicit providers. Scope probes and caches to that provider, device and generation. No process registry, path lookup or model configuration.",
    "A disabled decoder or encoder affects only that operation. Recheck the exact request at use. Never reinterpret corrupt data, cancellation, limits or execution failure as unsupported."
)]
pub struct Codecs {
    #[cfg(feature = "video")]
    pub video: Providers,
}
