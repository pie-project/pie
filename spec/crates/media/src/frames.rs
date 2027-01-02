#[cfg(feature = "image")]
use super::Codecs;
use super::{Error, Job};
use spec_macros::{sketch, spec};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Time {
    pub ticks: i64,
    pub ticks_per_second: std::num::NonZeroU32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Timing {
    pub presentation: Time,
    pub duration: Option<Time>,
}

#[derive(Clone, Copy)]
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
    Constant([u8; 4]),
    Reflect,
    Symmetric,
}
pub enum Background {
    Solid([u8; 3]),
    Checkers { greys: [u8; 2], side: u32 },
}

pub enum Transform {
    Resize(Size, Filter),
    Crop {
        left: i64,
        top: i64,
        size: Size,
        outside: Border,
    },
    Composite {
        background: Background,
        nearest: bool,
    },
}

#[derive(Clone)]
#[spec(
    "One or more equal-sized pictures in requested order. A still needs no invented clock. Preserve unknown rates, per-frame presentation times and durations, including repeated selections.",
    "Each immutable frame has interleaved RGB8 and optionally one straight alpha byte per pixel. Share backing across handles. A view keeps all referenced planes alive."
)]
pub struct Frames {
    size: Size,
    count: u32,
    rgb: Arc<[u8]>,
    alpha: Option<Arc<[u8]>>,
    timing: Vec<Option<Timing>>,
}

impl Size {
    pub fn bytes(self, frames: u32, alpha: bool) -> Result<u64, Error> {
        if self.width == 0 || self.height == 0 || frames == 0 {
            return Err(Error::Invalid);
        }
        (u64::from(self.width) * u64::from(self.height))
            .checked_mul(frames.into())
            .and_then(|n| n.checked_mul(if alpha { 4 } else { 3 }))
            .ok_or(Error::Limit)
    }
}

impl Frames {
    #[spec(
        "Check exact plane lengths and one timing entry per frame. Reject zero geometry and invalid duration. Never invent transparency."
    )]
    pub fn new(
        size: Size,
        rgb: Arc<[u8]>,
        alpha: Option<Arc<[u8]>>,
        timing: Vec<Option<Timing>>,
        job: &mut Job<'_>,
    ) -> Result<Self, Error> {
        sketch!("Validate before publishing immutable planes.")
    }
    pub fn size(&self) -> Size {
        self.size
    }
    pub fn count(&self) -> u32 {
        self.count
    }
    pub fn timing(&self) -> &[Option<Timing>] {
        &self.timing
    }
    pub fn rgb(&self) -> &[u8] {
        &self.rgb
    }
    pub fn alpha(&self) -> Option<&[u8]> {
        self.alpha.as_deref()
    }

    #[spec(
        "Preserve selection order, repetitions, timing and alpha. Fail the entire operation on an invalid index."
    )]
    pub fn select(&self, indices: &[u32], job: &mut Job<'_>) -> Result<Self, Error> {
        sketch!("Check every index and output size before copying.")
    }
    #[spec(
        "Require nonempty compatible geometry and timing. Preserve order. Fill missing alpha with opaque when combining with alpha."
    )]
    pub fn concat(parts: &[Self], job: &mut Job<'_>) -> Result<Self, Error> {
        sketch!("Check combined storage and preserve frame boundaries.")
    }
    #[spec(
        "Apply only the requested transform. For antialiased filters match Pillow coordinates, 22-bit weights and byte rounding after each separable pass. For non-antialiased filters use the explicit source-center sampling grid. Resize with premultiplied alpha and restore straight alpha. Distinguish nearest rounding from truncation for composition.",
        "Signed crops may extend outside. Reflect excludes the edge, symmetric repeats it. Reject invalid mirror extents and zero checker size."
    )]
    pub fn transform(&self, op: Transform, job: &mut Job<'_>) -> Result<Self, Error> {
        sketch!("Apply identically to each frame, including its alpha. Preserve times.")
    }
}

#[cfg(feature = "image")]
pub enum StillFormat {
    Png,
    Jpeg { quality: u8 },
    WebP,
}
#[cfg(feature = "image")]
impl Codecs {
    #[spec(
        "Decode PNG, JPEG, GIF or WebP. Apply EXIF orientation once. Preserve GIF timing and disposal. Keep or discard alpha as requested."
    )]
    pub fn image(
        &self,
        source: &[u8],
        keep_alpha: bool,
        job: &mut Job<'_>,
    ) -> Result<Frames, Error> {
        sketch!("Validate the source, dimensions and frame count before expansion.")
    }
    #[spec(
        "Encode one still. Preserve alpha in PNG and lossless WebP. Composite JPEG over white. Raw RGB access returns the exact underlying RGB bytes without alpha or a header. Reject ambiguous frame selection."
    )]
    pub fn still(
        &self,
        frames: &Frames,
        format: StillFormat,
        job: &mut Job<'_>,
    ) -> Result<Vec<u8>, Error> {
        sketch!("Check quality and output bound before publication.")
    }
}
