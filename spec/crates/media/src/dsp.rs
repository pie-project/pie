//! Operations with explicit numerical choices. No model presets.
use super::{Error, Job, Pcm};
use spec_macros::{sketch, spec};
use std::num::NonZeroU32;

pub enum Filter {
    Hann,
    Sharp,
    Kaiser { width: u32, rolloff: f64, beta: f64 },
}

pub struct Resampler {
    source: NonZeroU32,
    destination: NonZeroU32,
    channels: NonZeroU32,
    filter: Filter,
}

impl Resampler {
    pub fn new(
        source: NonZeroU32,
        destination: NonZeroU32,
        channels: NonZeroU32,
        filter: Filter,
    ) -> Result<Self, Error> {
        sketch!("Validate parameters and retain phase and filter history across pushes.")
    }
    #[spec(
        "Process whole interleaved channel groups. Every chunking including empty chunks followed by finish equals one pass at this precision. Never pad an internal boundary."
    )]
    pub fn push(&mut self, samples: &[f32], job: &mut Job<'_>) -> Result<Pcm, Error> {
        sketch!("Emit only settled samples. Preserve fractional phase.")
    }
    #[spec("Flush the tail once with the selected boundary rule and exact output length.")]
    pub fn finish(self, job: &mut Job<'_>) -> Result<Pcm, Error> {
        sketch!("Finish even when the last push emitted nothing.")
    }
}

pub enum Window {
    HannPeriodic,
    HannSymmetric,
    Hamming,
    Povey,
}
pub enum Edge {
    Reflect,
    Zero,
    Drop,
}
pub struct Analysis {
    pub fft: u32,
    pub width: u32,
    pub hop: u32,
    pub window: Window,
    pub padding: (u32, u32, Edge),
    pub subtract_frame_mean: bool,
    pub pre_emphasis: Option<f64>,
}
pub enum Spectrum {
    Power,
    Magnitude { floor: f64 },
}
pub enum Bank {
    Slaney,
    Htk,
    Kaldi,
}
pub enum Scale {
    Linear,
    Log { base: f64, floor: f64, offset: f64 },
}
pub enum Normalize {
    None,
    FixedFloor {
        floor: f64,
        shift: f64,
        divisor: f64,
    },
    Peak {
        range: f64,
        shift: f64,
        divisor: f64,
    },
    Standardize {
        per_band: bool,
        correction: u32,
        epsilon: f64,
        before_sqrt: bool,
    },
}
pub struct Mel {
    pub bands: u32,
    /// Drop trailing analysis frames before peak or variance calculation.
    pub trim: u32,
    pub limits_hz: (f64, f64),
    pub bank: Bank,
    pub spectrum: Spectrum,
    pub scale: Scale,
    pub normalize: Normalize,
}
pub struct Features {
    pub values: Vec<f32>,
    pub bands: u32,
    pub frames: u32,
    pub valid: u32,
}

impl Analysis {
    #[spec(
        "Use one channel, explicit padding, frame order and window placement. Preserve phase. Report invalid lengths and unsupported numerical choices."
    )]
    pub fn stft(&self, pcm: &Pcm, job: &mut Job<'_>) -> Result<Vec<[f32; 2]>, Error> {
        sketch!(
            "Remove the requested frame mean, apply emphasis, window and transform. Return nonnegative frequency bins per frame."
        )
    }
    #[spec(
        "Validate complete spectra and requested length. Invert with the same window and normalize overlapping frames before trimming."
    )]
    pub fn inverse(
        &self,
        bins: &[[f32; 2]],
        length: u64,
        rate: NonZeroU32,
        job: &mut Job<'_>,
    ) -> Result<Pcm, Error> {
        sketch!("Reject an uncovered requested sample.")
    }
    #[spec(
        "Specify band bounds, spectrum, log, normalization scope, denominator and epsilon placement. Slaney uses unit area and HTK unit height. Apply a magnitude floor to power before the square root. Drop trim frames before normalization. Fixed flooring never consults future frames. Keep valid and padded lengths distinct."
    )]
    pub fn mel(&self, pcm: &Pcm, spec: &Mel, job: &mut Job<'_>) -> Result<Features, Error> {
        sketch!(
            "Analyze this waveform independently. Return band-major data with documented rounding."
        )
    }
}

impl Features {
    #[spec(
        "Slice analyzed frames in caller order, zero pad to the requested width and transpose only when requested. Never recompute windowing or normalization."
    )]
    pub fn runs(
        &self,
        starts: &[u64],
        width: u32,
        frame_major: bool,
        job: &mut Job<'_>,
    ) -> Result<Vec<f32>, Error> {
        sketch!("Check storage shape, valid length, ranges and total output size.")
    }
}
