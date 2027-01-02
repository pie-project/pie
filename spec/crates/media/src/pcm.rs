use super::{Error, Job};
use spec_macros::{sketch, spec};
use std::{num::NonZeroU32, sync::Arc};

#[derive(Clone)]
#[spec(
    "Interleaved f32 in declared channel order. Preserve valid time steps separately from padded storage. No implicit rate change."
)]
pub struct Pcm {
    samples: Arc<[f32]>,
    rate: NonZeroU32,
    channels: NonZeroU32,
    valid: u64,
}

impl Pcm {
    #[spec(
        "Wrap already admitted sample storage. Callers charge bytes before allocating or retaining the supplied backing."
    )]
    pub fn new(
        samples: Arc<[f32]>,
        rate: NonZeroU32,
        channels: NonZeroU32,
        valid: u64,
    ) -> Result<Self, Error> {
        let n = samples.len() as u64;
        let c = u64::from(channels.get());
        if !n.is_multiple_of(c) || valid > n / c {
            return Err(Error::Invalid);
        }
        Ok(Self {
            samples,
            rate,
            channels,
            valid,
        })
    }
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }
    pub fn rate(&self) -> u32 {
        self.rate.get()
    }
    pub fn channels(&self) -> u32 {
        self.channels.get()
    }
    pub fn valid(&self) -> u64 {
        self.valid
    }

    #[spec(
        "Slice valid time steps across all channels. Do not reuse a previous analysis or its padding."
    )]
    pub fn slice(&self, range: std::ops::Range<u64>, job: &mut Job<'_>) -> Result<Self, Error> {
        sketch!("Reject reversed or out-of-range spans and preserve rate.")
    }
}

#[cfg(feature = "audio")]
pub enum AudioFormat {
    Wav16,
    RawF32Le,
    ALaw,
    MuLaw,
}
#[cfg(feature = "audio")]
pub enum AudioInput {
    Container,
    ALaw(NonZeroU32),
    MuLaw(NonZeroU32),
}

#[cfg(feature = "audio")]
impl super::Codecs {
    #[spec(
        "Read WAV integer PCM 8 through 32 bits, float 32/64 and extensible headers, FLAC, MP3, AAC, Vorbis and Opus including MP4, Ogg and WebM. Handle explicit G.711 separately.",
        "Respect stream trim and original rate. Mix down only on request. Preserve channel order otherwise or report unsupported."
    )]
    pub fn audio(
        &self,
        source: &[u8],
        input: AudioInput,
        mono: bool,
        job: &mut Job<'_>,
    ) -> Result<Pcm, Error> {
        sketch!(
            "Bound expansion and reject truncated packets. A later explicit resample chooses its filter."
        )
    }
    #[spec(
        "Write valid samples only. Preserve interleaving, WAV lengths, little-endian raw floats and the selected G.711 law. Reject incompatible channels."
    )]
    pub fn encode_audio(
        &self,
        pcm: &Pcm,
        format: AudioFormat,
        job: &mut Job<'_>,
    ) -> Result<Vec<u8>, Error> {
        sketch!("Check output size, clamp and round according to the selected sample encoding.")
    }
}
