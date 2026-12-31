//! Samples as the bytes a client plays: 16-bit little-endian PCM, alone or
//! behind a WAV header. A streamed WAV's header states no length (every
//! size `0xFFFFFFFF`), as players take for a stream; a whole one states it.

use crate::request::Encoding;

/// `samples` in [-1, 1] as 16-bit little-endian PCM.
pub fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|&x| ((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        .collect()
}

/// A 16-bit WAV header of `channels` at `rate` Hz for `data` bytes of samples,
/// or for a stream of unknown length.
pub fn wav_header(rate: u32, channels: u16, data: Option<u32>) -> [u8; 44] {
    let (riff, data) = match data {
        Some(n) => (36u32.saturating_add(n), n),
        None => (u32::MAX, u32::MAX),
    };
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&riff.to_le_bytes());
    h[8..16].copy_from_slice(b"WAVEfmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes());
    h[22..24].copy_from_slice(&channels.to_le_bytes());
    h[24..28].copy_from_slice(&rate.to_le_bytes());
    h[28..32].copy_from_slice(&(rate * 2 * u32::from(channels)).to_le_bytes());
    h[32..34].copy_from_slice(&(2 * channels).to_le_bytes());
    h[34..36].copy_from_slice(&16u16.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data.to_le_bytes());
    h
}

/// The content type of `encoding`.
pub fn content_type(encoding: Encoding) -> &'static str {
    match encoding {
        Encoding::Wav => "audio/wav",
        Encoding::Pcm => "audio/pcm",
    }
}

/// What a stream of `channels` in `encoding` opens with, ahead of its samples.
pub fn stream_head(encoding: Encoding, rate: u32, channels: u16) -> Vec<u8> {
    match encoding {
        Encoding::Wav => wav_header(rate, channels, None).to_vec(),
        Encoding::Pcm => Vec::new(),
    }
}

/// `samples`, those of `channels` by turns, as a stream in `encoding` holds
/// them: raw PCM is one channel, their mean.
pub fn piece(encoding: Encoding, channels: u16, samples: &[f32]) -> Vec<u8> {
    let channels = usize::from(channels);
    match encoding {
        Encoding::Pcm if channels > 1 => {
            let mean = |at: &[f32]| at.iter().sum::<f32>() / channels as f32;
            pcm16(&samples.chunks(channels).map(mean).collect::<Vec<f32>>())
        }
        _ => pcm16(samples),
    }
}

/// `samples` whole, of one channel, in `encoding`.
pub fn whole(encoding: Encoding, rate: u32, samples: &[f32]) -> Vec<u8> {
    let pcm = pcm16(samples);
    match encoding {
        Encoding::Wav => {
            let mut out = wav_header(rate, 1, Some(pcm.len() as u32)).to_vec();
            out.extend(pcm);
            out
        }
        Encoding::Pcm => pcm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_are_clamped_and_rounded_to_sixteen_bits() {
        assert_eq!(
            pcm16(&[0.0, 1.0, -1.0, 2.0, 0.5]),
            [0, 0, 0xff, 0x7f, 0x01, 0x80, 0xff, 0x7f, 0x00, 0x40]
        );
    }

    #[test]
    fn a_whole_wav_states_its_length_and_a_stream_none() {
        let wav = whole(Encoding::Wav, 24_000, &[0.0; 3]);
        assert_eq!(wav.len(), 50);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 42);
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 24_000);
        assert_eq!(u32::from_le_bytes(wav[28..32].try_into().unwrap()), 48_000);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 6);
        let head = stream_head(Encoding::Wav, 24_000, 1);
        assert_eq!(&head[4..8], &[0xff; 4]);
        assert_eq!(&head[40..44], &[0xff; 4]);
        assert!(stream_head(Encoding::Pcm, 24_000, 1).is_empty());
        assert_eq!(whole(Encoding::Pcm, 24_000, &[0.5]), [0x00, 0x40]);
        let stereo = stream_head(Encoding::Wav, 48_000, 2);
        assert_eq!(
            stereo[22..36],
            [2, 0, 0x80, 0xbb, 0, 0, 0, 0xee, 2, 0, 4, 0, 16, 0]
        );
        assert_eq!(
            piece(Encoding::Pcm, 2, &[0.5, -0.5, 1.0, 1.0]),
            [0, 0, 0xff, 0x7f]
        );
        assert_eq!(content_type(Encoding::Pcm), "audio/pcm");
    }
}
