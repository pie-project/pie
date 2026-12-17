//! A clip's samples: a WAV file (integer PCM of 8 to 32 bits, or 32/64-bit
//! float, any channel count, any rate), mixed to mono and resampled to the
//! rate a model hears. Other containers are named in the refusal, so a
//! client knows what to send.

use crate::front::Fault;

fn refuse(message: impl Into<String>) -> Fault {
    Fault::Decode(message.into())
}

/// What `bytes` look like, for a file that is not a WAV.
fn container(bytes: &[u8]) -> Option<&'static str> {
    Some(match bytes {
        [b'f', b'L', b'a', b'C', ..] => "FLAC",
        [b'O', b'g', b'g', b'S', ..] => "Ogg",
        [b'I', b'D', b'3', ..] | [0xff, 0xe0..=0xff, ..] => "MP3",
        [0x1a, 0x45, 0xdf, 0xa3, ..] => "WebM",
        [_, _, _, _, b'f', b't', b'y', b'p', ..] => "MP4",
        _ => return None,
    })
}

/// A WAV file's samples, mono, at `rate` Hz.
pub fn wav(bytes: &[u8], rate: u32) -> crate::front::Result<Vec<f32>> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(refuse(match container(bytes) {
            Some(kind) => format!("the file is {kind}: send WAV (PCM or float)"),
            None => "the file is not a WAV file".to_string(),
        }));
    }
    let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let u32_at =
        |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let (mut format, mut channels, mut from_rate, mut depth) = (0u16, 0usize, 0u32, 0u16);
    let mut at = 12usize;
    let mut data: Option<&[u8]> = None;
    while at.saturating_add(8) <= bytes.len() {
        let size = u32_at(at + 4) as usize;
        let body = &bytes[at + 8..(at + 8).saturating_add(size).min(bytes.len())];
        match &bytes[at..at + 4] {
            b"fmt " if body.len() >= 16 => {
                format = u16_at(at + 8);
                channels = usize::from(u16_at(at + 10));
                from_rate = u32_at(at + 12);
                depth = u16_at(at + 22);
                // WAVE_FORMAT_EXTENSIBLE: the format is the sub-format's.
                if format == 0xfffe && body.len() >= 26 {
                    format = u16_at(at + 8 + 24);
                }
            }
            b"data" => data = Some(body),
            _ => {}
        }
        // A streamed file's data chunk states no length (0xffffffff): it
        // runs to the end, and on a 32-bit target the next chunk's offset
        // would not fit.
        match (at + 8)
            .checked_add(size)
            .and_then(|n| n.checked_add(size & 1))
        {
            Some(next) => at = next,
            None => break,
        }
    }
    let data = data.ok_or_else(|| refuse("the WAV file has no data chunk"))?;
    if channels == 0 || from_rate == 0 {
        return Err(refuse("the WAV file has no format chunk"));
    }
    let width = usize::from(depth).div_ceil(8);
    let sample: fn(&[u8]) -> f32 = match (format, depth) {
        (1, 8) => |s| (f32::from(s[0]) - 128.0) / 128.0,
        (1, 16) => |s| f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0,
        (1, 24) => |s| (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
        (1, 32) => |s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
        (3, 32) => |s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        (3, 64) => |s| f64::from_le_bytes(s[..8].try_into().unwrap_or([0; 8])) as f32,
        _ => {
            return Err(refuse(format!(
                "a WAV of format {format} at {depth} bits is not read here: send PCM or float"
            )));
        }
    };
    let frames: Vec<f32> = data
        .chunks_exact(width * channels)
        .map(|frame| frame.chunks_exact(width).map(sample).sum::<f32>() / channels as f32)
        .collect();
    Ok(resample(&frames, from_rate, rate))
}

/// `samples` at `from` Hz, linearly interpolated to `to` Hz.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let out = (samples.len() as u64 * u64::from(to) / u64::from(from)) as usize;
    let last = samples.len() - 1;
    (0..out)
        .map(|i| {
            let x = i as f64 * f64::from(from) / f64::from(to);
            let j = x as usize;
            let t = (x - j as f64) as f32;
            let (a, b) = (samples[j.min(last)], samples[(j + 1).min(last)]);
            a + (b - a) * t
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_every_case() {
        every_pcm_depth_and_float_reads_to_the_same_samples();
        a_streamed_file_without_a_data_length_reads_to_its_end();
        stereo_is_mixed_and_the_rate_is_resampled();
        another_container_is_named_in_the_refusal();
    }

    /// A WAV file of `frames`, each `channels` samples of `depth` bits.
    fn wav_of(format: u16, depth: u16, channels: u16, rate: u32, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(b"RIFF");
        out.extend((36 + data.len() as u32).to_le_bytes());
        out.extend(b"WAVEfmt ");
        out.extend(16u32.to_le_bytes());
        out.extend(format.to_le_bytes());
        out.extend(channels.to_le_bytes());
        out.extend(rate.to_le_bytes());
        let block = channels * depth / 8;
        out.extend((rate * u32::from(block)).to_le_bytes());
        out.extend(block.to_le_bytes());
        out.extend(depth.to_le_bytes());
        out.extend(b"LIST");
        out.extend(3u32.to_le_bytes());
        out.extend(b"abc\0");
        out.extend(b"data");
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(data);
        out
    }

    fn every_pcm_depth_and_float_reads_to_the_same_samples() {
        let rate = 16_000;
        let pcm16: Vec<u8> = [16384i16, -32768]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(
            wav(&wav_of(1, 16, 1, rate, &pcm16), rate).unwrap(),
            [0.5, -1.0]
        );
        assert_eq!(
            wav(&wav_of(1, 8, 1, rate, &[192, 0]), rate).unwrap(),
            [0.5, -1.0]
        );
        let pcm24 = [0x00, 0x00, 0x40, 0x00, 0x00, 0x80];
        assert_eq!(
            wav(&wav_of(1, 24, 1, rate, &pcm24), rate).unwrap(),
            [0.5, -1.0]
        );
        let f32s: Vec<u8> = [0.5f32, -1.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(
            wav(&wav_of(3, 32, 1, rate, &f32s), rate).unwrap(),
            [0.5, -1.0]
        );
    }

    fn a_streamed_file_without_a_data_length_reads_to_its_end() {
        let pcm16: Vec<u8> = [16384i16, -32768]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let mut streamed = wav_of(1, 16, 1, 16_000, &pcm16);
        let at = streamed.len() - pcm16.len() - 4;
        streamed[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        streamed[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(wav(&streamed, 16_000).unwrap(), [0.5, -1.0]);
    }

    fn stereo_is_mixed_and_the_rate_is_resampled() {
        let stereo: Vec<u8> = [16384i16, 0, 16384, 0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(
            wav(&wav_of(1, 16, 2, 16_000, &stereo), 16_000).unwrap(),
            [0.25, 0.25]
        );
        let ramp: Vec<f32> = (0..48).map(|i| i as f32).collect();
        let down = resample(&ramp, 48_000, 16_000);
        assert_eq!(down.len(), 16);
        assert_eq!(down[1], 3.0);
        let up = resample(&[0.0, 1.0], 8_000, 16_000);
        assert_eq!(up, [0.0, 0.5, 1.0, 1.0]);
    }

    fn another_container_is_named_in_the_refusal() {
        let refused = |b: &[u8]| wav(b, 16_000).unwrap_err();
        assert!(refused(b"fLaC\0\0\0\x22").to_string().contains("FLAC"));
        assert!(refused(b"ID3\x04\0\0\0\0").to_string().contains("MP3"));
        assert!(refused(b"\0\0\0\x20ftypM4A ").to_string().contains("MP4"));
        assert!(refused(b"hello").to_string().contains("not a WAV"));
        let pcm12 = wav_of(1, 12, 1, 16_000, &[0, 0]);
        assert!(refused(&pcm12).to_string().contains("12 bits"));
    }
}
