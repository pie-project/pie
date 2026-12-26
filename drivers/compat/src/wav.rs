//! A WAV's samples: integer PCM of 16, 24 or 32 bits, or 32-bit float.

/// A sound: its samples, a frame's channels together, and the rate and count of
/// channels they are at.
#[derive(Debug, PartialEq)]
pub struct Wav {
    pub samples: Vec<f32>,
    pub rate: u32,
    pub channels: u32,
}

/// The sound `bytes` hold.
///
/// # Errors
///
/// Bytes that are no WAV, or samples of another kind.
pub fn read(bytes: &[u8]) -> Result<Wav, String> {
    let riff = bytes.get(..4) == Some(b"RIFF") && bytes.get(8..12) == Some(b"WAVE");
    if !riff {
        return Err("it is no WAV".into());
    }
    let u16_at =
        |b: &[u8], at: usize| Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?));
    let u32_at =
        |b: &[u8], at: usize| Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?));
    let (mut at, mut format) = (12, None);
    while let Some(size) = u32_at(bytes, at + 4) {
        let body = &bytes[at + 8..];
        // (a stream's writer may state a length it did not know)
        let body = &body[..body.len().min(size as usize)];
        match &bytes[at..at + 4] {
            b"fmt " => {
                let told = (|| {
                    let kind = match u16_at(body, 0)? {
                        // (extensible: its kind opens the subformat's id)
                        0xFFFE => u16_at(body, 24)?,
                        kind => kind,
                    };
                    Some((kind, u16_at(body, 2)?, u32_at(body, 4)?, u16_at(body, 14)?))
                })();
                format = Some(told.ok_or("its format is cut short")?);
            }
            b"data" => {
                let (kind, channels, rate, bits) = format.ok_or("it states no format")?;
                let scaled = |b: &[u8]| {
                    // (its bytes the high ones of 32 bits)
                    let mut high = [0u8; 4];
                    high[4 - b.len()..].copy_from_slice(b);
                    i32::from_le_bytes(high) as f32 / 2_147_483_648.0
                };
                let samples = match (kind, bits) {
                    (1, 16 | 24 | 32) => body
                        .chunks_exact(usize::from(bits / 8))
                        .map(scaled)
                        .collect(),
                    (3, 32) => {
                        let (whole, _) = body.as_chunks::<4>();
                        whole.iter().map(|b| f32::from_le_bytes(*b)).collect()
                    }
                    _ => {
                        return Err(format!(
                            "its samples are of kind {kind}, {bits} bits: send 16-, 24- or \
                             32-bit PCM or 32-bit float"
                        ));
                    }
                };
                if channels == 0 || body.is_empty() {
                    return Err("it holds no samples".into());
                }
                return Ok(Wav {
                    samples,
                    rate,
                    channels: channels.into(),
                });
            }
            _ => {}
        }
        let next = (at + 8).checked_add((size as usize).saturating_add(size as usize % 2));
        at = match next.filter(|&next| next < bytes.len()) {
            Some(next) => next,
            None => break,
        };
    }
    Err("it holds no samples".into())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_wav_s_samples_are_read_past_its_other_chunks() {
        let mut wav = b"RIFF\0\0\0\0WAVELIST\x03\0\0\0abc\0fmt \x10\0\0\0".to_vec();
        for field in [1u16, 2] {
            wav.extend(field.to_le_bytes());
        }
        wav.extend(44100u32.to_le_bytes());
        wav.extend([0; 6]);
        wav.extend(16u16.to_le_bytes());
        wav.extend(b"data\x04\0\0\0");
        wav.extend([0, 0x40, 0, 0x80]);
        let read = super::read(&wav).unwrap();
        assert_eq!((read.rate, read.channels), (44100, 2));
        assert_eq!(read.samples, [0.5, -1.0]);
        assert!(super::read(b"ID3").is_err());
    }
}
