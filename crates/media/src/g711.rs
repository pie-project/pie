//! Telephone audio (ITU-T G.711): a byte a sample at 8 kHz, by the mu-law
//! or the A-law.

/// Which of the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Law {
    Mu,
    A,
}

pub const RATE: u32 = 8000;

impl Law {
    /// The sample `byte` stands for, 16-bit.
    #[must_use]
    pub const fn sample(self, byte: u8) -> i16 {
        let (low, segment) = match self {
            Law::Mu => (!byte & 0x0f, (!byte >> 4) & 7),
            Law::A => ((byte ^ 0x55) & 0x0f, ((byte ^ 0x55) >> 4) & 7),
        };
        let (low, positive) = (low as i16, byte & 0x80 != 0);
        let size = match self {
            Law::Mu => (((low << 3) + 0x84) << segment) - 0x84,
            Law::A if segment == 0 => (low << 4) + 8,
            Law::A => ((low << 4) + 0x108) << (segment - 1),
        };
        if positive { size } else { -size }
    }

    /// The byte that stands for `sample`: of those as near, the one the
    /// standard's own encoder gives.
    #[must_use]
    pub const fn byte(self, sample: i16) -> u8 {
        match self {
            Law::Mu => {
                let sample = sample >> 2;
                let (size, mask) = match sample < 0 {
                    true => (-sample, 0x7f),
                    false => (sample, 0xff),
                };
                let size = if size > 8159 { 8159 } else { size } + 33;
                // (8192, one past the last segment, is its largest)
                if size > 0x1fff {
                    return 0x7f ^ mask;
                }
                let segment = (10 - (size as u16).leading_zeros()) as u8;
                let low = (size >> (segment + 1)) as u8 & 0x0f;
                ((segment << 4) | low) ^ mask
            }
            Law::A => {
                let sample = sample >> 3;
                let (size, mask) = match sample < 0 {
                    true => (-sample - 1, 0x55),
                    false => (sample, 0xd5),
                };
                let segment = match size {
                    0..=31 => 0,
                    _ => (11 - (size as u16).leading_zeros()) as u8,
                };
                let low = (size >> if segment < 2 { 1 } else { segment }) as u8 & 0x0f;
                ((segment << 4) | low) ^ mask
            }
        }
    }

    /// `bytes` as samples in `[-1, 1)`.
    #[must_use]
    pub fn decode(self, bytes: &[u8]) -> Vec<f32> {
        let table: [f32; 256] = std::array::from_fn(|b| f32::from(self.sample(b as u8)) / 32768.0);
        bytes.iter().map(|&b| table[usize::from(b)]).collect()
    }

    /// `samples` in `[-1, 1)` as bytes.
    #[must_use]
    pub fn encode(self, samples: &[f32]) -> Vec<u8> {
        let sample = |x: &f32| (x * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        samples.iter().map(|x| self.byte(sample(x))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The standard's own values, each byte its sample's again (but the mu
    /// law's second zero), and no sample further from what it is taken for
    /// than its step.
    #[test]
    fn a_sample_goes_and_comes_as_the_standard_has_it() {
        for (byte, mu, a) in [
            (0x00, -32124, -5504),
            (0x2a, -5372, -32256),
            (0x55, -716, -8),
            (0x7f, 0, -848),
            (0x80, 32124, 5504),
            (0xaa, 5372, 32256),
            (0xd5, 716, 8),
            (0xff, 0, 848),
        ] {
            assert_eq!((Law::Mu.sample(byte), Law::A.sample(byte)), (mu, a));
        }
        for law in [Law::Mu, Law::A] {
            for byte in 0..=255 {
                let again = law.byte(law.sample(byte));
                assert!(
                    again == byte || (law == Law::Mu && byte == 0x7f),
                    "{law:?} {byte}"
                );
            }
            for sample in i16::MIN..=i16::MAX {
                let off = (i32::from(law.sample(law.byte(sample))) - i32::from(sample)).abs();
                assert!(
                    off <= 16 + i32::from(sample).abs() / 31,
                    "{law:?} {sample}: {off}"
                );
            }
        }
    }
}
