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
    let (samples, from) = wav_as_sent(bytes)?;
    Ok(resample(&samples, from, rate))
}

/// A WAV file's samples, mono, at the rate it was sent at, and that rate:
/// for a model that hears a clip as its release does before resampling it.
pub fn wav_as_sent(bytes: &[u8]) -> crate::front::Result<(Vec<f32>, u32)> {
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
    Ok((frames, from_rate))
}

/// `samples` at `from` Hz, resampled to `to` Hz band-limited as torchaudio's
/// `Resample` does by default: a Hann-windowed sinc (`lowpass_filter_width`
/// 6, `rolloff` 0.99) at each of the `to / gcd` output phases, the input
/// zero-padded at both ends, `ceil(len · to / from)` samples out. A linear
/// interpolation would image the band below `from / 2` above it.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() || from == 0 || to == 0 {
        return samples.to_vec();
    }
    const ZEROS: f64 = 6.0;
    const ROLLOFF: f64 = 0.99;
    let gcd = {
        let (mut a, mut b) = (from, to);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let (orig, new) = ((from / gcd) as usize, (to / gcd) as usize);
    let base = orig.min(new) as f64 * ROLLOFF;
    let width = (ZEROS * orig as f64 / base).ceil() as usize;
    let taps = 2 * width + orig;
    // kernels[j][k]: output phase j's weight on the k-th padded input
    let kernels: Vec<Vec<f64>> = (0..new)
        .map(|j| {
            (0..taps)
                .map(|k| {
                    let idx = (k as f64 - width as f64) / orig as f64;
                    let t = ((-(j as f64) / new as f64 + idx) * base).clamp(-ZEROS, ZEROS);
                    let window = (t * std::f64::consts::PI / ZEROS / 2.0).cos().powi(2);
                    let t = t * std::f64::consts::PI;
                    let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
                    sinc * window * base / orig as f64
                })
                .collect()
        })
        .collect();
    let len = samples.len();
    let at = |i: usize| -> f64 {
        i.checked_sub(width)
            .and_then(|i| samples.get(i))
            .map_or(0.0, |&x| f64::from(x))
    };
    let out = (len as u64 * new as u64).div_ceil(orig as u64) as usize;
    (0..out)
        .map(|n| {
            let (frame, phase) = (n / new, n % new);
            let start = frame * orig;
            (kernels[phase].iter().enumerate())
                .map(|(k, w)| w * at(start + k))
                .sum::<f64>() as f32
        })
        .collect()
}

/// The share of the lower rate's band a [`Resampler`] keeps whole, past
/// which it falls to nothing at the band's end, and how far below in dB.
const KEPT: f64 = 0.913;
const DOWN: f64 = 120.0;

/// Resamples a stream as it comes, in parts of any length: what comes out
/// is what one part of the whole gives. A Kaiser-windowed sinc of linear
/// phase, its first sample out at the first in's time; it looks some 6 ms
/// ahead (at 16 kHz).
pub struct Resampler {
    /// The rates, by their common divisor.
    from: u64,
    to: u64,
    /// A weight an input each side of an output, by where between two inputs
    /// it falls.
    kernels: Vec<Vec<f32>>,
    /// Inputs from the first an output still reads; zeros before the first.
    held: Vec<f32>,
    /// Inputs come, and outputs gone.
    came: u64,
    gone: u64,
}

impl Resampler {
    #[must_use]
    pub fn new(from: u32, to: u32) -> Resampler {
        let (mut a, mut b) = (from.max(1), to.max(1));
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let (from, to) = (u64::from(from.max(1) / a), u64::from(to.max(1) / a));
        // The lower band, of the input's; a cosine's width in inputs is as
        // much longer.
        let band = (to as f64 / from as f64).min(1.0);
        let cut = band * f64::midpoint(KEPT, 1.0);
        let half =
            ((DOWN - 8.0) / (2.285 * std::f64::consts::PI * band * (1.0 - KEPT)) / 2.0).ceil();
        let beta = 0.1102 * (DOWN - 8.7);
        let bessel = |x: f64| {
            let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
            while term > sum * 1e-12 {
                term *= (x / 2.0 / k) * (x / 2.0 / k);
                sum += term;
                k += 1.0;
            }
            sum
        };
        let weight = |t: f64| {
            let x = std::f64::consts::PI * cut * t;
            let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
            let within = (1.0 - (t / half) * (t / half)).max(0.0).sqrt();
            sinc * bessel(beta * within)
        };
        let kernel = |phase: u64| {
            let at = phase as f64 / to as f64;
            let taps = (0..2 * half as usize).map(|k| weight(k as f64 - (half - 1.0) - at));
            let taps: Vec<f64> = taps.collect();
            let whole: f64 = taps.iter().sum();
            taps.into_iter().map(|w| (w / whole) as f32).collect()
        };
        let kernels: Vec<Vec<f32>> = match from == to {
            true => Vec::new(),
            false => (0..to).map(kernel).collect(),
        };
        let before = kernels.first().map_or(0, |k| k.len() / 2 - 1);
        Resampler {
            from,
            to,
            kernels,
            held: vec![0.0; before],
            came: 0,
            gone: 0,
        }
    }

    /// What `samples` let out.
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if self.kernels.is_empty() {
            return samples.to_vec();
        }
        self.came += samples.len() as u64;
        self.held.extend_from_slice(samples);
        self.out(u64::MAX)
    }

    /// What is left, the stream having ended: as long out as in.
    pub fn finish(&mut self) -> Vec<f32> {
        let Some(taps) = self.kernels.first().map(Vec::len) else {
            return Vec::new();
        };
        self.held.resize(self.held.len() + taps, 0.0);
        self.out((self.came * self.to).div_ceil(self.from))
    }

    fn out(&mut self, most: u64) -> Vec<f32> {
        let taps = self.kernels[0].len();
        // The input the first of the held ones is, by the output read next.
        let first = self.gone * self.from / self.to;
        let mut out = Vec::new();
        while self.gone < most {
            let at = (self.gone * self.from / self.to - first) as usize;
            let Some(read) = self.held.get(at..at + taps) else {
                break;
            };
            let kernel = &self.kernels[(self.gone * self.from % self.to) as usize];
            out.push(kernel.iter().zip(read).map(|(w, x)| w * x).sum());
            self.gone += 1;
        }
        let read = (self.gone * self.from / self.to - first) as usize;
        self.held.drain(..read.min(self.held.len()));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stream in parts comes out as in one, a tone within the band as it
    /// was and one past the lower band not at all.
    #[test]
    fn a_stream_resampled_in_parts_is_the_whole_resampled() {
        for (from, to) in [(24_000u32, 16_000u32), (8_000, 16_000), (44_100, 24_000)] {
            let tone = |hz: f64, rate: u32| -> Vec<f32> {
                let at = |i: u32| std::f64::consts::TAU * hz * f64::from(i) / f64::from(rate);
                (0..rate / 5).map(|i| at(i).sin() as f32).collect()
            };
            let whole = |x: &[f32]| {
                let mut r = Resampler::new(from, to);
                [r.push(x), r.finish()].concat()
            };
            let out = whole(&tone(1_000.0, from));
            let mut parts = Resampler::new(from, to);
            let x = tone(1_000.0, from);
            let mut cut: Vec<f32> = x.chunks(77).flat_map(|c| parts.push(c)).collect();
            cut.extend(parts.finish());
            assert_eq!(cut, out);
            let expected = tone(1_000.0, to);
            assert_eq!(out.len(), expected.len());
            let inner = out.len() / 4..out.len() * 3 / 4;
            let off = |a: &[f32], b: &[f32]| {
                let pairs = a[inner.clone()].iter().zip(&b[inner.clone()]);
                pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
            };
            assert!(off(&out, &expected) < 2e-4, "{from} to {to}");
            if from > to {
                let past = whole(&tone(f64::from(to) / 2.0 + 300.0, from));
                assert!(off(&past, &vec![0.0; past.len()]) < 1e-4, "{from} to {to}");
            }
        }
    }

    #[test]
    fn clip_every_case() {
        every_pcm_depth_and_float_reads_to_the_same_samples();
        a_resampled_tone_keeps_its_band_and_images_none_above_it();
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

    /// A 1 kHz tone at 16 kHz, resampled to 24 kHz: the tone as it was, of
    /// `ceil(len · 3 / 2)` samples, and nothing of its image at 15 kHz
    /// (16 - 1), which a linear interpolation leaves above 8 kHz.
    fn a_resampled_tone_keeps_its_band_and_images_none_above_it() {
        let tone = |rate: f64, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / rate).sin() as f32)
                .collect()
        };
        let up = resample(&tone(16_000.0, 3201), 16_000, 24_000);
        assert_eq!(up.len(), 4802);
        let want = tone(24_000.0, up.len());
        let mid = 1200..3600;
        let err = mid
            .clone()
            .map(|i| (up[i] - want[i]).abs())
            .fold(0.0, f32::max);
        assert!(err < 2e-3, "{err}");
        let at = |f: f64| -> f64 {
            let (re, im) = mid.clone().fold((0.0, 0.0), |(re, im), i| {
                let a = 2.0 * std::f64::consts::PI * f * i as f64 / 24_000.0;
                (
                    re + f64::from(up[i]) * a.cos(),
                    im + f64::from(up[i]) * a.sin(),
                )
            });
            re.hypot(im) / mid.len() as f64
        };
        assert!(at(1000.0) > 0.45, "{}", at(1000.0));
        assert!(at(15_000.0) < 1e-3, "{}", at(15_000.0));
    }
}
