//! A clip's samples: a WAV file (integer PCM of 8 to 32 bits, or 32/64-bit
//! float, any channel count, any rate) or a coded one (`sound`), told by its
//! bytes, mixed to mono and resampled to the rate a model hears.

use crate::front::Fault;

pub(crate) fn refuse(message: impl Into<String>) -> Fault {
    Fault::Decode(message.into())
}

/// The rates a clip is read at.
pub(crate) const RATES: std::ops::RangeInclusive<u32> = 1000..=768_000;
/// The longest clip read, in seconds.
pub(crate) const LONGEST: usize = 6 * 60 * 60;

/// A sound file's samples, mono, at `rate` Hz, through the filter `by` names
/// from the rate it was sent at. A coded one is resampled as it is decoded:
/// its whole at its own rate may be many times what is heard of it.
pub fn at_rate(
    bytes: &[u8],
    rate: u32,
    by: impl Fn(u32) -> Filter,
) -> crate::front::Result<Vec<f32>> {
    let Some(kind) = crate::sound::kind(bytes) else {
        let (samples, from) = wav(bytes)?;
        return Ok(resample_by(&samples, from, rate, by(from)));
    };
    let (mut out, mut resampler) = (Vec::new(), None);
    crate::sound::decode(bytes, kind, |samples, from| {
        let resampler = resampler.get_or_insert_with(|| Resampler::new(from, rate, by(from)));
        out.extend(resampler.push(samples));
    })?;
    if let Some(mut resampler) = resampler {
        out.extend(resampler.finish());
    }
    Ok(out)
}

/// A sound file's samples, mono, at the rate it was sent at, and that rate:
/// for a model that hears a clip as its release does before resampling it.
pub fn as_sent(bytes: &[u8]) -> crate::front::Result<(Vec<f32>, u32)> {
    let Some(kind) = crate::sound::kind(bytes) else {
        return wav(bytes);
    };
    let (mut out, mut rate) = (Vec::new(), 0);
    crate::sound::decode(bytes, kind, |samples, from| {
        out.extend_from_slice(samples);
        rate = from;
    })?;
    Ok((out, rate))
}

fn wav(bytes: &[u8]) -> crate::front::Result<(Vec<f32>, u32)> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(refuse(
            "the file is no sound read here: send WAV, FLAC, MP3, M4A, Ogg or WebM",
        ));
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
    if !RATES.contains(&from_rate) {
        return Err(refuse(format!(
            "a WAV of {from_rate} Hz is not read: send {} to {} Hz",
            RATES.start(),
            RATES.end()
        )));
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
    if data.len() / (width * channels) / from_rate as usize > LONGEST {
        return Err(refuse(format!("a WAV of over {} hours", LONGEST / 3600)));
    }
    let frames: Vec<f32> = data
        .chunks_exact(width * channels)
        .map(|frame| frame.chunks_exact(width).map(sample).sum::<f32>() / channels as f32)
        .collect();
    Ok((frames, from_rate))
}

/// `samples` at `from` Hz, resampled to `to` Hz as torchaudio's `Resample`
/// does by default ([`Filter::HANN`]): zeros at both ends, as long out as in.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    resample_by(samples, from, to, Filter::HANN)
}

/// [`resample`], through `filter`.
pub fn resample_by(samples: &[f32], from: u32, to: u32, filter: Filter) -> Vec<f32> {
    let mut resampler = Resampler::new(from, to, filter);
    let mut out = resampler.push(samples);
    out.extend(resampler.finish());
    out
}

/// A windowed sinc a [`Resampler`] filters by, in the samples and the band
/// of the lower of its rates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Filter {
    /// The samples it reads each side of an output.
    pub half: f64,
    /// Where it cuts, of the band.
    pub cut: f64,
    /// The Kaiser window's shape; a Hann window where none.
    pub beta: Option<f64>,
}

impl Filter {
    /// torchaudio's by default: 6 zero crossings of a sinc that rolls off at
    /// 0.99.
    pub const HANN: Filter = Filter {
        half: 6.0 / 0.99,
        cut: 0.99,
        beta: None,
    };

    /// As soxr's HQ: nine tenths of the band kept whole, what lies past the
    /// band 120 dB down.
    pub const SHARP: Filter = Filter {
        half: 89.7,
        cut: 0.9565,
        beta: Some(12.265),
    };
}

/// A Kaiser-windowed sinc as FFmpeg states its own (`libswresample`: 32 taps
/// at a cutoff of 0.97, beta 9).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kaiser {
    /// Its taps where the cutoff leaves the band whole; as many times more
    /// as it is narrower where not.
    pub taps: f64,
    /// Where it cuts, of the output's band; no further than the input's.
    pub cutoff: f64,
    pub beta: f64,
}

impl Kaiser {
    /// The filter between two rates.
    #[must_use]
    pub fn between(self, from: u32, to: u32) -> Filter {
        let ratio = f64::from(to) / f64::from(from);
        let cut = (ratio * self.cutoff).min(1.0) / ratio.min(1.0);
        Filter {
            half: self.taps / 2.0 / cut,
            cut,
            beta: Some(self.beta),
        }
    }
}

/// Resamples a stream as it comes, in parts of any length: what comes out
/// is what one part of the whole gives. Of linear phase, its first sample out
/// at the first in's time.
pub struct Resampler {
    /// The rates, by their common divisor.
    from: u64,
    to: u64,
    /// A weight an input each side of an output, by where between two inputs
    /// it falls.
    kernels: Vec<Vec<f64>>,
    /// Inputs from the first an output still reads; zeros before the first.
    held: Vec<f32>,
    /// Inputs come, and outputs gone.
    came: u64,
    gone: u64,
}

impl Resampler {
    #[must_use]
    pub fn new(from: u32, to: u32, filter: Filter) -> Resampler {
        let (mut a, mut b) = (from.max(1), to.max(1));
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let (from, to) = (u64::from(from.max(1) / a), u64::from(to.max(1) / a));
        // The lower band, of the input's.
        let band = (to as f64 / from as f64).min(1.0);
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
            let x = std::f64::consts::PI * filter.cut * band * t;
            let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
            let at = (t * band / filter.half).clamp(-1.0, 1.0);
            let window = match filter.beta {
                Some(beta) => bessel(beta * (1.0 - at * at).sqrt()) / bessel(beta),
                None => (at * std::f64::consts::FRAC_PI_2).cos().powi(2),
            };
            filter.cut * band * sinc * window
        };
        let half = (filter.half / band).ceil() as i32 + 1;
        let kernel = |phase: u64| {
            let at = phase as f64 / to as f64;
            let taps = (1 - half..=half).map(|k| weight(f64::from(k) - at));
            let taps: Vec<f64> = taps.collect();
            // A Kaiser window's taps weigh one together, so a steady level
            // leaves no ripple; torchaudio leaves its own as they are.
            let whole = match filter.beta {
                Some(_) => taps.iter().sum(),
                None => 1.0,
            };
            taps.into_iter().map(|w| w / whole).collect()
        };
        let kernels: Vec<Vec<f64>> = match from == to {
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
            let sum: f64 = kernel
                .iter()
                .zip(read)
                .map(|(w, x)| w * f64::from(*x))
                .sum();
            out.push(sum as f32);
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

    /// The middle of `ffmpeg -af aresample=16000:osf=flt` of 1200 samples at
    /// 24 kHz.
    #[test]
    fn a_kaiser_window_resamples_as_ffmpeg_does() {
        let x: Vec<f32> = (0..1200)
            .map(|i| ((i * i * 7 % 41) as f32 - 20.0) / 32.0)
            .collect();
        let by = Kaiser {
            taps: 32.0,
            cutoff: 0.97,
            beta: 9.0,
        };
        let y = resample_by(&x, 24_000, 16_000, by.between(24_000, 16_000));
        for (y, want) in y[400..]
            .iter()
            .zip([0.06871, 0.07989, 0.43205, -0.31910, 0.33058, 0.28872])
        {
            assert!((y - want).abs() < 1e-3, "{y} for {want}");
        }
    }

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
                let mut r = Resampler::new(from, to, Filter::SHARP);
                [r.push(x), r.finish()].concat()
            };
            let out = whole(&tone(1_000.0, from));
            let mut parts = Resampler::new(from, to, Filter::SHARP);
            let x = tone(1_000.0, from);
            let mut cut: Vec<f32> = x.chunks(77).flat_map(|c| parts.push(c)).collect();
            cut.extend(parts.finish());
            assert_eq!(cut, out);
            let expected = tone(1_000.0, to);
            assert_eq!(out.len(), expected.len());
            assert!(out.iter().all(|v| v.is_finite()));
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
        a_coded_tone_is_the_tone_and_a_broken_one_is_refused();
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
        out.extend(rate.wrapping_mul(u32::from(block)).to_le_bytes());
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
        assert_eq!(wav(&wav_of(1, 16, 1, rate, &pcm16)).unwrap().0, [0.5, -1.0]);
        assert_eq!(
            wav(&wav_of(1, 8, 1, rate, &[192, 0])).unwrap().0,
            [0.5, -1.0]
        );
        let pcm24 = [0x00, 0x00, 0x40, 0x00, 0x00, 0x80];
        assert_eq!(wav(&wav_of(1, 24, 1, rate, &pcm24)).unwrap().0, [0.5, -1.0]);
        let f32s: Vec<u8> = [0.5f32, -1.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(wav(&wav_of(3, 32, 1, rate, &f32s)).unwrap().0, [0.5, -1.0]);
        // A rate no sound is recorded at is refused.
        for rate in [1, 4_000_000_000] {
            assert!(wav(&wav_of(1, 8, 1, rate, &[192, 0])).is_err());
        }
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
        assert!(up.iter().all(|v| v.is_finite()));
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

    /// The tone each of `sound/`'s files was coded from, a quarter of a second
    /// at 16 kHz; bare AAC has no word for the frame its coder led in with.
    fn a_coded_tone_is_the_tone_and_a_broken_one_is_refused() {
        let tone = |i: usize| -> f32 {
            let edge = (i as f64 / 400.0).min((4000 - i) as f64 / 400.0).min(1.0);
            let turn = std::f64::consts::TAU * 440.0 * i as f64 / 16_000.0;
            (turn.sin() * edge * 12_000.0 / 32_768.0) as f32
        };
        let files: [(&str, &[u8], usize); 7] = [
            ("FLAC", include_bytes!("sound/tone.flac"), 0),
            ("MP3", include_bytes!("sound/tone.mp3"), 0),
            ("MP4", include_bytes!("sound/tone.m4a"), 0),
            ("AAC", include_bytes!("sound/tone.aac"), 1024),
            ("Ogg", include_bytes!("sound/tone.ogg"), 0),
            ("Ogg", include_bytes!("sound/tone.opus"), 0),
            ("WebM", include_bytes!("sound/tone.webm"), 0),
        ];
        for (kind, file, lead) in files {
            let read = at_rate(file, 16_000, |_| Filter::HANN).unwrap();
            let heard = &read[lead..];
            let off: f32 = (0..4000).map(|i| (heard[i] - tone(i)).powi(2)).sum();
            // (a sample late it were off by 0.042; an MP3's coder turns it down
            // by a 20th, and Opus's own decoder is two samples of 48 kHz late)
            let off = (off / 4000.0).sqrt();
            assert!(off < 0.035, "{kind}: off by {off}");
            // (WebM's reader leaves on what its Opus padded the last frame by)
            let padded = lead > 0 || kind == "WebM";
            assert!(padded || read.len() == 4000, "{kind}: {}", read.len());
            // Cut short or overwritten, it is read or refused, never a panic.
            for cut in (0..file.len()).step_by(file.len() / 6) {
                let _ = as_sent(&file[..cut]);
                let mut broken = file.to_vec();
                broken[cut..(cut + 5).min(file.len())].fill(0xa5);
                let _ = as_sent(&broken);
            }
            let why = as_sent(&file[..file.len() / 12]).unwrap_err().to_string();
            assert!(why.contains(kind), "{kind}: {why}");
        }
        assert!(as_sent(b"a text of some words").is_err());
    }
}
