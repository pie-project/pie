//! How a model hears a reference voice, as its meta states the bank: a flow
//! decoder the natural log of each frame's mel magnitudes (torchaudio's
//! `MelSpectrogram` at `power = 1`, `center = True`, its HTK bank
//! unnormalized, floored), over the STFT [`inferlet::vocoder::Stft`]
//! computes; a speaker encoder Kaldi's filterbank ([`Fbank`]) or librosa's
//! ([`Slaney`]).

use inferlet::vocoder::{Dft, Stft};
use serde::Deserialize;

/// A model's mel, as its meta states it.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct MelSpec {
    /// Its bands.
    pub bins: usize,
    /// The periodic Hann window and FFT, in samples.
    pub n_fft: usize,
    /// The stride between frames, in samples.
    pub hop: usize,
    /// The least magnitude the log is taken of.
    pub floor: f32,
}

fn hz_to_mel(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).log10()
}

fn mel_to_hz(m: f64) -> f64 {
    700.0 * (10f64.powf(m / 2595.0) - 1.0)
}

/// The HTK triangular bank over 0 to half `rate`, `[bins][freqs]`.
fn bank(rate: u32, bins: usize, freqs: usize) -> Vec<Vec<f32>> {
    let top = f64::from(rate) / 2.0;
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(top));
    let edges: Vec<f64> = (0..bins + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (bins + 1) as f64))
        .collect();
    (0..bins)
        .map(|m| {
            (0..freqs)
                .map(|k| {
                    let f = top * k as f64 / (freqs - 1) as f64;
                    let down = (f - edges[m]) / (edges[m + 1] - edges[m]);
                    let up = (edges[m + 2] - f) / (edges[m + 2] - edges[m + 1]);
                    down.min(up).max(0.0) as f32
                })
                .collect()
        })
        .collect()
}

/// The log-mel of `samples` at `rate`, a frame a row (`[frames][bins]`,
/// `samples / hop + 1` frames), and the frame count.
///
/// # Errors
///
/// A clip too short to reflect its window, or a bank of no bands.
pub fn log_mel(samples: &[f32], rate: u32, spec: MelSpec) -> Result<(Vec<f32>, usize), String> {
    let stft = Stft {
        n_fft: spec.n_fft,
        hop: spec.hop,
        win_length: 0,
    };
    if spec.bins == 0 || spec.hop == 0 || samples.len() <= spec.n_fft / 2 {
        return Err(format!(
            "a reference of {} samples is not heard in {} bands of an FFT of {} every {}",
            samples.len(),
            spec.bins,
            spec.n_fft,
            spec.hop
        ));
    }
    let spectrum = stft.forward(samples);
    let bank = bank(rate, spec.bins, spectrum.bins);
    let mut out = Vec::with_capacity(spectrum.frames * spec.bins);
    for frame in spectrum.magnitude.chunks_exact(spectrum.bins) {
        for filter in &bank {
            let e: f32 = filter.iter().zip(frame).map(|(f, x)| f * x).sum();
            out.push(e.max(spec.floor).ln());
        }
    }
    Ok((out, spectrum.frames))
}

/// Kaldi's log filterbank: frames of `window` samples every `hop`, none
/// reaching past the clip, each with its own mean taken off, then
/// emphasized, under its `taper`; the bank's triangles even
/// in mel from `low` Hz to half the `rate`, over an FFT of `n_fft`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Fbank {
    pub rate: u32,
    pub bins: usize,
    pub window: usize,
    pub hop: usize,
    pub n_fft: usize,
    pub preemphasis: f64,
    pub low: f64,
    /// What a sample of one counts for.
    pub scale: f64,
    #[serde(default)]
    pub taper: Taper,
}

/// A frame's window: Hamming's, or Povey's (Hann's to the 0.85), each
/// symmetric.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Taper {
    #[default]
    Hamming,
    Povey,
}

impl Fbank {
    /// The frames a clip of `samples` makes.
    #[must_use]
    pub const fn frames(&self, samples: usize) -> usize {
        match samples.checked_sub(self.window) {
            Some(rest) => rest / self.hop + 1,
            None => 0,
        }
    }

    /// The rows of `samples` at its rate, a frame a row (`[frames][bins]`),
    /// each band's mean over the clip taken off, and the frame count: none
    /// for a clip shorter than a window.
    #[must_use]
    pub fn rows(&self, samples: &[f32]) -> (Vec<f32>, usize) {
        let top = f64::from(self.rate) / 2.0;
        let (lo, hi) = (hz_to_mel(self.low), hz_to_mel(top));
        let step = (hi - lo) / (self.bins + 1) as f64;
        let freqs = self.n_fft / 2 + 1;
        // Where each bin of the FFT stands among the bands, in bands.
        let at: Vec<f64> = (0..freqs)
            .map(|k| (hz_to_mel(top * k as f64 / (freqs - 1) as f64) - lo) / step)
            .collect();
        let taps = (self.window - 1) as f64;
        let window: Vec<f64> = (0..self.window)
            .map(|i| {
                let turn = (2.0 * std::f64::consts::PI * i as f64 / taps).cos();
                match self.taper {
                    Taper::Hamming => 0.54 - 0.46 * turn,
                    Taper::Povey => (0.5 - 0.5 * turn).powf(0.85),
                }
            })
            .collect();
        let dft = Dft::new(self.n_fft);
        let mut out = Vec::new();
        for frame in samples.windows(self.window).step_by(self.hop) {
            let mean = frame.iter().map(|&x| f64::from(x)).sum::<f64>() / frame.len() as f64;
            let mut before = f64::from(frame[0]) - mean;
            let mut re = vec![0.0; self.n_fft];
            let mut im = vec![0.0; self.n_fft];
            for ((re, &x), by) in re.iter_mut().zip(frame).zip(&window) {
                let x = f64::from(x) - mean;
                *re = (x - self.preemphasis * before) * self.scale * by;
                before = x;
            }
            dft.run(&mut re, &mut im, false);
            for band in 0..self.bins {
                let e: f64 = (at.iter().zip(re.iter().zip(&im)))
                    .map(|(at, (re, im))| {
                        let weight = 1.0 - (at - (band + 1) as f64).abs();
                        weight.max(0.0) * (re * re + im * im)
                    })
                    .sum();
                out.push(e.max(f64::from(f32::EPSILON)).ln() as f32);
            }
        }
        let frames = out.len() / self.bins;
        for band in 0..self.bins {
            let of = || (0..frames).map(|f| f * self.bins + band);
            let mean = of().map(|i| f64::from(out[i])).sum::<f64>() / frames as f64;
            for i in of() {
                out[i] -= mean as f32;
            }
        }
        (out, frames)
    }
}

/// librosa's mel of each frame: `n_fft` samples every `hop` under a periodic
/// Hann window, the clip reflected `pad` samples past each end, its
/// magnitudes (`power` 1) or powers (2) summed by Slaney's bank from 0 to
/// `high` Hz, and the natural log of that, at least `floor`, where it is
/// stated.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Slaney {
    pub rate: u32,
    pub bins: usize,
    pub n_fft: usize,
    pub hop: usize,
    pub pad: usize,
    pub high: f64,
    pub power: u32,
    #[serde(default)]
    pub floor: Option<f64>,
}

/// Slaney's scale: even to 1 kHz, then even in the log.
fn slaney_hz(mel: f64) -> f64 {
    match mel {
        m if m < 15.0 => 200.0 * m / 3.0,
        m => 1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp(),
    }
}

impl Slaney {
    /// The bank, `[bins][freqs]`, each band of one area.
    fn bank(&self) -> Vec<Vec<f64>> {
        let top = match self.high {
            f if f < 1000.0 => f * 3.0 / 200.0,
            f => 15.0 + (f / 1000.0).ln() * 27.0 / 6.4f64.ln(),
        };
        let edges: Vec<f64> = (0..self.bins + 2)
            .map(|i| slaney_hz(top * i as f64 / (self.bins + 1) as f64))
            .collect();
        let band = |at: &[f64]| {
            let weigh = |k: usize| {
                let f = f64::from(self.rate) * k as f64 / self.n_fft as f64;
                let (down, up) = ((f - at[0]) / (at[1] - at[0]), (at[2] - f) / (at[2] - at[1]));
                down.min(up).max(0.0) * 2.0 / (at[2] - at[0])
            };
            (0..=self.n_fft / 2).map(weigh).collect()
        };
        edges.windows(3).map(band).collect()
    }

    /// The frames a clip of `samples` makes.
    #[must_use]
    pub const fn frames(&self, samples: usize) -> usize {
        match (samples + 2 * self.pad).checked_sub(self.n_fft) {
            Some(rest) if samples > self.pad => rest / self.hop + 1,
            _ => 0,
        }
    }

    /// The rows of `samples` at its rate, a frame a row (`[frames][bins]`),
    /// and the frame count: none for a clip it cannot reflect.
    #[must_use]
    pub fn rows(&self, samples: &[f32]) -> (Vec<f32>, usize) {
        if samples.len() <= self.pad {
            return (Vec::new(), 0);
        }
        let n = samples.len();
        let ahead = (1..=self.pad).rev().map(|i| samples[i]);
        let after = (1..=self.pad).map(|i| samples[n - 1 - i]);
        let padded: Vec<f64> = (ahead.chain(samples.iter().copied()).chain(after))
            .map(f64::from)
            .collect();
        let turn = 2.0 * std::f64::consts::PI / self.n_fft as f64;
        let window: Vec<f64> = (0..self.n_fft)
            .map(|i| 0.5 - 0.5 * (turn * i as f64).cos())
            .collect();
        let (dft, bank) = (Dft::new(self.n_fft), self.bank());
        let mut out = Vec::new();
        for frame in padded.windows(self.n_fft).step_by(self.hop) {
            let mut re: Vec<f64> = frame.iter().zip(&window).map(|(x, w)| x * w).collect();
            let mut im = vec![0.0; self.n_fft];
            dft.run(&mut re, &mut im, false);
            let held: Vec<f64> = (re.iter().zip(&im).take(self.n_fft / 2 + 1))
                .map(|(re, im)| match re * re + im * im {
                    power if self.power == 1 => (power + 1e-9).sqrt(),
                    power => power,
                })
                .collect();
            for band in &bank {
                let sum: f64 = band.iter().zip(&held).map(|(w, x)| w * x).sum();
                out.push(self.floor.map_or(sum, |floor| sum.max(floor).ln()) as f32);
            }
        }
        let frames = out.len() / self.bins;
        (out, frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC: MelSpec = MelSpec {
        bins: 100,
        n_fft: 1024,
        hop: 256,
        floor: 1e-5,
    };

    #[test]
    fn a_tone_is_heard_in_its_band_and_silence_at_the_floor() {
        let rate = 24_000;
        let tone: Vec<f32> = (0..rate as usize / 2)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / rate as f32).sin() * 0.5)
            .collect();
        let (mel, frames) = log_mel(&tone, rate, SPEC).unwrap();
        assert_eq!(frames, tone.len() / 256 + 1);
        let row = &mel[10 * 100..11 * 100];
        let loudest = (0..100).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
        // Band `m` peaks at the `m + 1`th of 101 even steps up the mel scale.
        let band = (hz_to_mel(1000.0) / (hz_to_mel(12_000.0) / 101.0)).round() as usize - 1;
        assert!(loudest.abs_diff(band) <= 1, "{loudest} vs {band}");
        let (quiet, _) = log_mel(&vec![0.0; 4096], rate, SPEC).unwrap();
        assert!(quiet.iter().all(|&x| (x - 1e-5f32.ln()).abs() < 1e-4));
    }
}
