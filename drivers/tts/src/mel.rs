//! How a model hears a reference voice, as its meta states the bank: a flow
//! decoder the natural log of each frame's mel magnitudes (torchaudio's
//! `MelSpectrogram` at `power = 1`, `center = True`, its HTK bank
//! unnormalized, floored), over the STFT [`inferlet::vocoder::Stft`]
//! computes; a speaker encoder Kaldi's filterbank ([`Fbank`]).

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
/// emphasized, under a symmetric Hamming window; the bank's triangles even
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
}

impl Fbank {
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
            .map(|i| 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / taps).cos())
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
