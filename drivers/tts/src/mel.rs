//! How a flow decoder hears a reference voice: the natural log of each
//! frame's mel magnitudes (torchaudio's `MelSpectrogram` at `power = 1`,
//! `center = True`, its HTK bank unnormalized, floored), over the STFT
//! [`inferlet::vocoder::Stft`] computes, as the model's meta states the bank.

use inferlet::vocoder::Stft;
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
