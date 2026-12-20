//! A clip's log-mel, as the model that hears it states it: Whisper's
//! (`WhisperFeatureExtractor`: a periodic Hann window of `n_fft` samples
//! every `hop`, reflected at the edges, `log10` floored 8 below the clip's
//! peak and mapped by `(x + 4) / 4`) or NeMo's (`FilterbankFeatures`: a
//! pre-emphasis, a symmetric Hann window shorter than `n_fft`, zeros past
//! the edges, `ln(x + 2^-24)` and each band to zero mean and unit
//! deviation). Either sums a Slaney-normalized bank of `mels` over 0 to
//! half the rate. The figures are the model's, as its program states them.

/// A model's log-mel, as it states it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spec {
    /// The rate it hears, in Hz.
    pub rate: u32,
    /// Its bands.
    pub mels: usize,
    /// The transform's length, in samples.
    pub n_fft: usize,
    /// The stride between frames, in samples.
    pub hop: usize,
    /// The Hann window's length, centred in `n_fft`.
    pub window: usize,
    /// A symmetric window (`periodic=False`), not a periodic one.
    pub symmetric: bool,
    /// `x[t] - k * x[t - 1]` before the transform, where stated.
    pub preemphasis: Option<f32>,
    /// What a frame reads past the clip's edges.
    pub edge: Edge,
    /// How the bands' power becomes the log-mel.
    pub scale: Scale,
}

/// What a frame reads past a clip's edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// The clip reflected, as `torch.stft(pad_mode="reflect")`.
    Reflect,
    /// Silence.
    Zeros,
}

/// How a band's power becomes its log-mel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    /// `log10`, floored 8 below the clip's peak, mapped by `(x + 4) / 4`.
    Peak,
    /// `ln(x + 2^-24)`, then each band to zero mean and unit deviation
    /// over the clip's frames (the deviation unbiased, 1e-5 added).
    Normalized,
}

fn hz_to_mel(f: f64) -> f64 {
    if f < 1000.0 {
        3.0 * f / 200.0
    } else {
        15.0 + (f / 1000.0).ln() * 27.0 / 6.4f64.ln()
    }
}

fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 {
        200.0 * m / 3.0
    } else {
        1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp()
    }
}

/// The Slaney-normalized triangular bank, `[mels][bins]`.
fn mel_bank(rate: u32, mels: usize, bins: usize) -> Vec<Vec<f64>> {
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(f64::from(rate) / 2.0));
    let edges: Vec<f64> = (0..mels + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (mels + 1) as f64))
        .collect();
    let freq = |k: usize| f64::from(rate) / 2.0 * k as f64 / (bins - 1) as f64;
    (0..mels)
        .map(|m| {
            let norm = 2.0 / (edges[m + 2] - edges[m]);
            (0..bins)
                .map(|k| {
                    let f = freq(k);
                    let down = (f - edges[m]) / (edges[m + 1] - edges[m]);
                    let up = (edges[m + 2] - f) / (edges[m + 2] - edges[m + 1]);
                    down.min(up).max(0.0) * norm
                })
                .collect()
        })
        .collect()
}

/// The log-mel of `samples`, at `spec.rate`, `[mels][frames]` row-major,
/// and the frame count: one a `hop`.
#[must_use]
pub fn log_mel(samples: &[f32], spec: Spec) -> (Vec<f32>, usize) {
    let Spec {
        rate,
        mels,
        n_fft,
        hop,
        ..
    } = spec;
    let n = samples.len();
    let frames = n / hop;
    if frames == 0 {
        return (Vec::new(), 0);
    }
    let emphasized: Vec<f32>;
    let samples = match spec.preemphasis {
        Some(k) => {
            emphasized = (0..n)
                .map(|t| {
                    if t == 0 {
                        samples[0]
                    } else {
                        samples[t] - k * samples[t - 1]
                    }
                })
                .collect();
            &emphasized
        }
        None => samples,
    };
    let bins = n_fft / 2 + 1;
    // The window, centred in the transform's `n_fft` (as `torch.stft` pads it).
    let length = spec.window.clamp(1, n_fft);
    let offset = (n_fft - length) / 2;
    let period = if spec.symmetric { length - 1 } else { length }.max(1);
    let window: Vec<f64> = (0..n_fft)
        .map(|i| match i.checked_sub(offset).filter(|&j| j < length) {
            Some(j) => 0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / period as f64).cos(),
            None => 0.0,
        })
        .collect();
    let (cos, sin): (Vec<f64>, Vec<f64>) = (0..n_fft)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / n_fft as f64;
            (a.cos(), a.sin())
        })
        .unzip();
    let bank = mel_bank(rate, mels, bins);
    // Each filter's nonzero span, so a frame only sums where it weighs.
    let spans: Vec<(usize, usize)> = bank
        .iter()
        .map(|f| {
            let lo = f.iter().position(|&w| w > 0.0).unwrap_or(0);
            let hi = f.iter().rposition(|&w| w > 0.0).map_or(0, |i| i + 1);
            (lo, hi.max(lo))
        })
        .collect();
    let half = (n_fft / 2) as isize;
    // Centred frames (`torch.stft(center=True)`): past the edges, the clip
    // reflected or silence.
    let last = n as isize - 1;
    let at = |i: isize| -> f64 {
        let j = match spec.edge {
            _ if (0..=last).contains(&i) => i,
            Edge::Zeros => return 0.0,
            Edge::Reflect if i < 0 => -i,
            Edge::Reflect => 2 * last - i,
        };
        f64::from(samples[j.clamp(0, last.max(0)) as usize])
    };
    let mut out = vec![0f32; mels * frames];
    let mut frame = vec![0f64; n_fft];
    let mut power = vec![0f64; bins];
    for t in 0..frames {
        let start = (t * hop) as isize - half;
        for (i, x) in frame.iter_mut().enumerate() {
            *x = at(start + i as isize) * window[i];
        }
        for (k, p) in power.iter_mut().enumerate() {
            let (mut re, mut im) = (0f64, 0f64);
            let mut w = 0;
            for x in &frame {
                re += x * cos[w];
                im -= x * sin[w];
                w += k;
                if w >= n_fft {
                    w -= n_fft;
                }
            }
            *p = re * re + im * im;
        }
        for (m, (filter, &(lo, hi))) in bank.iter().zip(&spans).enumerate() {
            let e: f64 = filter[lo..hi]
                .iter()
                .zip(&power[lo..hi])
                .map(|(f, p)| f * p)
                .sum();
            out[m * frames + t] = match spec.scale {
                Scale::Peak => e.max(1e-10).log10() as f32,
                Scale::Normalized => (e + 2f64.powi(-24)).ln() as f32,
            };
        }
    }
    match spec.scale {
        Scale::Peak => {
            let peak = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for v in &mut out {
                *v = (v.max(peak - 8.0) + 4.0) / 4.0;
            }
        }
        Scale::Normalized => {
            for band in out.chunks_exact_mut(frames) {
                let mean = band.iter().map(|&v| f64::from(v)).sum::<f64>() / frames as f64;
                let var = band
                    .iter()
                    .map(|&v| (f64::from(v) - mean).powi(2))
                    .sum::<f64>()
                    / (frames as f64 - 1.0);
                let std = if var.is_finite() { var.sqrt() } else { 0.0 } + 1e-5;
                for v in band {
                    *v = ((f64::from(*v) - mean) / std) as f32;
                }
            }
        }
    }
    (out, frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whisper's, for an 80-band model.
    const WHISPER: Spec = Spec {
        rate: 16_000,
        mels: 80,
        n_fft: 400,
        hop: 160,
        window: 400,
        symmetric: false,
        preemphasis: None,
        edge: Edge::Reflect,
        scale: Scale::Peak,
    };

    #[test]
    fn mel_every_case() {
        a_tone_is_loudest_in_the_band_holding_its_pitch();
        a_normalized_band_has_zero_mean_and_unit_deviation();
    }

    fn a_normalized_band_has_zero_mean_and_unit_deviation() {
        let spec = Spec {
            n_fft: 512,
            window: 400,
            symmetric: true,
            preemphasis: Some(0.97),
            edge: Edge::Zeros,
            scale: Scale::Normalized,
            mels: 128,
            ..WHISPER
        };
        let tone: Vec<f32> = (0..spec.rate as usize / 4)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / spec.rate as f32).sin())
            .collect();
        let (mel, frames) = log_mel(&tone, spec);
        assert_eq!(frames, tone.len() / spec.hop);
        for band in mel.chunks_exact(frames) {
            let mean = band.iter().sum::<f32>() / frames as f32;
            let var = band.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (frames - 1) as f32;
            assert!(mean.abs() < 1e-3, "mean {mean}");
            assert!(var < 1.0 + 1e-3, "variance {var}");
        }
    }

    fn a_tone_is_loudest_in_the_band_holding_its_pitch() {
        let tone: Vec<f32> = (0..WHISPER.rate as usize / 4)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / WHISPER.rate as f32).sin())
            .collect();
        let (mel, frames) = log_mel(&tone, WHISPER);
        assert_eq!(frames, tone.len() / WHISPER.hop);
        let t = frames / 2;
        let loudest = (0..80)
            .max_by(|&a, &b| mel[a * frames + t].total_cmp(&mel[b * frames + t]))
            .unwrap();
        // 1 kHz is mel 15 of 0..45.25 over 80 bands: band 25 or 26.
        assert!((25..=26).contains(&loudest), "band {loudest}");
        // The peak maps to (peak + 4) / 4 and nothing falls 2 below it.
        let top = mel.iter().copied().fold(f32::MIN, f32::max);
        assert!(mel.iter().all(|&v| v >= top - 2.0 - 1e-6));
    }
}
