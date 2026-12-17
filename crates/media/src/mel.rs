//! Whisper's log-mel (`WhisperFeatureExtractor`), which Whisper and the
//! models built on its encoder hear: a periodic Hann window of `n_fft`
//! samples every `hop`, a Slaney-normalized bank of `mels` over 0 to half
//! the rate, `log10`, floored 8 below the clip's peak and mapped by
//! `(x + 4) / 4`. The figures are the model's, as its program states them.

/// A model's log-mel, as it states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    /// The rate it hears, in Hz.
    pub rate: u32,
    /// Its bands.
    pub mels: usize,
    /// The window, in samples.
    pub n_fft: usize,
    /// The stride between frames, in samples.
    pub hop: usize,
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
/// and the frame count.
#[must_use]
pub fn log_mel(samples: &[f32], spec: Spec) -> (Vec<f32>, usize) {
    let Spec {
        rate,
        mels,
        n_fft,
        hop,
    } = spec;
    let n = samples.len();
    let frames = n / hop;
    if frames == 0 {
        return (Vec::new(), 0);
    }
    let bins = n_fft / 2 + 1;
    let window: Vec<f64> = (0..n_fft)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n_fft as f64).cos())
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
    // Reflect padding, as `torch.stft(center=True)`.
    let last = n as isize - 1;
    let at = |i: isize| -> f64 {
        let j = if i < 0 {
            -i
        } else if i > last {
            2 * last - i
        } else {
            i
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
            out[m * frames + t] = e.max(1e-10).log10() as f32;
        }
    }
    let peak = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in &mut out {
        *v = (v.max(peak - 8.0) + 4.0) / 4.0;
    }
    (out, frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WHISPER: Spec = Spec {
        rate: 16_000,
        mels: 80,
        n_fft: 400,
        hop: 160,
    };

    #[test]
    fn mel_every_case() {
        a_tone_is_loudest_in_the_band_holding_its_pitch();
        a_clip_shorter_than_a_hop_has_no_frames();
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

    fn a_clip_shorter_than_a_hop_has_no_frames() {
        assert_eq!(log_mel(&[0.0; 159], WHISPER), (Vec::new(), 0));
    }
}
