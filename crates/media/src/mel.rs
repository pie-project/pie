//! A clip's log-mel, as the model that hears it states it: Whisper's
//! (`WhisperFeatureExtractor`: a periodic Hann window of `n_fft` samples
//! every `hop`, reflected at the edges, `log10` floored 8 below the clip's
//! peak and mapped by `(x + 4) / 4`) or NeMo's (`FilterbankFeatures`: a
//! pre-emphasis, a symmetric Hann window shorter than `n_fft`, zeros past
//! the edges, `ln(x + 2^-24)` and, where the model normalizes it, each
//! band to zero mean and unit deviation, as its release does
//! ([`Normalization`])). Either sums a Slaney-normalized
//! bank of `mels` over 0 to half the rate; others state another bank
//! ([`Bank`]), magnitudes summed in place of powers ([`Spectrum`]) and a
//! logarithm of their own floor. The figures are the model's, as
//! its program states them.
//!
//! A model that hears the samples themselves may take them normalized over
//! the clip, as its release does ([`normalize_bands`]).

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
    /// What of a frame's transform the bands sum.
    pub spectrum: Spectrum,
    /// The bands' filters.
    pub bank: Bank,
    /// How the bands' power becomes the log-mel.
    pub scale: Scale,
    /// The clip's last frames left out, before `scale` finds its peak.
    pub trim: usize,
}

/// What a frame reads past a clip's edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// The clip reflected, as `torch.stft(pad_mode="reflect")`.
    Reflect,
    /// Silence.
    Zeros,
    /// Nothing: every frame lies within the clip (`torch.stft(center=False)`),
    /// the first from its first sample.
    Within,
    /// Silence before the clip and nothing past it: the first frame is
    /// centred on its first sample, and the last is the last whose window
    /// ends before the clip's last sample.
    Before,
}

/// What of a frame's transform the bands sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spectrum {
    Power,
    /// The root of each bin's power, a power under `least` read as `least`.
    Magnitude {
        least: f64,
    },
}

/// The bands' triangular filters over 0 to half the rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bank {
    /// Slaney's mel scale, each filter of unit area.
    Slaney,
    /// HTK's mel scale, each filter of unit height.
    Htk,
}

/// How a band's power becomes its log-mel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scale {
    /// `log10`, floored 8 below the clip's peak, mapped by `(x + 4) / 4`.
    Peak,
    /// `log10`, floored at this value whatever the clip, mapped by
    /// `(x + 4) / 4`: a stream's frames do not wait for its peak.
    Floored(f32),
    /// `ln(x + offset)`.
    Ln { offset: f64 },
    /// `log10(max(x, least))`.
    Log10 { least: f64 },
    /// `ln(x + 2^-24)`, then each band normalized over the clip's frames.
    Normalized(Normalization),
}

/// What [`Scale::Ln`] adds where a model states no other, and
/// [`Scale::Normalized`] always.
pub const LN_OFFSET: f64 = 1.0 / (1u32 << 24) as f64;

/// How a band is brought to zero mean and unit deviation over its frames:
/// `(x - mean) / sqrt(var + eps)` or `(x - mean) / (sqrt(var) + eps)`, the
/// variance over the frames or (`unbiased`) one fewer. A release's own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Normalization {
    pub eps: f64,
    /// What `eps` is added to.
    pub eps_on: EpsOn,
    pub unbiased: bool,
}

/// What a normalization's `eps` is added to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpsOn {
    /// The variance, inside the root (`Wav2Vec2FeatureExtractor`'s).
    Variance,
    /// The deviation, past the root (NeMo's `normalize_batch`).
    Deviation,
}

/// Each band of `values` (`[bands][frames]` row-major) to zero mean and
/// unit deviation over its frames, as `norm` states: a log-mel's
/// [`Scale::Normalized`], and how a model normalizing the samples
/// themselves (one band) hears them.
pub fn normalize_bands(values: &mut [f32], frames: usize, norm: Normalization) {
    let count = if norm.unbiased {
        frames as f64 - 1.0
    } else {
        frames as f64
    };
    for band in values.chunks_exact_mut(frames.max(1)) {
        let mean = band.iter().map(|&v| f64::from(v)).sum::<f64>() / frames as f64;
        let var = band
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / count;
        let var = if var.is_finite() { var } else { 0.0 };
        let std = match norm.eps_on {
            EpsOn::Variance => (var + norm.eps).sqrt(),
            EpsOn::Deviation => var.sqrt() + norm.eps,
        };
        for v in band {
            *v = ((f64::from(*v) - mean) / std) as f32;
        }
    }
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

/// The triangular bank, `[mels][bins]`.
fn mel_bank(bank: Bank, rate: u32, mels: usize, bins: usize) -> Vec<Vec<f64>> {
    let half = f64::from(rate) / 2.0;
    // (the `i`-th of the filters' edges, evenly spaced in mels)
    let edge = |i: usize| {
        let share = i as f64 / (mels + 1) as f64;
        match bank {
            Bank::Slaney => mel_to_hz(hz_to_mel(half) * share),
            Bank::Htk => 700.0 * ((1.0 + half / 700.0).powf(share) - 1.0),
        }
    };
    let edges: Vec<f64> = (0..mels + 2).map(edge).collect();
    let freq = |k: usize| f64::from(rate) / 2.0 * k as f64 / (bins - 1) as f64;
    (0..mels)
        .map(|m| {
            let norm = match bank {
                Bank::Slaney => 2.0 / (edges[m + 2] - edges[m]),
                Bank::Htk => 1.0,
            };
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

/// The powers of the first `n / 2 + 1` bins of real frames of `n` samples,
/// two frames a transform: a mixed-radix FFT over `n`'s prime factors.
struct Powers {
    n: usize,
    factors: Vec<usize>,
    /// `e^(-2πi k / n)`.
    turn: Vec<[f64; 2]>,
    packed: Vec<[f64; 2]>,
    bins: Vec<[f64; 2]>,
}

impl Powers {
    fn of(n: usize) -> Self {
        let (mut factors, mut rest, mut p) = (Vec::new(), n, 2);
        while rest > 1 {
            if rest.is_multiple_of(p) {
                factors.push(p);
                rest /= p;
            } else {
                p += 1;
            }
        }
        let turn = (0..n)
            .map(|k| {
                let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
                [a.cos(), -a.sin()]
            })
            .collect();
        Self {
            n,
            factors,
            turn,
            packed: vec![[0.0; 2]; n],
            bins: vec![[0.0; 2]; n],
        }
    }

    /// The powers of the packed frames, the real parts' and the imaginary
    /// parts', each `n / 2 + 1` long.
    fn of_packed(&mut self, first: &mut [f64], second: &mut [f64]) {
        transform(
            &self.packed,
            1,
            &mut self.bins,
            &self.factors,
            &self.turn,
            &mut Vec::new(),
        );
        for (k, (a, b)) in first.iter_mut().zip(second).enumerate() {
            let [zr, zi] = self.bins[k];
            let [cr, ci] = self.bins[(self.n - k) % self.n];
            *a = ((zr + cr).powi(2) + (zi - ci).powi(2)) / 4.0;
            *b = ((zi + ci).powi(2) + (cr - zr).powi(2)) / 4.0;
        }
    }
}

/// The transform of every `stride`-th of `x` into `out`, whose length is
/// the product of `factors`; `turn` is the whole transform's.
fn transform(
    x: &[[f64; 2]],
    stride: usize,
    out: &mut [[f64; 2]],
    factors: &[usize],
    turn: &[[f64; 2]],
    terms: &mut Vec<[f64; 2]>,
) {
    let Some((&p, factors)) = factors.split_first() else {
        out[0] = x[0];
        return;
    };
    let m = out.len() / p;
    for (q, part) in out.chunks_exact_mut(m).enumerate() {
        transform(&x[q * stride..], stride * p, part, factors, turn, terms);
    }
    for k in 0..m {
        terms.clear();
        terms.extend((0..p).map(|q| {
            let ([a, b], [c, d]) = (out[q * m + k], turn[q * k * stride]);
            [a * c - b * d, a * d + b * c]
        }));
        for r in 0..p {
            let mut sum = terms[0];
            for (q, &[a, b]) in terms.iter().enumerate().skip(1) {
                let [c, d] = turn[(q * r % p) * m * stride];
                sum[0] += a * c - b * d;
                sum[1] += a * d + b * c;
            }
            out[r * m + k] = sum;
        }
    }
}

/// The log-mel of `samples`, at `spec.rate`, `[mels][frames]` row-major,
/// and the frame count: one a `hop`, or as many as lie within the clip
/// ([`Edge::Within`]) or end before its last sample ([`Edge::Before`]), less
/// `spec.trim`.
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
    let within = spec.edge == Edge::Within;
    let length = spec.window.clamp(1, n_fft);
    let whole = match spec.edge {
        Edge::Within => n.checked_sub(n_fft).map_or(0, |rest| rest / hop + 1),
        Edge::Before => (n + length / 2)
            .checked_sub(length + 1)
            .map_or(0, |rest| rest / hop + 1),
        Edge::Reflect | Edge::Zeros => n / hop,
    };
    let frames = whole.saturating_sub(spec.trim);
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
    let offset = (n_fft - length) / 2;
    let period = if spec.symmetric { length - 1 } else { length }.max(1);
    let window: Vec<f64> = (0..n_fft)
        .map(|i| match i.checked_sub(offset).filter(|&j| j < length) {
            Some(j) => 0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / period as f64).cos(),
            None => 0.0,
        })
        .collect();
    let bank = mel_bank(spec.bank, rate, mels, bins);
    // Each filter's nonzero span, so a frame only sums where it weighs.
    let spans: Vec<(usize, usize)> = bank
        .iter()
        .map(|f| {
            let lo = f.iter().position(|&w| w > 0.0).unwrap_or(0);
            let hi = f.iter().rposition(|&w| w > 0.0).map_or(0, |i| i + 1);
            (lo, hi.max(lo))
        })
        .collect();
    let half = if within { 0 } else { (n_fft / 2) as isize };
    // Centred frames (`torch.stft(center=True)`): past the edges, the clip
    // reflected or silence.
    let last = n as isize - 1;
    let at = |i: isize| -> f64 {
        let j = match spec.edge {
            _ if (0..=last).contains(&i) => i,
            Edge::Zeros | Edge::Within | Edge::Before => return 0.0,
            Edge::Reflect if i < 0 => -i,
            Edge::Reflect => 2 * last - i,
        };
        f64::from(samples[j.clamp(0, last.max(0)) as usize])
    };
    let mut out = vec![0f32; mels * frames];
    let mut powers = Powers::of(n_fft);
    let mut pair = [vec![0f64; bins], vec![0f64; bins]];
    for t in 0..frames {
        if t % 2 == 0 {
            let start = (t * hop) as isize - half;
            let next = if t + 1 < frames { 1.0 } else { 0.0 };
            for (i, x) in powers.packed.iter_mut().enumerate() {
                let i_at = start + i as isize;
                *x = [
                    at(i_at) * window[i],
                    next * at(i_at + hop as isize) * window[i],
                ];
            }
            let [first, second] = &mut pair;
            powers.of_packed(first, second);
            if let Spectrum::Magnitude { least } = spec.spectrum {
                for bin in first.iter_mut().chain(second) {
                    *bin = bin.max(least).sqrt();
                }
            }
        }
        let bins = &pair[t % 2];
        for (m, (filter, &(lo, hi))) in bank.iter().zip(&spans).enumerate() {
            let e: f64 = filter[lo..hi]
                .iter()
                .zip(&bins[lo..hi])
                .map(|(f, p)| f * p)
                .sum();
            out[m * frames + t] = match spec.scale {
                Scale::Peak | Scale::Floored(_) => e.max(1e-10).log10() as f32,
                Scale::Log10 { least } => e.max(least).log10() as f32,
                Scale::Ln { offset } => (e + offset).ln() as f32,
                Scale::Normalized(_) => (e + LN_OFFSET).ln() as f32,
            };
        }
    }
    match spec.scale {
        Scale::Ln { .. } | Scale::Log10 { .. } => {}
        Scale::Peak => {
            let peak = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for v in &mut out {
                *v = (v.max(peak - 8.0) + 4.0) / 4.0;
            }
        }
        Scale::Floored(floor) => {
            for v in &mut out {
                *v = (v.max(floor) + 4.0) / 4.0;
            }
        }
        Scale::Normalized(norm) => normalize_bands(&mut out, frames, norm),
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
        spectrum: Spectrum::Power,
        bank: Bank::Slaney,
        scale: Scale::Peak,
        trim: 0,
    };

    #[test]
    fn mel_every_case() {
        the_powers_are_the_transforms();
        a_tone_is_loudest_in_the_band_holding_its_pitch();
        a_normalized_band_has_zero_mean_and_unit_deviation();
        a_nemo_log_mel_is_the_parakeet_extractors();
        a_clip_of_samples_is_normalized_as_wav2vec2s_extractor();
    }

    /// A stream's frames, each within the samples at hand and floored at one
    /// value, are the whole clip's wherever the stream is cut.
    #[test]
    fn a_frame_within_the_clip_is_the_same_in_a_piece_of_it() {
        let spec = Spec {
            edge: Edge::Within,
            scale: Scale::Floored(-6.5),
            ..WHISPER
        };
        let clip: Vec<f32> = (0..16_240).map(|i| (i as f32 * 0.3).sin() * 0.5).collect();
        let (whole, frames) = log_mel(&clip, spec);
        assert_eq!(frames, 100);
        let (piece, held) = log_mel(&clip[32 * 160..64 * 160 + 240], spec);
        assert_eq!(held, 32);
        for m in 0..spec.mels {
            assert_eq!(piece[m * held..][..held], whole[m * frames + 32..][..held]);
        }
        assert_eq!(log_mel(&clip[..16_000], Spec { trim: 1, ..spec }).1, 97);
    }

    /// Two frames' powers, by the sum that defines them, over a power of
    /// two, a mixed size and an odd one.
    fn the_powers_are_the_transforms() {
        for n in [512usize, 400, 45] {
            let frame = |f: f64| (0..n).map(move |i| (i as f64 * f).sin() + 0.3 * f);
            let mut powers = Powers::of(n);
            for (at, pair) in powers.packed.iter_mut().zip(frame(0.7).zip(frame(2.1))) {
                *at = [pair.0, pair.1];
            }
            let mut got = [vec![0.0; n / 2 + 1], vec![0.0; n / 2 + 1]];
            let [first, second] = &mut got;
            powers.of_packed(first, second);
            for (f, got) in [0.7, 2.1].into_iter().zip(&got) {
                for (k, &got) in got.iter().enumerate() {
                    let (mut re, mut im) = (0.0, 0.0);
                    for (i, x) in frame(f).enumerate() {
                        let a = 2.0 * std::f64::consts::PI * (i * k % n) as f64 / n as f64;
                        re += x * a.cos();
                        im -= x * a.sin();
                    }
                    let want: f64 = re * re + im * im;
                    assert!((got - want).abs() < 1e-8, "{n} {f} {k}: {got} {want}");
                }
            }
        }
    }

    /// `ParakeetFeatureExtractor`'s figures (torch's STFT, 8 bands) of a
    /// tenth of a second, two tones: by `ln`, and normalized.
    #[test]
    fn a_nemo_log_mel_is_the_parakeet_extractors() {
        let clip: Vec<f32> = (0..1600)
            .map(|i| (i as f32 * 0.3).sin() * 0.5 + 0.1 * (i as f32 * 0.013).sin())
            .collect();
        for (scale, want) in [
            (
                Scale::Ln { offset: LN_OFFSET },
                [-5.2207, -15.5517, -14.482, -7.2314],
            ),
            (Scale::Normalized(NEMO), [2.7563, -0.5744, 0.2768, 2.3914]),
        ] {
            let spec = Spec {
                mels: 8,
                n_fft: 512,
                window: 400,
                symmetric: true,
                preemphasis: Some(0.97),
                edge: Edge::Zeros,
                scale,
                ..WHISPER
            };
            let (mel, frames) = log_mel(&clip, spec);
            assert_eq!(frames, 10);
            let got = [mel[0], mel[3 * 10 + 5], mel[7 * 10 + 9], mel[5 * 10]];
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 2e-3, "{scale:?}: {got:?} is not {want:?}");
            }
        }
    }

    /// Two tones, and the figures of transformers' extractors over them (8
    /// bands): `Gemma4AudioFeatureExtractor`'s, whose last frame a clip of
    /// whole hops lacks, and `InklingFeatureExtractor`'s, past a silence.
    #[test]
    fn a_log_mel_of_magnitudes_is_its_extractors() {
        let tones = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (i as f32 * 0.3).sin() * 0.5 + 0.1 * (i as f32 * 0.013).sin())
                .collect()
        };
        let near = |got: &[f32], want: &[f32]| {
            let near = got.iter().zip(want).all(|(g, w)| (g - w).abs() < 2e-3);
            assert!(near, "{got:?} is not {want:?}");
        };
        let gemma = Spec {
            mels: 8,
            n_fft: 512,
            window: 320,
            edge: Edge::Before,
            spectrum: Spectrum::Magnitude { least: 0.0 },
            bank: Bank::Htk,
            scale: Scale::Ln { offset: 1e-3 },
            ..WHISPER
        };
        for (n, count, last) in [(1650, 10, -6.102), (1600, 9, -5.9001), (1601, 10, -6.102)] {
            let (mel, frames) = log_mel(&tones(n), gemma);
            assert_eq!(frames, count, "{n} samples");
            let got = [mel[0], mel[3 * frames + 5], mel[8 * frames - 1]];
            near(&got, &[2.736, -1.9775, last]);
        }
        assert_eq!([160, 161].map(|n| log_mel(&tones(n), gemma).1), [0, 1]);

        let inkling = Spec {
            mels: 8,
            n_fft: 1600,
            window: 1600,
            hop: 800,
            edge: Edge::Zeros,
            spectrum: Spectrum::Magnitude { least: 1e-10 },
            scale: Scale::Log10 { least: 1e-10 },
            ..WHISPER
        };
        let mut clip = tones(2500);
        clip[..900].fill(0.0);
        clip.resize(3200, 0.0);
        let (mel, frames) = log_mel(&clip, inkling);
        assert_eq!(frames, 4);
        near(&mel[..4], &[-6.0001, -0.6446, -1.4691, -0.7496]);
        near(&mel[28..], &[-6.0, -1.8861, -3.2915, -1.5605]);
    }

    /// NeMo's per-band normalization (`normalize_batch`).
    const NEMO: Normalization = Normalization {
        eps: 1e-5,
        eps_on: EpsOn::Deviation,
        unbiased: true,
    };

    /// `Wav2Vec2FeatureExtractor.zero_mean_unit_var_norm`'s figures,
    /// `(x - mean) / sqrt(var + 1e-7)`: of a loud clip, and of one so quiet
    /// that the 1e-7 holds it down.
    // -0.707107 is the extractor's figure, not 1/√2 spelled short.
    #[test]
    #[allow(clippy::approx_constant)]
    fn a_clip_of_samples_is_normalized_as_wav2vec2s_extractor() {
        let wav2vec2 = Normalization {
            eps: 1e-7,
            eps_on: EpsOn::Variance,
            unbiased: false,
        };
        for (clip, want) in [
            (
                &[0.1, -0.4, 0.25, 0.0, -0.05][..],
                &[0.555889, -1.760314, 1.250749, 0.092648, -0.138972][..],
            ),
            (&[1e-4, -2e-4, 3e-4], &[0.088388, -0.707107, 0.618719]),
        ] {
            let mut x = clip.to_vec();
            normalize_bands(&mut x, clip.len(), wav2vec2);
            for (g, w) in x.iter().zip(want) {
                assert!((g - w).abs() < 1e-5, "{x:?} is not {want:?}");
            }
        }
    }

    #[test]
    fn a_normalized_band_has_zero_mean_and_unit_deviation() {
        let spec = Spec {
            n_fft: 512,
            window: 400,
            symmetric: true,
            preemphasis: Some(0.97),
            edge: Edge::Zeros,
            scale: Scale::Normalized(NEMO),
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

    #[test]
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
