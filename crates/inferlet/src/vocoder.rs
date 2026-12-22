//! The signal steps a vocoder's driver takes on the host, between the
//! model's readings: a short-time Fourier transform and its inverse as
//! torch's `stft`/`istft` compute them (`center = True`, a periodic Hann
//! window), and the harmonic-plus-noise source a neural source-filter
//! vocoder (iSTFTNet, HiFT) excites its upsampler with from F0. Each is
//! plain arithmetic over `f32` rows, sized by its parameters, so any
//! family's sizes are its own meta's.

use serde::Deserialize;
use std::f64::consts::PI;

/// A periodic Hann window of `len` taps (torch's `hann_window(len)`).
#[must_use]
pub fn hann(len: usize) -> Vec<f32> {
    (0..len)
        .map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / len as f64).cos()) as f32)
        .collect()
}

/// A short-time Fourier transform's frame: `n_fft` points every `hop`
/// samples, windowed by a periodic Hann window of `win_length` taps
/// centered in the frame (`win_length` 0: `n_fft`). Frames are centered on
/// their hop (torch's `center = True`): the signal reflected `n_fft / 2`
/// samples at each end before it is framed, and trimmed back after its
/// inverse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct Stft {
    pub n_fft: usize,
    pub hop: usize,
    #[serde(default)]
    pub win_length: usize,
}

/// A frame's bins, one-sided: `n_fft / 2 + 1` a frame, frame-major.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spectrum {
    pub frames: usize,
    pub bins: usize,
    /// Each bin's magnitude.
    pub magnitude: Vec<f32>,
    /// Each bin's phase angle, in radians.
    pub phase: Vec<f32>,
}

impl Stft {
    /// The one-sided bins a frame holds.
    #[must_use]
    pub const fn bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// The window, zero-padded to `n_fft` taps on both sides, as torch pads it.
    fn window(&self) -> Vec<f32> {
        let win = if self.win_length == 0 {
            self.n_fft
        } else {
            self.win_length
        };
        let mut w = vec![0.0; self.n_fft];
        let left = (self.n_fft - win) / 2;
        w[left..left + win].copy_from_slice(&hann(win));
        w
    }

    /// The frames `samples` makes: `len / hop + 1`.
    #[must_use]
    pub const fn frames(&self, samples: usize) -> usize {
        samples / self.hop + 1
    }

    /// The samples `frames` make back: `(frames - 1) · hop`.
    #[must_use]
    pub const fn samples(&self, frames: usize) -> usize {
        frames.saturating_sub(1) * self.hop
    }

    /// The spectrum of `x` (torch's `stft(x, n_fft, hop, win_length,
    /// hann_window(win_length), center = True, pad_mode = "reflect")`,
    /// its magnitude and angle). `x` holds more than `n_fft / 2` samples.
    #[must_use]
    pub fn forward(&self, x: &[f32]) -> Spectrum {
        let (n, half) = (self.n_fft, self.n_fft / 2);
        let len = x.len();
        assert!(
            len > half,
            "{len} samples are too few to reflect {half} at each end"
        );
        // reflect (no edge repeat) `half` each side
        let at = |i: isize| -> f32 {
            let last = len as isize - 1;
            let mut j = i;
            if j < 0 {
                j = -j;
            }
            if j > last {
                j = 2 * last - j;
            }
            x[j as usize]
        };
        let w = self.window();
        let dft = Dft::new(n);
        let frames = self.frames(len);
        let bins = self.bins();
        let mut out = Spectrum {
            frames,
            bins,
            magnitude: Vec::with_capacity(frames * bins),
            phase: Vec::with_capacity(frames * bins),
        };
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        for f in 0..frames {
            let start = (f * self.hop) as isize - half as isize;
            for k in 0..n {
                re[k] = f64::from(at(start + k as isize) * w[k]);
                im[k] = 0.0;
            }
            dft.run(&mut re, &mut im, false);
            // A real signal's DC and Nyquist bins are real: their angle is
            // 0 or π, never the -π a rounding's sign makes of it.
            im[0] = 0.0;
            if n.is_multiple_of(2) {
                im[half] = 0.0;
            }
            for k in 0..bins {
                out.magnitude.push(re[k].hypot(im[k]) as f32);
                out.phase.push(im[k].atan2(re[k]) as f32);
            }
        }
        out
    }

    /// The signal of `frames` frames of one-sided bins, each bin
    /// `magnitude · e^(i · phase)` (torch's `istft(.., center = True)` over
    /// them): each frame's inverse windowed and overlapped, divided by the
    /// window's overlapped square, `n_fft / 2` trimmed at each end;
    /// `(frames - 1) · hop` samples.
    #[must_use]
    pub fn inverse(&self, frames: usize, magnitude: &[f32], phase: &[f32]) -> Vec<f32> {
        let (n, half, bins) = (self.n_fft, self.n_fft / 2, self.bins());
        assert_eq!(
            magnitude.len(),
            frames * bins,
            "a frame holds {bins} magnitudes"
        );
        assert_eq!(phase.len(), frames * bins, "a frame holds {bins} phases");
        let w = self.window();
        let dft = Dft::new(n);
        let span = n + self.hop * frames.saturating_sub(1);
        let mut sum = vec![0.0f64; span];
        let mut env = vec![0.0f64; span];
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        for f in 0..frames {
            // the full spectrum, Hermitian: a one-sided spectrum's DC and
            // Nyquist bins read as real (as irfft reads them)
            for k in 0..n {
                let (b, conj) = if k < bins { (k, false) } else { (n - k, true) };
                let (m, p) = (
                    f64::from(magnitude[f * bins + b]),
                    f64::from(phase[f * bins + b]),
                );
                let real_only = b == 0 || (n % 2 == 0 && b == half);
                re[k] = m * p.cos();
                im[k] = if real_only {
                    0.0
                } else if conj {
                    -m * p.sin()
                } else {
                    m * p.sin()
                };
            }
            dft.run(&mut re, &mut im, true);
            let at = f * self.hop;
            for k in 0..n {
                let wk = f64::from(w[k]);
                sum[at + k] += re[k] / n as f64 * wk;
                env[at + k] += wk * wk;
            }
        }
        let len = self.samples(frames);
        // A sample no window covers (its envelope under 1e-11) is 0, where
        // torch's `istft` refuses the whole signal: the window and hop a
        // vocoder states cover every sample, so none is.
        (half..half + len)
            .map(|i| {
                if env[i] > 1e-11 {
                    (sum[i] / env[i]) as f32
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// A complex DFT of `n` points, split over `n`'s prime factors (Cooley and
/// Tukey's): a part of `p` points summed directly, so `n` costs `n` times the
/// sum of its factors, and a prime `n` its square.
struct Dft {
    /// The primes `n` is the product of, ascending.
    factors: Vec<usize>,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl Dft {
    fn new(n: usize) -> Dft {
        let (cos, sin) = (0..n)
            .map(|k| {
                let a = 2.0 * PI * k as f64 / n as f64;
                (a.cos(), a.sin())
            })
            .unzip();
        let (mut factors, mut left, mut p) = (Vec::new(), n, 2);
        while left > 1 {
            if p * p > left {
                p = left;
            }
            if left.is_multiple_of(p) {
                factors.push(p);
                left /= p;
            } else {
                p += 1;
            }
        }
        Dft { factors, cos, sin }
    }

    /// `re + i·im` transformed in place, `e^(-2πikn/N)` (or `+` if
    /// `inverse`), unscaled.
    fn run(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let from = (re.to_vec(), im.to_vec());
        let widest = self.factors.last().copied().unwrap_or(1);
        let mut part = vec![(0.0, 0.0); widest];
        let sign = if inverse { 1.0 } else { -1.0 };
        self.split(
            &self.factors,
            (&from.0, &from.1),
            1,
            sign,
            re,
            im,
            &mut part,
        );
    }

    /// The transform of every `stride`-th point of `from` into `re` and
    /// `im`, whose length is the product of `factors`: `p` transforms of
    /// every `p`-th of those points, joined.
    #[allow(clippy::too_many_arguments)]
    fn split(
        &self,
        factors: &[usize],
        from: (&[f64], &[f64]),
        stride: usize,
        sign: f64,
        re: &mut [f64],
        im: &mut [f64],
        part: &mut [(f64, f64)],
    ) {
        let Some((&p, rest)) = factors.split_first() else {
            (re[0], im[0]) = (from.0[0], from.1[0]);
            return;
        };
        let m = re.len() / p;
        for i in 0..p {
            let (span, at) = (i * m..(i + 1) * m, i * stride);
            self.split(
                rest,
                (&from.0[at..], &from.1[at..]),
                stride * p,
                sign,
                &mut re[span.clone()],
                &mut im[span],
                part,
            );
        }
        // A root of this length's is every `stride`-th of `n`'s; `k` is
        // under the length.
        let root = |k: usize| (self.cos[k * stride], sign * self.sin[k * stride]);
        if p == 2 {
            let (re, re_odd) = re.split_at_mut(m);
            let (im, im_odd) = im.split_at_mut(m);
            for k in 0..m {
                let (c, s) = root(k);
                let tr = re_odd[k] * c - im_odd[k] * s;
                let ti = re_odd[k] * s + im_odd[k] * c;
                (re_odd[k], im_odd[k]) = (re[k] - tr, im[k] - ti);
                (re[k], im[k]) = (re[k] + tr, im[k] + ti);
            }
            return;
        }
        for k in 0..m {
            for (i, held) in part[..p].iter_mut().enumerate() {
                let ((c, s), at) = (root(i * k), i * m + k);
                *held = (re[at] * c - im[at] * s, re[at] * s + im[at] * c);
            }
            for q in 0..p {
                let (mut sr, mut si) = part[0];
                for (i, &(a, b)) in part[..p].iter().enumerate().skip(1) {
                    let (c, s) = root(i * q % p * m);
                    sr += a * c - b * s;
                    si += a * s + b * c;
                }
                (re[q * m + k], im[q * m + k]) = (sr, si);
            }
        }
    }
}

/// A neural source-filter vocoder's sine source (`SineGen`): F0, given a
/// sample, as `harmonics` sines of its multiples (the fundamental first),
/// each of amplitude `sine_amp` where F0 is voiced (over
/// `voiced_threshold`) and silent where not, plus Gaussian noise of
/// `noise_std` voiced and `sine_amp / 3` unvoiced. Each overtone starts at a
/// random phase; the fundamental at 0. A phase is the running sum of a
/// sample's frequency over `rate`; where `integrate` is over 1 the sum runs
/// at `1 / integrate` of the rate (each rate resampled linearly, as torch's
/// `interpolate(mode = "linear")` does), as iSTFTNet's source sums it.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct SineSource {
    pub rate: u32,
    pub harmonics: usize,
    #[serde(default = "one")]
    pub integrate: usize,
    pub sine_amp: f32,
    pub noise_std: f32,
    pub voiced_threshold: f32,
}

const fn one() -> usize {
    1
}

impl SineSource {
    /// The source of `f0` (Hz a sample): `harmonics` columns a sample,
    /// sample-major; `seed` draws its starting phases and noise.
    #[must_use]
    pub fn sines(&self, f0: &[f32], seed: u64) -> Vec<f32> {
        let (len, h) = (f0.len(), self.harmonics);
        let mut rng = Rng::new(seed);
        let rate = f64::from(self.rate);
        // a sample's phase step, a cycle's fraction, per harmonic
        let mut rad = vec![0.0f64; len * h];
        for t in 0..len {
            for k in 0..h {
                rad[t * h + k] = (f64::from(f0[t]) * (k + 1) as f64 / rate).rem_euclid(1.0);
            }
        }
        // the first sample's overtones start at a random phase
        for r in rad.iter_mut().take(h).skip(1) {
            *r += rng.uniform();
        }
        let mut phase = vec![0.0f64; len * h];
        let u = self.integrate.max(1);
        if u == 1 {
            for k in 0..h {
                let mut acc = 0.0;
                for t in 0..len {
                    acc += rad[t * h + k];
                    phase[t * h + k] = acc * 2.0 * PI;
                }
            }
        } else {
            let down = len / u;
            for k in 0..h {
                let col: Vec<f64> = (0..len).map(|t| rad[t * h + k]).collect();
                let mut acc = 0.0;
                let coarse: Vec<f64> = linear(&col, down)
                    .into_iter()
                    .map(|r| {
                        acc += r;
                        acc * 2.0 * PI * u as f64
                    })
                    .collect();
                for (t, p) in linear(&coarse, down * u).into_iter().enumerate() {
                    phase[t * h + k] = p;
                }
            }
        }
        let amp = f64::from(self.sine_amp);
        let mut out = vec![0.0f32; len * h];
        for t in 0..len {
            let voiced = f0[t] > self.voiced_threshold;
            let noise_amp = if voiced {
                f64::from(self.noise_std)
            } else {
                amp / 3.0
            };
            for k in 0..h {
                let sine = if voiced {
                    phase[t * h + k].sin() * amp
                } else {
                    0.0
                };
                out[t * h + k] = (sine + noise_amp * rng.normal()) as f32;
            }
        }
        out
    }
}

/// `x` resampled to `len` points linearly, as torch's
/// `interpolate(mode = "linear", align_corners = False)` resamples it.
fn linear(x: &[f64], len: usize) -> Vec<f64> {
    if x.is_empty() {
        return vec![0.0; len];
    }
    let scale = x.len() as f64 / len as f64;
    (0..len)
        .map(|i| {
            let src = ((i as f64 + 0.5) * scale - 0.5).max(0.0);
            let lo = (src.floor() as usize).min(x.len() - 1);
            let hi = (lo + 1).min(x.len() - 1);
            let l = src - lo as f64;
            x[lo] * (1.0 - l) + x[hi] * l
        })
        .collect()
}

/// A small seeded generator: SplitMix64 draws, Box-Muller normals.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u = self.uniform().max(1e-300);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(len: usize) -> Vec<f32> {
        (0..len)
            .map(|t| (0.3 * (t as f64 * 0.21).sin() + 0.1 * (t as f64 * 1.3).cos()) as f32)
            .collect()
    }

    #[test]
    fn a_signal_comes_back_through_its_spectrum() {
        // kokoro's (20/5) and vocos's (1024/256) sizes
        for stft in [
            Stft {
                n_fft: 20,
                hop: 5,
                win_length: 20,
            },
            Stft {
                n_fft: 1024,
                hop: 256,
                win_length: 0,
            },
            Stft {
                n_fft: 16,
                hop: 4,
                win_length: 12,
            },
        ] {
            let x = tone(stft.hop * 40);
            let s = stft.forward(&x);
            assert_eq!(s.frames, 41);
            assert_eq!(s.bins, stft.n_fft / 2 + 1);
            let y = stft.inverse(s.frames, &s.magnitude, &s.phase);
            assert_eq!(y.len(), x.len());
            let worst = x
                .iter()
                .zip(&y)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(worst < 1e-4, "{stft:?}: {worst}");
        }
    }

    #[test]
    fn a_real_bin_below_zero_turns_by_pi_as_torchs_does() {
        for (n_fft, hop) in [(20, 5), (16, 4), (736, 184)] {
            let stft = Stft {
                n_fft,
                hop,
                win_length: 0,
            };
            let x: Vec<f32> = (0..hop * 40)
                .map(|t| (t * 37 % 101) as f32 / 101.0 - 0.9)
                .collect();
            let s = stft.forward(&x);
            for frame in s.phase.chunks(s.bins) {
                for angle in [frame[0], frame[s.bins - 1]] {
                    assert!(angle == 0.0 || angle == PI as f32, "{n_fft}: {angle}");
                }
            }
        }
    }

    /// `torch.fft.fft` of `((37 t) mod 101 - 50) / 50` in f64, at sizes of
    /// large prime factors (`2^5 · 23`, `2^5 · 3 · 23`) and a prime.
    #[test]
    fn a_transform_of_any_size_is_torchs() {
        let cases = [
            (736, 1, (-1.260_615_481, -0.144_191_617)),
            (736, 245, (-0.760_337_069, 0.289_429_217)),
            (2208, 736, (0.13, -2.407_550_623)),
            (2208, 2203, (-1.203_173_741, 0.069_996_657)),
            (97, 32, (-1.473_107_084, 0.922_929_34)),
            (97, 92, (-1.875_086_574, 0.132_891_754)),
        ];
        for (n, k, (want_re, want_im)) in cases {
            let x: Vec<f64> = (0..n)
                .map(|t| ((t * 37 % 101) as f64 - 50.0) / 50.0)
                .collect();
            let (mut re, mut im) = (x.clone(), vec![0.0; n]);
            let dft = Dft::new(n);
            dft.run(&mut re, &mut im, false);
            let off = (re[k] - want_re).hypot(im[k] - want_im);
            assert!(off < 1e-8, "{n} at {k}: {} {}", re[k], im[k]);
            dft.run(&mut re, &mut im, true);
            for (t, x) in x.iter().enumerate() {
                let back = (re[t] / n as f64 - x).hypot(im[t] / n as f64);
                assert!(back < 1e-12, "{n}: point {t} comes back {back} off");
            }
        }
    }

    #[test]
    fn a_bin_is_torchs() {
        // a cosine on bin 2 of a 20-point frame: half its energy there, phase 0
        let stft = Stft {
            n_fft: 20,
            hop: 5,
            win_length: 20,
        };
        let x: Vec<f32> = (0..100)
            .map(|t| (2.0 * PI * 2.0 * t as f64 / 20.0).cos() as f32)
            .collect();
        let s = stft.forward(&x);
        let mid = 10 * s.bins;
        // Hann's sum is n/2: the bin holds n/4
        assert!(
            (s.magnitude[mid + 2] - 5.0).abs() < 1e-4,
            "{}",
            s.magnitude[mid + 2]
        );
        assert!(s.phase[mid + 2].abs() < 1e-4);
        assert!(s.magnitude[mid + 5] < 1e-4);
    }

    #[test]
    fn a_voiced_source_sounds_its_harmonics_and_an_unvoiced_one_noise() {
        let src = SineSource {
            rate: 24000,
            harmonics: 3,
            integrate: 300,
            sine_amp: 0.1,
            noise_std: 0.0,
            voiced_threshold: 10.0,
        };
        let mut f0 = vec![200.0f32; 2400];
        f0.extend(vec![0.0f32; 2400]);
        let s = src.sines(&f0, 7);
        assert_eq!(s.len(), 4800 * 3);
        // the fundamental: 200 Hz, 0.1 high, its phase summed a coarse step
        // at a time (torch's resampling centers each half a step on)
        for t in [600usize, 1000, 1500] {
            let want = 0.1 * (2.0 * PI * 200.0 * (t as f64 + 150.5) / 24000.0).sin();
            assert!(
                (f64::from(s[t * 3]) - want).abs() < 2e-3,
                "{t}: {} {want}",
                s[t * 3]
            );
        }
        let unvoiced: f32 = (3000..4800).map(|t| s[t * 3 + 1].abs()).sum::<f32>() / 1800.0;
        assert!(unvoiced > 0.01 && unvoiced < 0.05, "{unvoiced}");
    }
}
