//! The signal steps a vocoder's driver takes on the host, between the
//! model's readings: a short-time Fourier transform and its inverse as
//! torch's `stft`/`istft` compute them (`center = True`, a periodic Hann
//! window), and the harmonic-plus-noise source a neural source-filter
//! vocoder (iSTFTNet, HiFT) excites its upsampler with from F0. Each is
//! plain arithmetic over `f32` rows, sized by its parameters, so any
//! family's sizes are its own meta's.

use serde::Deserialize;
use std::f64::consts::PI;

mod lanes;

use lanes::{LANES, Lanes};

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
        out.magnitude.resize(frames * bins, 0.0);
        out.phase.resize(frames * bins, 0.0);
        let mut re = vec![[0.0; LANES]; n];
        let mut im = vec![[0.0; LANES]; n];
        let mut hold = Hold::default();
        for from in (0..frames).step_by(LANES) {
            let count = LANES.min(frames - from);
            im.fill([0.0; LANES]);
            for (k, re) in re.iter_mut().enumerate() {
                for (lane, re) in re.iter_mut().enumerate().take(count) {
                    let start = ((from + lane) * self.hop) as isize - half as isize;
                    *re = f64::from(at(start + k as isize) * w[k]);
                }
            }
            dft.of(&mut re, &mut im, false, &mut hold);
            // A real signal's DC and Nyquist bins are real: their angle is
            // 0 or π, never the -π a rounding's sign makes of it.
            im[0] = [0.0; LANES];
            if n.is_multiple_of(2) {
                im[half] = [0.0; LANES];
            }
            for k in 0..bins {
                let angle = lanes::atan2(&im[k], &re[k]);
                for lane in 0..count {
                    let at = (from + lane) * bins + k;
                    out.magnitude[at] = re[k][lane].hypot(im[k][lane]) as f32;
                    out.phase[at] = angle[lane] as f32;
                }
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
        let bins = self.bins();
        assert_eq!(
            magnitude.len(),
            frames * bins,
            "a frame holds {bins} magnitudes"
        );
        let mut overlap = Overlap::new(*self);
        let mut out = overlap.push(magnitude, phase);
        out.extend(overlap.finish());
        out.truncate(self.samples(frames));
        out
    }
}

/// [`Stft::inverse`] of a stream: each push's frames follow those before
/// it, and answers the samples no later frame adds to.
pub struct Overlap {
    stft: Stft,
    window: Vec<f32>,
    dft: Dft,
    frames: usize,
    /// The `n_fft` samples from the next frame's first on: the frames'
    /// windowed sum, and their windows' squares'.
    sum: Vec<f64>,
    env: Vec<f64>,
}

impl Overlap {
    #[must_use]
    pub fn new(stft: Stft) -> Overlap {
        Overlap {
            stft,
            window: stft.window(),
            dft: Dft::new(stft.n_fft),
            frames: 0,
            sum: vec![0.0; stft.n_fft],
            env: vec![0.0; stft.n_fft],
        }
    }

    /// The samples settled by the frames of `magnitude` and `phase`.
    pub fn push(&mut self, magnitude: &[f32], phase: &[f32]) -> Vec<f32> {
        assert_eq!(magnitude.len(), phase.len(), "a phase a magnitude");
        let mut bins = Vec::with_capacity(magnitude.len() + LANES);
        for (magnitude, phase) in magnitude.chunks(LANES).zip(phase.chunks(LANES)) {
            let mut angle = [0.0; LANES];
            (angle.iter_mut().zip(phase)).for_each(|(angle, &p)| *angle = f64::from(p));
            let (sin, cos) = lanes::sin_cos(&angle);
            let turned = magnitude.iter().zip(cos.iter().zip(&sin));
            bins.extend(turned.map(|(&m, (cos, sin))| (f64::from(m) * cos, f64::from(m) * sin)));
        }
        self.push_bins(magnitude.len(), |b| bins[b])
    }

    /// The samples settled by the frames whose `len` bins `bin` gives the
    /// real and imaginary part of, frame-major.
    pub fn push_bins(&mut self, len: usize, bin: impl Fn(usize) -> (f64, f64)) -> Vec<f32> {
        let (n, half, bins, hop) = (
            self.stft.n_fft,
            self.stft.n_fft / 2,
            self.stft.bins(),
            self.stft.hop,
        );
        assert!(len.is_multiple_of(bins), "a frame holds {bins} bins");
        let mut out = Vec::with_capacity(len / bins * hop);
        let (mut re, mut im) = (vec![[0.0; LANES]; n], vec![[0.0; LANES]; n]);
        let mut hold = Hold::default();
        let frames = len / bins;
        for from in (0..frames).step_by(LANES) {
            let count = LANES.min(frames - from);
            // the full spectrum, Hermitian: a one-sided spectrum's DC and
            // Nyquist bins read as real (as irfft reads them)
            for k in 0..n {
                let (b, conj) = if k < bins { (k, false) } else { (n - k, true) };
                let real_only = b == 0 || (n % 2 == 0 && b == half);
                for lane in 0..count {
                    let (real, imaginary) = bin((from + lane) * bins + b);
                    re[k][lane] = real;
                    im[k][lane] = if real_only {
                        0.0
                    } else if conj {
                        -imaginary
                    } else {
                        imaginary
                    };
                }
            }
            self.dft.of(&mut re, &mut im, true, &mut hold);
            for lane in 0..count {
                for (k, re) in re.iter().enumerate() {
                    let wk = f64::from(self.window[k]);
                    self.sum[k] += re[lane] / n as f64 * wk;
                    self.env[k] += wk * wk;
                }
                self.settle(hop, &mut out);
                self.frames += 1;
            }
        }
        out
    }

    /// The samples left once the last frame is pushed, to a hop past its
    /// center: `frames · hop` in all (torch's `istft` of that `length`).
    pub fn finish(mut self) -> Vec<f32> {
        let mut out = Vec::new();
        self.settle(self.stft.n_fft / 2, &mut out);
        out
    }

    /// The next `count` samples onto `out`, those the center trims left out.
    fn settle(&mut self, count: usize, out: &mut Vec<f32>) {
        let from = self.frames * self.stft.hop;
        let trimmed = (self.stft.n_fft / 2).saturating_sub(from).min(count);
        // A sample no window covers (its envelope under 1e-11) is 0, where
        // torch's `istft` refuses the whole signal: the window and hop a
        // vocoder states cover every sample, so none is.
        out.extend((trimmed..count).map(|i| {
            if self.env[i] > 1e-11 {
                (self.sum[i] / self.env[i]) as f32
            } else {
                0.0
            }
        }));
        for held in [&mut self.sum, &mut self.env] {
            held.drain(..count);
            held.resize(self.stft.n_fft, 0.0);
        }
    }
}

/// Channels of a stream mixed to one, each through its own odd run of taps
/// centered on the sample, silence past either end (torch's `Conv1d` of
/// `padding = taps / 2`).
pub struct Mix {
    taps: Vec<Vec<f32>>,
    held: Vec<Vec<f32>>,
}

impl Mix {
    #[must_use]
    pub fn new(taps: Vec<Vec<f32>>) -> Mix {
        let held = taps.iter().map(|t| vec![0.0; t.len() / 2]).collect();
        Mix { taps, held }
    }

    /// The samples `channels`' next, as many each, complete.
    pub fn push(&mut self, channels: &[Vec<f32>]) -> Vec<f32> {
        for (held, next) in self.held.iter_mut().zip(channels) {
            held.extend(next);
        }
        let ready = (self.held.iter().zip(&self.taps))
            .map(|(held, taps)| (held.len() + 1).saturating_sub(taps.len()))
            .min()
            .unwrap_or(0);
        let mut out = vec![0.0f32; ready];
        for (held, taps) in self.held.iter_mut().zip(&self.taps) {
            for (at, y) in out.iter_mut().enumerate() {
                *y += dot(taps, &held[at..]);
            }
            held.drain(..ready);
        }
        out
    }

    pub fn finish(mut self) -> Vec<f32> {
        let rest: Vec<Vec<f32>> = (self.taps.iter())
            .map(|taps| vec![0.0; taps.len() / 2])
            .collect();
        self.push(&rest)
    }
}

/// The sum of `taps` over as many samples of `x`.
fn dot(taps: &[f32], x: &[f32]) -> f32 {
    taps.iter().zip(x).map(|(&t, &x)| t * x).sum()
}

/// A resampling between two rates: a sinc of `zeros` crossings a side under
/// a Hann window, cut off at `rolloff` of the lower rate's Nyquist
/// (torchaudio's `sinc_interp_hann`, `zeros` its `lowpass_filter_width`).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Resample {
    pub from: usize,
    pub to: usize,
    pub zeros: usize,
    pub rolloff: f64,
}

/// [`Resample`] of a stream.
pub struct Resampler {
    from: usize,
    to: usize,
    /// The samples a phase reads ahead of its block's first.
    width: usize,
    /// Each output phase's taps over a block of `from` samples.
    phases: Vec<Vec<f32>>,
    held: Vec<f32>,
    taken: usize,
    made: usize,
}

impl Resampler {
    #[must_use]
    pub fn new(by: Resample) -> Resampler {
        let shared = {
            let (mut a, mut b) = (by.from, by.to);
            while b > 0 {
                (a, b) = (b, a % b);
            }
            a.max(1)
        };
        let (from, to) = (by.from / shared, by.to / shared);
        let base = from.min(to) as f64 * by.rolloff;
        let zeros = by.zeros as f64;
        let width = (zeros * from as f64 / base).ceil() as usize;
        let phases = (0..to)
            .map(|phase| {
                (0..2 * width + from)
                    .map(|tap| {
                        let at = (tap as f64 - width as f64) / from as f64;
                        let t = ((at - phase as f64 / to as f64) * base).clamp(-zeros, zeros);
                        let window = (t * PI / zeros / 2.0).cos().powi(2);
                        let sinc = if t == 0.0 {
                            1.0
                        } else {
                            (t * PI).sin() / (t * PI)
                        };
                        (sinc * window * base / from as f64) as f32
                    })
                    .collect()
            })
            .collect();
        Resampler {
            from,
            to,
            width,
            phases,
            held: vec![0.0; width],
            taken: 0,
            made: 0,
        }
    }

    /// The samples the stream's next `x` completes.
    pub fn push(&mut self, x: &[f32]) -> Vec<f32> {
        self.taken += x.len();
        self.held.extend(x);
        self.blocks()
    }

    fn blocks(&mut self) -> Vec<f32> {
        let mut out = Vec::new();
        let mut at = 0;
        while self.held.len() >= at + 2 * self.width + self.from {
            out.extend(self.phases.iter().map(|taps| dot(taps, &self.held[at..])));
            at += self.from;
        }
        self.held.drain(..at);
        self.made += out.len();
        out
    }

    /// The samples left: the whole stream's `ceil(taken · to / from)`.
    pub fn finish(mut self) -> Vec<f32> {
        let left = (self.taken * self.to).div_ceil(self.from) - self.made;
        self.held
            .resize(self.held.len() + self.width + self.from, 0.0);
        let mut out = self.blocks();
        out.truncate(left);
        out
    }
}

/// `x` turned down by `headroom_db` decibels, and past `limit_db` bent under
/// full scale by a `tanh`.
pub fn limit(x: &mut [f32], headroom_db: f32, limit_db: f32) {
    let gain = 10f32.powf(-headroom_db / 20.0);
    let knee = 10f32.powf(limit_db / 20.0);
    let over = 1.0 - knee;
    for x in x {
        *x *= gain;
        if x.abs() > knee {
            *x = (knee + over * ((x.abs() - knee) / over).tanh()).copysign(*x);
        }
    }
}

/// How a release levels a whole recording it hands out: to `lufs` (the
/// gated loudness of ITU-R BS.1770), then its peaks past `knee_db` bent
/// under `ceiling_db` by an exponential, at four times the rate.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Master {
    pub lufs: f64,
    pub knee_db: f64,
    pub ceiling_db: f64,
}

impl Master {
    /// `x`, `channels` interleaved at `rate`, leveled.
    pub fn level(&self, x: &mut [f32], channels: usize, rate: u32) {
        let gain = loudness(x, channels, rate)
            .map_or(1.0, |lufs| 10f64.powf((self.lufs - lufs) / 20.0)) as f32;
        let full = |db: f64| 10f64.powf(db / 20.0) as f32;
        let (knee, ceiling) = (full(self.knee_db), full(self.ceiling_db));
        let room = ceiling - knee;
        let by = |from, to| Resample {
            from,
            to,
            zeros: 32,
            rolloff: 0.95,
        };
        let len = x.len() / channels;
        for ch in 0..channels {
            let (mut up, mut down) = (Resampler::new(by(1, 4)), Resampler::new(by(4, 1)));
            let bent = |mut wide: Vec<f32>| {
                for x in &mut wide {
                    if x.abs() > knee {
                        let past = (-(x.abs() - knee) / room).exp();
                        *x = (ceiling - room * past).copysign(*x);
                    }
                }
                wide
            };
            let mut at = 0;
            // (never ahead of what is read: a sample waits on later ones)
            let mut lay = |x: &mut [f32], made: Vec<f32>| {
                for y in made {
                    x[at * channels + ch] = y.clamp(-1.0, 1.0);
                    at += 1;
                }
            };
            for start in (0..len).step_by(1 << 16) {
                let end = len.min(start + (1 << 16));
                let block: Vec<f32> = (start..end).map(|i| x[i * channels + ch] * gain).collect();
                let made = down.push(&bent(up.push(&block)));
                lay(x, made);
            }
            let mut made = down.push(&bent(up.finish()));
            made.extend(down.finish());
            lay(x, made);
        }
    }
}

/// The two filters BS.1770 weighs a channel by at `rate`, `[b0, b1, b2, a1,
/// a2]` each: a high shelf, then a high pass.
fn weighing(rate: f64) -> [[f64; 5]; 2] {
    let (k, q) = (
        (PI * 1_681.974_450_955_533 / rate).tan(),
        0.707_175_236_955_419_6,
    );
    let high = 10f64.powf(3.999_843_853_973_347 / 20.0);
    let band = high.powf(0.499_666_774_154_541_6);
    let a0 = 1.0 + k / q + k * k;
    let shelf = [
        (high + band * k / q + k * k) / a0,
        2.0 * (k * k - high) / a0,
        (high - band * k / q + k * k) / a0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / q + k * k) / a0,
    ];
    let (k, q) = (
        (PI * 38.135_470_876_024_44 / rate).tan(),
        0.500_327_037_323_877_3,
    );
    let a0 = 1.0 + k / q + k * k;
    let pass = [
        1.0,
        -2.0,
        1.0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / q + k * k) / a0,
    ];
    [shelf, pass]
}

/// The integrated loudness of `x`, `channels` interleaved at `rate`, in
/// LUFS: blocks of 400 ms every 100, those under -70 LUFS left out, then
/// those 10 LU under the rest. `None` for silence.
#[must_use]
pub fn loudness(x: &[f32], channels: usize, rate: u32) -> Option<f64> {
    let hop = rate as usize / 10;
    let filters = weighing(f64::from(rate));
    let mut hops = vec![0.0; (x.len() / channels / hop).max(4)];
    for ch in 0..channels {
        let mut held = [[0.0; 2]; 2];
        for (i, &x) in x.iter().skip(ch).step_by(channels).enumerate() {
            let mut y = f64::from(x);
            for ([b0, b1, b2, a1, a2], held) in filters.iter().zip(&mut held) {
                let out = b0 * y + held[0];
                *held = [b1 * y - a1 * out + held[1], b2 * y - a2 * out];
                y = out;
            }
            if let Some(hop_sum) = hops.get_mut(i / hop) {
                *hop_sum += y * y / hop as f64;
            }
        }
    }
    let blocks: Vec<f64> = hops
        .windows(4)
        .map(|w| w.iter().sum::<f64>() / 4.0)
        .collect();
    let over = |least: f64| {
        let (sum, n) = (blocks.iter().filter(|&&b| b > least))
            .fold((0.0, 0.0), |(sum, n), b| (sum + b, n + 1.0));
        (n > 0.0).then_some(sum / n)
    };
    let least = 10f64.powf((-70.0 + 0.691) / 10.0);
    let gated = over(least.max(over(least)? * 0.1))?;
    Some(-0.691 + 10.0 * gated.log10())
}

/// A complex DFT of `n` points, split over `n`'s prime factors (Cooley and
/// Tukey's): a part of `p` points summed directly, so `n` costs `n` times the
/// sum of its factors, and a prime `n` its square.
pub struct Dft {
    /// The primes `n` is the product of, ascending.
    factors: Vec<usize>,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

/// What a [`Dft`] transforms: a value, or one of each of several signals.
trait Point: Copy {
    const ZERO: Self;
    fn by(self, factor: f64) -> Self;
    fn and(self, other: Self) -> Self;
    fn less(self, other: Self) -> Self;
}

impl Point for f64 {
    const ZERO: f64 = 0.0;
    #[inline(always)]
    fn by(self, factor: f64) -> f64 {
        self * factor
    }
    #[inline(always)]
    fn and(self, other: f64) -> f64 {
        self + other
    }
    #[inline(always)]
    fn less(self, other: f64) -> f64 {
        self - other
    }
}

impl Point for Lanes {
    const ZERO: Lanes = [0.0; LANES];
    #[inline(always)]
    fn by(self, factor: f64) -> Lanes {
        std::array::from_fn(|i| self[i] * factor)
    }
    #[inline(always)]
    fn and(self, other: Lanes) -> Lanes {
        std::array::from_fn(|i| self[i] + other[i])
    }
    #[inline(always)]
    fn less(self, other: Lanes) -> Lanes {
        std::array::from_fn(|i| self[i] - other[i])
    }
}

/// A [`Dft`]'s scratch: the signal it came from, and the parts of a prime.
struct Hold<T> {
    from: (Vec<T>, Vec<T>),
    part: Vec<(T, T)>,
}

impl<T> Default for Hold<T> {
    fn default() -> Hold<T> {
        Hold {
            from: (Vec::new(), Vec::new()),
            part: Vec::new(),
        }
    }
}

impl Dft {
    #[must_use]
    pub fn new(n: usize) -> Dft {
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
    pub fn run(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        self.of(re, im, inverse, &mut Hold::default());
    }

    /// [`Dft::run`] of one signal or of several side by side, its scratch
    /// kept in `hold`.
    fn of<T: Point>(&self, re: &mut [T], im: &mut [T], inverse: bool, hold: &mut Hold<T>) {
        let Hold { from, part } = hold;
        from.0.clear();
        from.0.extend_from_slice(re);
        from.1.clear();
        from.1.extend_from_slice(im);
        let widest = self.factors.last().copied().unwrap_or(1);
        part.resize(widest, (T::ZERO, T::ZERO));
        let sign = if inverse { 1.0 } else { -1.0 };
        let from = (&from.0[..], &from.1[..]);
        self.split(&self.factors, from, 1, sign, re, im, part);
    }

    /// The transform of every `stride`-th point of `from` into `re` and
    /// `im`, whose length is the product of `factors`: `p` transforms of
    /// every `p`-th of those points, joined.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
    fn split<T: Point>(
        &self,
        factors: &[usize],
        from: (&[T], &[T]),
        stride: usize,
        sign: f64,
        re: &mut [T],
        im: &mut [T],
        part: &mut [(T, T)],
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
                let tr = re_odd[k].by(c).less(im_odd[k].by(s));
                let ti = re_odd[k].by(s).and(im_odd[k].by(c));
                (re_odd[k], im_odd[k]) = (re[k].less(tr), im[k].less(ti));
                (re[k], im[k]) = (re[k].and(tr), im[k].and(ti));
            }
            return;
        }
        for k in 0..m {
            for (i, held) in part[..p].iter_mut().enumerate() {
                let ((c, s), at) = (root(i * k), i * m + k);
                let real = re[at].by(c).less(im[at].by(s));
                *held = (real, re[at].by(s).and(im[at].by(c)));
            }
            for q in 0..p {
                let (mut sr, mut si) = part[0];
                for (i, &(a, b)) in part[..p].iter().enumerate().skip(1) {
                    let (c, s) = root(i * q % p * m);
                    sr = sr.and(a.by(c).less(b.by(s)));
                    si = si.and(a.by(s).and(b.by(c)));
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
        for (rad, &f0) in rad.chunks_mut(h).zip(f0) {
            for (k, r) in rad.iter_mut().enumerate() {
                let turn = f64::from(f0) * (k + 1) as f64 / rate;
                let under = (0.0..1.0).contains(&turn);
                *r = if under { turn } else { turn.rem_euclid(1.0) };
            }
        }
        // the first sample's overtones start at a random phase
        for r in rad.iter_mut().take(h).skip(1) {
            *r += rng.uniform();
        }
        let mut phase = vec![0.0f64; (len * h).next_multiple_of(LANES)];
        let u = self.integrate.max(1);
        let down = len / u;
        let mut acc = vec![0.0; h];
        if u == 1 {
            for (phase, rad) in phase.chunks_mut(h).zip(rad.chunks(h)) {
                for ((p, acc), r) in phase.iter_mut().zip(&mut acc).zip(rad) {
                    *acc += r;
                    *p = *acc * 2.0 * PI;
                }
            }
        } else {
            let mut coarse = vec![0.0; down * h];
            for (coarse, at) in coarse.chunks_mut(h).zip(between(len, down)) {
                for (k, (c, acc)) in coarse.iter_mut().zip(&mut acc).enumerate() {
                    *acc += at.of(&rad, h, k);
                    *c = *acc * 2.0 * PI * u as f64;
                }
            }
            for (phase, at) in phase.chunks_mut(h).zip(between(down, down * u)) {
                for (k, p) in phase.iter_mut().enumerate() {
                    *p = at.of(&coarse, h, k);
                }
            }
        }
        let amp = f64::from(self.sine_amp);
        let mut out = vec![0.0f32; len * h];
        let voiced = |at: usize| f0.get(at / h).is_some_and(|&f0| f0 > self.voiced_threshold);
        for (from, out) in (0..).step_by(LANES).zip(out.chunks_mut(LANES)) {
            let mut draws = [[1.0; LANES], [0.0; LANES]];
            for lane in 0..out.len() {
                draws[0][lane] = rng.uniform().max(1e-300);
                draws[1][lane] = 2.0 * PI * rng.uniform();
            }
            let (logs, (_, turned)) = (lanes::ln(&draws[0]), lanes::sin_cos(&draws[1]));
            let held = std::array::from_fn(|lane| phase[from + lane]);
            let (sines, _) = lanes::sin_cos(&held);
            for (lane, out) in out.iter_mut().enumerate() {
                let (sine, noise_amp) = match voiced(from + lane) {
                    true => (sines[lane] * amp, f64::from(self.noise_std)),
                    false => (0.0, amp / 3.0),
                };
                let normal = (-2.0_f64 * logs[lane]).sqrt() * turned[lane];
                *out = (sine + noise_amp * normal) as f32;
            }
        }
        out
    }
}

/// Where a point lies between two of a row of them.
struct Between {
    low: usize,
    high: usize,
    share: f64,
}

impl Between {
    /// Column `k` there of rows of `h`.
    #[inline(always)]
    fn of(&self, rows: &[f64], h: usize, k: usize) -> f64 {
        rows[self.low * h + k] * (1.0 - self.share) + rows[self.high * h + k] * self.share
    }
}

/// Where the points of `from` resampled to `len` linearly lie, as torch's
/// `interpolate(mode = "linear", align_corners = False)` resamples them.
fn between(from: usize, len: usize) -> impl Iterator<Item = Between> {
    let scale = from as f64 / len as f64;
    (0..len).map(move |i| {
        let at = ((i as f64 + 0.5) * scale - 0.5).max(0.0);
        let low = (at.floor() as usize).min(from.saturating_sub(1));
        Between {
            low,
            high: (low + 1).min(from.saturating_sub(1)),
            share: at - low as f64,
        }
    })
}

/// A small seeded generator: SplitMix64 draws.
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
            assert!(y.iter().all(|v| v.is_finite()));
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
    fn a_stream_in_pieces_is_the_stream_whole() {
        let stft = Stft {
            n_fft: 20,
            hop: 5,
            win_length: 0,
        };
        let s = stft.forward(&tone(stft.hop * 40));
        let by = Resample {
            from: 3,
            to: 2,
            zeros: 6,
            rolloff: 0.99,
        };
        let run = |frames: usize| {
            let mut overlap = Overlap::new(stft);
            let mut mix = Mix::new(vec![vec![0.5, 1.0, -0.25]]);
            let mut resampler = Resampler::new(by);
            let mut out = Vec::new();
            let step = frames * s.bins;
            for (m, p) in s.magnitude.chunks(step).zip(s.phase.chunks(step)) {
                let x = mix.push(&[overlap.push(m, p)]);
                out.extend(resampler.push(&x));
            }
            let x = mix.push(&[overlap.finish()]);
            out.extend(resampler.push(&x));
            out.extend(resampler.push(&mix.finish()));
            out.extend(resampler.finish());
            out
        };
        let whole = run(s.frames);
        assert_eq!(whole.len(), (s.frames * stft.hop * 2).div_ceil(3));
        for frames in [1, 3, 7] {
            assert!(run(frames) == whole, "{frames} frames a piece");
        }
    }

    /// BS.1770's own check: a 997 Hz sine at full scale in one channel of
    /// two reads -3.01 LUFS; leveled to -16, its peak is 13 dB down. One
    /// far past the ceiling ends under it.
    #[test]
    fn a_recording_is_leveled_to_a_loudness_under_a_ceiling() {
        let sine = |of: f64| -> Vec<f32> {
            (0..48_000 * 2)
                .flat_map(|i| {
                    [
                        (of * (f64::from(i) * 997.0 * 2.0 * PI / 48e3).sin()) as f32,
                        0.0,
                    ]
                })
                .collect()
        };
        let mut x = sine(1.0);
        assert!((loudness(&x, 2, 48_000).unwrap() + 3.01).abs() < 0.02);
        let master = |lufs| Master {
            lufs,
            knee_db: -2.0,
            ceiling_db: -0.01,
        };
        master(-16.0).level(&mut x, 2, 48_000);
        assert!((loudness(&x, 2, 48_000).unwrap() + 16.0).abs() < 0.02);
        let mut x = sine(0.1);
        master(3.0).level(&mut x, 2, 48_000);
        let peak = x[9_600..180_000].iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!((0.97..=1.0).contains(&peak), "{peak}");
    }

    /// `torchaudio`'s resampling of 40 samples from 3 to 2, and torch's
    /// `conv1d` of them and their reverse, padded by one.
    #[test]
    fn a_resampling_and_a_mix_are_torchs() {
        let x: Vec<f32> = (0..40)
            .map(|t| ((t * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let mut resampler = Resampler::new(Resample {
            from: 3,
            to: 2,
            zeros: 6,
            rolloff: 0.99,
        });
        let mut y = resampler.push(&x);
        y.extend(resampler.finish());
        assert_eq!(y.len(), 27);
        let near = |got: f32, want: f32| assert!((got - want).abs() < 2e-6, "{got} {want}");
        for (at, want) in [
            (0, -0.799_969),
            (1, 0.150_191),
            (13, 0.526_156),
            (26, -0.021_469),
        ] {
            near(y[at], want);
        }
        let mut mix = Mix::new(vec![vec![0.5, 1.0, -0.25], vec![0.1, -0.2, 0.3]]);
        let back: Vec<f32> = x.iter().rev().copied().collect();
        let mut z = mix.push(&[x, back]);
        z.extend(mix.finish());
        assert_eq!(z.len(), 40);
        for (at, want) in [(0, -0.593), (1, -1.058), (20, -0.132), (39, 0.184)] {
            near(z[at], want);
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
