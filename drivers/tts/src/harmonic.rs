//! The signal steps between an iSTFT speaker's readings, in its passes' own
//! programs: the harmonic source's sines before the pass that merges them,
//! the excitation's transform after it, and the audio after the vocoder's.
//! A sample is thousands of operations of them, which a guest steps through
//! one by one on a host that interprets it; the device takes them at once.
//! They answer as [`inferlet::vocoder`]'s do, in `f32`.

use inferlet::eta::prelude::*;
use inferlet::vocoder::{SineSource, Stft, hann};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// The sines of an F0 of `per` samples a value, as the program that writes
/// them: `[samples, harmonics]`.
pub struct Sines {
    source: SineSource,
    per: u32,
    samples: u32,
    /// Between the middles of two of F0's values a phase runs straight: each
    /// run's first phase and what it adds, in cycles, a harmonic a column.
    from: Channel,
    step: Channel,
    voiced: Channel,
    key: Channel,
}

impl Sines {
    /// `source`, which integrates a phase once every `integrate` samples, over
    /// `f0`, a value each held that long.
    pub fn new(source: SineSource, f0: &[f32], seed: u64) -> Sines {
        let (per, h) = (source.integrate, source.harmonics);
        let rows = f0.len() + 1;
        let (mut from, mut step) = (vec![0f32; rows * h], vec![0f32; rows * h]);
        for k in 0..h {
            let turn = |f0: f32| {
                let turn = f64::from(f0) * (k + 1) as f64 / f64::from(source.rate);
                turn.rem_euclid(1.0) * per as f64
            };
            let mut phase = 0.0;
            for (at, &hz) in f0.iter().enumerate() {
                // (up to the first middle the phase stands still, as past the last)
                let add = turn(hz);
                if at == 0 {
                    phase = add;
                    from[k] = phase.fract() as f32;
                } else {
                    from[at * h + k] = phase.fract() as f32;
                    step[at * h + k] = add as f32;
                    phase += add;
                }
            }
            from[f0.len() * h + k] = phase.fract() as f32;
        }
        let shape = [rows as u32, h as u32];
        let voiced: Vec<f32> = (f0.iter())
            .map(|&f0| f32::from(u8::from(f0 > source.voiced_threshold)))
            .collect();
        Sines {
            source,
            per: per as u32,
            samples: (f0.len() * per) as u32,
            from: Channel::from_shaped(shape, from),
            step: Channel::from_shaped(shape, step),
            voiced: Channel::from(voiced),
            key: Channel::from([seed as u32, (seed >> 32) as u32]),
        }
    }

    pub fn program(&self) -> Tensor {
        let shape = [self.samples, self.source.harmonics as u32];
        let wide = |column: Tensor| broadcast(reshape(column, [self.samples, 1]), shape);
        let at = iota(self.samples);
        let middle = &at + self.per / 2;
        let run = &middle / self.per;
        let share = (cast(&middle % self.per, dtype::f32) + 0.5f32) / self.per as f32;
        let cycles = gather(self.from.read(), &run) + gather(self.step.read(), &run) * wide(share);
        let voiced = wide(gather(self.voiced.read(), at / self.per));
        let noise = &voiced * (self.source.noise_std - self.source.sine_amp / 3.0)
            + self.source.sine_amp / 3.0;
        sin(whole_turns_off(cycles) * TAU) * voiced * self.source.sine_amp
            + normal(self.key.read(), shape) * noise
    }
}

/// `x` less its whole part.
fn whole_turns_off(x: Tensor) -> Tensor {
    let whole = cast(cast(&x, dtype::u32), dtype::f32);
    x - whole
}

/// The angle of the points (`x`, `y`), to within a few roundings.
fn angle(y: &Tensor, x: &Tensor) -> Tensor {
    // (an arctangent to 2e-8 over [0, 1]: Abramowitz and Stegun, 4.4.49)
    const A: [f32; 8] = [
        0.002_866_225_7,
        -0.016_165_737,
        0.042_909_614,
        -0.075_289_64,
        0.106_562_64,
        -0.142_088_99,
        0.199_935_51,
        -0.333_331_45,
    ];
    let (up, over) = (abs(y), abs(x));
    let t = min_elem(&up, &over) / max_elem(max_elem(&up, &over), 1e-30f32);
    let z = &t * &t;
    let series = A[1..].iter().fold(&z * A[0], |sum, &a| (sum + a) * &z) + 1.0f32;
    let t = t * series;
    let t = select(gt(&up, &over), FRAC_PI_2 - &t, &t);
    let t = select(lt(x, 0.0f32), PI - &t, &t);
    select(lt(y, 0.0f32), -&t, t)
}

/// A windowed transform's frames on the device: `n_fft` points of which each
/// is a whole number of hops.
pub struct Framed {
    stft: Stft,
    /// `[n_fft, bins]` each way, the window in them.
    cos: Channel,
    sin: Channel,
    /// The window's square.
    square: Channel,
}

impl Framed {
    /// `stft`'s forward transform, or its inverse (`back`), the window over the
    /// transform's length.
    pub fn new(stft: Stft, back: bool) -> Framed {
        let (n, bins) = (stft.n_fft, stft.bins());
        let window = hann(n);
        let table = |turn: fn(f64) -> f64, real: bool| {
            let mut table = vec![0f32; n * bins];
            for (at, v) in table.iter_mut().enumerate() {
                let (i, k) = (at / bins, at % bins);
                let edge = k == 0 || 2 * k == n;
                // (the edge bins of a real signal are real)
                if edge && !real {
                    continue;
                }
                let of = std::f64::consts::TAU * ((i * k) % n) as f64 / n as f64;
                let both = if edge { 1.0 } else { 2.0 };
                let scale = if back { both / n as f64 } else { 1.0 };
                *v = (turn(of) * scale * f64::from(window[i])) as f32;
            }
            Channel::from_shaped([n as u32, bins as u32], table)
        };
        Framed {
            stft,
            cos: table(f64::cos, true),
            sin: table(|x| -x.sin(), false),
            square: Channel::from(window.iter().map(|w| w * w).collect::<Vec<f32>>()),
        }
    }

    /// The magnitudes and angles of `x`'s `frames` frames past the first
    /// (`[frames, bins]` each), `x` reflected at its ends.
    pub fn forward(&self, x: Tensor, frames: u32) -> (Tensor, Tensor) {
        let (n, hop) = (self.stft.n_fft as u32, self.stft.hop as u32);
        let last = (x.shape().dims()[0] - 1) as i32;
        let point = iota(frames * n);
        let at = cast((&point / n + 1u32) * hop + point % n, dtype::i32) - (n / 2) as i32;
        let at = last - abs(last - abs(at));
        let framed = reshape(gather(x, cast(at, dtype::u32)), [frames, n]);
        let (re, im) = (
            matmul(&framed, self.cos.read()),
            matmul(framed, self.sin.read()),
        );
        (sqrt(&re * &re + &im * &im), angle(&im, &re))
    }

    /// The samples of `frames` frames of `magnitude` and `phase` past a first
    /// that is silent: a hop a frame.
    pub fn inverse(&self, magnitude: &Tensor, phase: &Tensor, frames: u32) -> Tensor {
        let (n, hop) = (self.stft.n_fft as u32, self.stft.hop as u32);
        let framed = matmul(magnitude * cos(phase), transpose(self.cos.read()))
            + matmul(magnitude * sin(phase), transpose(self.sin.read()));
        let framed = reshape(framed, [frames * n]);
        let square = self.square.read();
        // A sample lies in the frame that began last and those before it.
        let sample = iota(frames * hop) + n / 2;
        let (newest, into) = (cast(&sample / hop, dtype::i32), sample % hop);
        let mut sum = None;
        for back in 0..n / hop {
            let frame = &newest - back as i32;
            let point = &into + back * hop;
            let there = |from: i32| and(ge(&frame, from), le(&frame, frames as i32));
            // (one not there reads frame 1, and counts for nothing)
            let row = cast(select(there(1), &frame - 1i32, 0i32), dtype::u32);
            let value = gather(&framed, row * n + &point) * cast(there(1), dtype::f32);
            let weight = gather(&square, point) * cast(there(0), dtype::f32);
            sum = Some(match sum {
                None => (value, weight),
                Some((v, w)) => (v + value, w + weight),
            });
        }
        let (value, weight) = sum.expect("a frame is at least a hop");
        max_elem(min_elem(value / weight, 1.0f32), -1.0f32)
    }
}

/// A spectrum's frames packed `each` a row: all the magnitudes, then all the
/// angles, each a bin's frames side by side.
pub fn packed(magnitude: Tensor, phase: Tensor, rows: u32, bins: u32, each: u32) -> Tensor {
    let wide = 2 * bins * each;
    let at = iota(rows * wide);
    let (row, column) = (&at / wide, at % wide);
    let within = &column % (bins * each);
    let from = (row * each + &within % each) * bins + within / each;
    let flat = [rows * each * bins];
    select(
        lt(column, bins * each),
        gather(reshape(magnitude, flat), &from),
        gather(reshape(phase, flat), &from),
    )
}
