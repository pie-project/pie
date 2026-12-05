//! The wafer's Gumbel noise (ops/vm_math.csl), op for op: not eta-ir's rng but as good a draw for
//! far less (a 32-bit hash and a table of the quantile, the tails by a table's logarithm; no u64
//! multiply, division or libm): a seat's
//! pass seeds `seed(key, counter)`, a vocabulary id's noise is `gumbel(seed, id)`. A draw at a
//! temperature then follows the softmax as eta's does, its tokens not eta's.

use std::sync::OnceLock;

const PHI: u32 = 0x9E37_79B9;

/// lowbias32 (Wellons): a 32-bit mix.
#[must_use]
pub fn mix(v: u32) -> u32 {
    let mut x = v;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// A pass's seed: its seat's key and the pass's counter.
#[must_use]
pub fn seed(key: u32, counter: u32) -> u32 {
    mix(key ^ mix(counter.wrapping_add(PHI)))
}

/// ln x for a positive normal `x`: its exponent's, and its mantissa (folded into [0.707, 1.414))
/// by the atanh series to s^7.
#[must_use]
pub fn ln(x: f32) -> f32 {
    let b = x.to_bits();
    let mut e = ((b >> 23) & 0xff) as i32 - 127;
    let mut m = f32::from_bits((b & 0x007f_ffff) | 0x3f80_0000);
    if m > std::f32::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let series = 2.0 * s * (1.0 + z * (1.0 / 3.0 + z * (0.2 + z * (1.0 / 7.0))));
    e as f32 * std::f32::consts::LN_2 + series
}

/// The table's entries: `T[j] = ln c`, `R[j] = 1 / c` at c = 1 + (j - 64) / 128.
pub const TABLE: usize = 128;

fn table() -> &'static ([f32; TABLE], [f32; TABLE]) {
    static T: OnceLock<([f32; TABLE], [f32; TABLE])> = OnceLock::new();
    T.get_or_init(|| {
        let (mut t, mut r) = ([0f32; TABLE], [0f32; TABLE]);
        for j in 0..TABLE {
            let c = 1.0 + (j as f32 - 64.0) * (1.0 / 128.0);
            t[j] = ln(c);
            r[j] = 1.0 / c;
        }
        (t, r)
    })
}

/// ln x for a positive normal `x` by the table: its mantissa folded into [0.707, 1.414) as 1 + t,
/// the nearest c = 1 + j / 128, ln c + q - q^2 / 2 for q = (t - j / 128) / c. Exact near 1 to its
/// relative error (j = 0: t - t^2 / 2), within 3e-8 elsewhere; no division.
#[must_use]
pub fn ln_fast(x: f32) -> f32 {
    let (tt, rr) = table();
    let b = x.to_bits();
    let mut e = ((b >> 23) & 0xff) as i32 - 127;
    let mut m = f32::from_bits((b & 0x007f_ffff) | 0x3f80_0000);
    if m > std::f32::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let t = m - 1.0;
    let j = (t * 128.0 + 64.5) as usize;
    let q = (t - (j as f32 - 64.0) * (1.0 / 128.0)) * rr[j];
    e as f32 * std::f32::consts::LN_2 + (tt[j] + (q - 0.5 * q * q))
}

/// The quantile table's intervals over u in (0, 1).
pub const BINS: usize = 256;
/// The body: u in [EDGE / BINS, 1 - EDGE / BINS), interpolated; the tails computed.
pub const EDGE: usize = 8;

fn quantiles() -> &'static [f32; BINS + 1] {
    static Q: OnceLock<[f32; BINS + 1]> = OnceLock::new();
    Q.get_or_init(|| {
        let mut q = [0f32; BINS + 1];
        for (k, v) in q.iter_mut().enumerate().take(BINS - EDGE + 1).skip(EDGE) {
            *v = -ln(-ln(k as f32 * (1.0 / BINS as f32)));
        }
        q
    })
}

/// The noise -ln(-ln u) at vocabulary id `id`, u uniform in (0, 1) from the id's hash: in the body
/// the quantile table's line (within 2.5e-3), in the tails by `ln_fast`.
#[must_use]
pub fn gumbel(seed: u32, id: u32) -> f32 {
    let h = mix(seed.wrapping_add(id.wrapping_mul(PHI)));
    let k = (h >> 24) as usize;
    if (EDGE..BINS - EDGE).contains(&k) {
        let q = quantiles();
        let f = ((h >> 8) & 0xffff) as f32 * (1.0 / 65_536.0);
        return q[k] + f * (q[k + 1] - q[k]);
    }
    // (2^24 - 0.5 rounds to 2^24: capped below 1, as eta-ir's)
    let u = (((h >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0)).min(0.999_999_94);
    -ln_fast(-ln_fast(u))
}

/// A uniform in (0, 1) at vocabulary id `id`: the top 24 bits of its hash.
#[must_use]
pub fn uniform(seed: u32, id: u32) -> f32 {
    let h = mix(seed.wrapping_add(id.wrapping_mul(PHI)));
    (((h >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0)).min(0.999_999_94)
}

/// A standard normal at `id`: Box-Muller over the uniforms at 2 id and 2 id + 1.
#[must_use]
pub fn normal(seed: u32, id: u32) -> f32 {
    let u0 = uniform(seed, id.wrapping_mul(2));
    let u1 = uniform(seed, id.wrapping_mul(2).wrapping_add(1));
    (-2.0 * ln_fast(u0)).sqrt() * (std::f32::consts::TAU * u1).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The id whose hash at seed 0 is `h` (mix and the multiply by PHI are bijections).
    fn id_of(h: u32) -> u32 {
        let inv = |a: u32| {
            (0..5).fold(a, |x, _| {
                x.wrapping_mul(2u32.wrapping_sub(a.wrapping_mul(x)))
            })
        };
        let unshift = |x: u32, s: u32| (0..32 / s + 1).fold(x, |y, _| x ^ (y >> s));
        let mut x = unshift(h, 16);
        x = unshift(x.wrapping_mul(inv(0x846c_a68b)), 15);
        x = unshift(x.wrapping_mul(inv(0x7feb_352d)), 16);
        x.wrapping_mul(inv(PHI))
    }

    /// The noise is -ln(-ln u) (in f64, u its hash's) to 2.5e-3 at every hash it takes, its tails'
    /// to 2e-5.
    #[test]
    fn the_noise_is_its_quantile_at_every_u() {
        let (mut body, mut tail) = (0f64, 0f64);
        let every = (0..u32::MAX)
            .step_by(997)
            .chain(u32::MAX - 70_000..=u32::MAX)
            .chain(0..70_000);
        for h in every {
            let id = id_of(h);
            assert_eq!(mix(id.wrapping_mul(PHI)), h);
            let k = (h >> 24) as usize;
            let u = if (EDGE..BINS - EDGE).contains(&k) {
                (f64::from(h) + 0.5) / 4_294_967_296.0
            } else {
                f64::from((((h >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0)).min(0.999_999_94))
            };
            let err = (f64::from(gumbel(0, id)) + (-u.ln()).ln()).abs();
            if (EDGE..BINS - EDGE).contains(&k) {
                body = body.max(err);
            } else {
                tail = tail.max(err);
            }
        }
        assert!(body < 2.5e-3 && tail < 2e-5, "body {body} tail {tail}");
    }

    #[test]
    fn ln_is_libms_to_a_millionth() {
        let mut x = 1.0e-30f32;
        while x < 1.0e30 {
            for (got, want) in [(ln(x), x.ln()), (ln_fast(x), x.ln())] {
                assert!(
                    (got - want).abs() <= 2e-6 * want.abs().max(1.0),
                    "ln {x}: {got} vs {want}"
                );
            }
            x *= 1.0137;
        }
    }

    /// The normal's mean, variance and fourth moment are a standard normal's; the uniform's mean
    /// and variance a uniform's.
    #[test]
    fn the_normal_and_the_uniform_are_standard() {
        let n = 1_000_000u32;
        let s = seed(3, 5);
        let moments = |f: &dyn Fn(u32) -> f32| {
            let x: Vec<f64> = (0..n).map(|i| f64::from(f(i))).collect();
            let m = x.iter().sum::<f64>() / f64::from(n);
            let v = x.iter().map(|y| (y - m).powi(2)).sum::<f64>() / f64::from(n);
            let k = x.iter().map(|y| (y - m).powi(4)).sum::<f64>() / f64::from(n) / (v * v);
            (m, v, k)
        };
        let (m, v, k) = moments(&|i| normal(s, i));
        assert!(
            m.abs() < 0.005 && (v - 1.0).abs() < 0.006 && (k - 3.0).abs() < 0.03,
            "normal {m} {v} {k}"
        );
        let (m, v, _) = moments(&|i| uniform(s, i));
        assert!(
            (m - 0.5).abs() < 0.002 && (v - 1.0 / 12.0).abs() < 0.0005,
            "uniform {m} {v}"
        );
    }

    /// The noise's mean and variance are a standard Gumbel's (the Euler–Mascheroni constant,
    /// pi^2 / 6), and neighbouring ids' and passes' noise are uncorrelated.
    #[test]
    fn the_noise_is_a_standard_gumbel() {
        let n = 1_000_000u32;
        let s = seed(7, 11);
        let g: Vec<f64> = (0..n).map(|i| f64::from(gumbel(s, i))).collect();
        let mean = g.iter().sum::<f64>() / f64::from(n);
        let var = g.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / f64::from(n);
        assert!(
            (mean - std::f64::consts::EULER_GAMMA).abs() < 0.004,
            "mean {mean}"
        );
        assert!((var - 1.644_934).abs() < 0.012, "variance {var}");
        let corr = |a: &[f64], b: &[f64]| {
            let (ma, mb) = (
                a.iter().sum::<f64>() / a.len() as f64,
                b.iter().sum::<f64>() / b.len() as f64,
            );
            let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
            let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
            let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
            cov / (va * vb).sqrt()
        };
        assert!(corr(&g[..n as usize - 1], &g[1..]).abs() < 0.005, "ids");
        let next: Vec<f64> = (0..n).map(|i| f64::from(gumbel(seed(7, 12), i))).collect();
        assert!(corr(&g, &next).abs() < 0.005, "passes");
        let other: Vec<f64> = (0..n).map(|i| f64::from(gumbel(seed(8, 11), i))).collect();
        assert!(corr(&g, &other).abs() < 0.005, "keys");
    }

    /// A draw at a temperature, the largest x s + noise, follows the softmax of x s: each token's
    /// share of 400k passes within 5 standard deviations of its probability.
    #[test]
    fn a_draw_follows_the_softmax() {
        let x = [2.0f32, 1.5, 1.0, 0.0, -1.0, -3.0, 0.5, 1.2, -6.0, 3.1];
        for scale in [0.5f32, 1.0, 1.7] {
            let z: f64 = x.iter().map(|&v| f64::from(v * scale).exp()).sum();
            let n = 400_000u32;
            let mut hits = [0u32; 10];
            for pass in 0..n {
                let s = seed(0x5eed, pass);
                let best = (0..x.len())
                    .max_by(|&a, &b| {
                        let va = x[a] * scale + gumbel(s, a as u32);
                        let vb = x[b] * scale + gumbel(s, b as u32);
                        va.total_cmp(&vb)
                    })
                    .unwrap();
                hits[best] += 1;
            }
            for (i, &v) in x.iter().enumerate() {
                let p = f64::from(v * scale).exp() / z;
                let got = f64::from(hits[i]) / f64::from(n);
                let sd = (p * (1.0 - p) / f64::from(n)).sqrt();
                assert!(
                    (got - p).abs() <= 5.0 * sd + 1e-6,
                    "scale {scale} token {i}: {got} vs {p}"
                );
            }
        }
    }
}
