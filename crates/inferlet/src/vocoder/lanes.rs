//! The functions a vocoder takes of every sample, over eight at once: each
//! case of them is chosen without a branch, so that a vector unit runs them.
//! They answer to within a rounding of a double.
//!
//! The method and its constants are fdlibm's (FreeBSD's msun):
//!
//! Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//!
//! Developed at SunPro, a Sun Microsystems, Inc. business.
//! Permission to use, copy, modify, and distribute this software is freely
//! granted, provided that this notice is preserved.

use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, FRAC_PI_4, PI};

/// Values taken together.
pub const LANES: usize = 8;
pub type Lanes = [f64; LANES];

/// Two to the 52nd and half of it more: added, it leaves a value's whole part
/// in the low bits.
const WHOLE: f64 = 6_755_399_441_055_744.0;

#[inline(always)]
fn each(f: impl Fn(usize) -> f64) -> Lanes {
    std::array::from_fn(f)
}

#[inline(always)]
fn pick(when: bool, a: f64, b: f64) -> f64 {
    // (both are at hand: a select, no jump)
    f64::from_bits(if when { a.to_bits() } else { b.to_bits() })
}

/// The sine and cosine of `x`, under a million turns either way.
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
#[must_use]
pub fn sin_cos(x: &Lanes) -> (Lanes, Lanes) {
    const QUARTER: [f64; 2] = [1.570_796_326_734_125_6, 6.077_100_506_506_192e-11];
    const S: [f64; 6] = [
        -1.666_666_666_666_663_2e-1,
        8.333_333_333_322_49e-3,
        -1.984_126_982_985_795e-4,
        2.755_731_370_707_006_8e-6,
        -2.505_076_025_340_686_3e-8,
        1.589_690_995_211_55e-10,
    ];
    const C: [f64; 6] = [
        4.166_666_666_666_66e-2,
        -1.388_888_888_887_411e-3,
        2.480_158_728_947_673e-5,
        -2.755_731_435_139_066_3e-7,
        2.087_572_321_298_175e-9,
        -1.135_964_755_778_819_5e-11,
    ];
    let quarters = each(|i| (x[i] * FRAC_2_PI + WHOLE) - WHOLE);
    let turned: [u64; LANES] = std::array::from_fn(|i| (quarters[i] + WHOLE).to_bits());
    let far = each(|i| x[i] - quarters[i] * QUARTER[0]);
    let near = each(|i| quarters[i] * QUARTER[1]);
    let r = each(|i| far[i] - near[i]);
    let rest = each(|i| (far[i] - r[i]) - near[i]);
    let z = each(|i| r[i] * r[i]);
    let w = each(|i| z[i] * z[i]);
    let sine = each(|i| {
        let p = S[1] + z[i] * (S[2] + z[i] * S[3]) + z[i] * w[i] * (S[4] + z[i] * S[5]);
        let v = z[i] * r[i];
        r[i] - ((z[i] * (0.5 * rest[i] - v * p) - rest[i]) - v * S[0])
    });
    let cosine = each(|i| {
        let p = z[i] * (C[0] + z[i] * (C[1] + z[i] * C[2]))
            + w[i] * w[i] * (C[3] + z[i] * (C[4] + z[i] * C[5]));
        let half = 0.5 * z[i];
        let one = 1.0 - half;
        one + (((1.0 - one) - half) + (z[i] * p - r[i] * rest[i]))
    });
    let signed = |v: f64, flip: u64| f64::from_bits(v.to_bits() ^ (flip << 63));
    let sin = each(|i| {
        let v = pick(turned[i] & 1 == 0, sine[i], cosine[i]);
        signed(v, turned[i] >> 1 & 1)
    });
    let cos = each(|i| {
        let v = pick(turned[i] & 1 == 0, cosine[i], sine[i]);
        signed(v, (turned[i] ^ turned[i] >> 1) & 1)
    });
    (sin, cos)
}

/// The natural logarithm of `x`, over 0 and no smaller than a normal number.
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
#[must_use]
pub fn ln(x: &Lanes) -> Lanes {
    const LN2: [f64; 2] = [6.931_471_803_691_238e-1, 1.908_214_929_270_587_7e-10];
    const L: [f64; 7] = [
        6.666_666_666_666_735e-1,
        3.999_999_999_940_942e-1,
        2.857_142_874_366_239e-1,
        2.222_219_843_214_978_4e-1,
        1.818_357_216_161_805e-1,
        1.531_383_769_920_937_3e-1,
        1.479_819_860_511_658_6e-1,
    ];
    const ONE: u64 = 0x3ff0_0000;
    const ROOT: u64 = 0x3fe6_a09e;
    let high: [u64; LANES] = std::array::from_fn(|i| (x[i].to_bits() >> 32) + (ONE - ROOT));
    // (a power of two under 1023 of them, so none is under 0)
    let power = each(|i| f64::from_bits((high[i] >> 20) | WHOLE.to_bits()) - WHOLE - 1023.0);
    let f = each(|i| {
        let top = (high[i] & 0xf_ffff) + ROOT;
        f64::from_bits(top << 32 | x[i].to_bits() & 0xffff_ffff) - 1.0
    });
    let half = each(|i| 0.5 * f[i] * f[i]);
    let s = each(|i| f[i] / (2.0 + f[i]));
    let z = each(|i| s[i] * s[i]);
    let w = each(|i| z[i] * z[i]);
    each(|i| {
        let even = w[i] * (L[1] + w[i] * (L[3] + w[i] * L[5]));
        let odd = z[i] * (L[0] + w[i] * (L[2] + w[i] * (L[4] + w[i] * L[6])));
        s[i] * (half[i] + (odd + even)) + power[i] * LN2[1] - half[i] + f[i] + power[i] * LN2[0]
    })
}

/// The angle of the point (`x`, `y`).
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
#[must_use]
pub fn atan2(y: &Lanes, x: &Lanes) -> Lanes {
    const HIGH: [f64; 5] = [
        4.636_476_090_008_061e-1,
        FRAC_PI_4,
        9.827_937_232_473_29e-1,
        FRAC_PI_2,
        0.0,
    ];
    const LOW: [f64; 5] = [
        2.269_877_745_296_168_7e-17,
        3.061_616_997_868_383e-17,
        1.390_331_103_123_099_8e-17,
        6.123_233_995_736_766e-17,
        0.0,
    ];
    const T: [f64; 11] = [
        3.333_333_333_333_293e-1,
        -1.999_999_999_987_648_3e-1,
        1.428_571_427_250_346_6e-1,
        -1.111_111_040_546_235_6e-1,
        9.090_887_133_436_507e-2,
        -7.691_876_205_044_83e-2,
        6.661_073_137_387_531e-2,
        -5.833_570_133_790_573e-2,
        4.976_877_994_615_932e-2,
        -3.653_157_274_421_691_6e-2,
        1.628_582_011_536_578_2e-2,
    ];
    const HALF: [f64; 2] = [PI, 1.224_646_799_147_353_2e-16];
    let t = each(|i| (y[i] / x[i]).abs());
    // (each stretch of the tangent turned back by an angle whose own it holds)
    let by = |i: usize, of: [f64; 5]| {
        let v = pick(t[i] < 0.4375, of[4], of[0]);
        let v = pick(t[i] >= 0.6875, of[1], v);
        let v = pick(t[i] >= 1.1875, of[2], v);
        pick(t[i] >= 2.4375, of[3], v)
    };
    let over = each(|i| by(i, [2.0 * t[i] - 1.0, t[i] - 1.0, t[i] - 1.5, -1.0, t[i]]));
    let under = each(|i| by(i, [2.0 + t[i], t[i] + 1.0, 1.0 + 1.5 * t[i], t[i], 1.0]));
    let a = each(|i| over[i] / under[i]);
    let z = each(|i| a[i] * a[i]);
    let w = each(|i| z[i] * z[i]);
    let angle = each(|i| {
        let odd = z[i]
            * (T[0] + w[i] * (T[2] + w[i] * (T[4] + w[i] * (T[6] + w[i] * (T[8] + w[i] * T[10])))));
        let even = w[i] * (T[1] + w[i] * (T[3] + w[i] * (T[5] + w[i] * (T[7] + w[i] * T[9]))));
        by(i, HIGH) - ((a[i] * (odd + even) - by(i, LOW)) - a[i])
    });
    each(|i| {
        let back = HALF[0] - (angle[i] - HALF[1]);
        let v = pick(x[i].is_sign_negative(), back, angle[i]);
        // (no tangent of a point on an axis)
        let v = pick(x[i] == 0.0, FRAC_PI_2, v);
        let flat = pick(x[i].is_sign_negative(), PI, 0.0);
        let v = pick(y[i] == 0.0, flat, v);
        v.copysign(y[i])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Within a rounding of a double.
    #[test]
    fn they_answer_as_the_platform_does() {
        let near = |a: f64, b: f64| {
            let apart = (a.to_bits() as i64).abs_diff(b.to_bits() as i64);
            assert!(apart <= 1 || (a - b).abs() < 1e-16, "{a:e} for {b:e}");
        };
        let mut seed = 1u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..4000 {
            let turns = each(|_| 0.0).map(|_| (draw() - 0.2) * 80_000.0);
            let (sin, cos) = sin_cos(&turns);
            let small = turns.map(|t: f64| (t * 0.37).sin().abs().max(1e-300));
            let logs = ln(&small);
            let other = turns.map(|t: f64| (t * 1.7).cos());
            let angles = atan2(&sin, &other);
            for i in 0..LANES {
                near(sin[i], turns[i].sin());
                near(cos[i], turns[i].cos());
                near(logs[i], small[i].ln());
                near(angles[i], sin[i].atan2(other[i]));
            }
        }
        let zeros: Lanes = [0.0, -0.0, 0.0, -0.0, 1.0, -1.0, 0.0, 2.0];
        let ones: Lanes = [1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, -0.0];
        let want: Lanes = std::array::from_fn(|i| zeros[i].atan2(ones[i]));
        assert_eq!(atan2(&zeros, &ones), want);
    }
}
