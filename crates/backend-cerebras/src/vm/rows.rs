//! The head's whole-row ops as its control PEs split them ([`exec::Wide`]): each row of `vr`
//! vocabulary ids sums or counts its own lanes, and the rows' words add down the control column
//! (the root multicasts the sum back). A sum is the rows' sums in row order. A rank or nucleus
//! cut is a radix select: two passes of [`DIGIT`] bits down the lanes' 16-bit order key, each a
//! 256-word histogram (counts, or masses) the rows add; the cut keeps its boundary value's ties whole. The root reads each histogram and multicasts the digit it picks.

use super::exec::{self, Wide};

/// A pass's digit (a histogram of `1 << DIGIT` words: 256, as Fork 3's radix select ran on the
/// wafer; a 32-step bisection hung there).
pub const DIGIT: u32 = 8;

/// The head's rows: `vr` ids each, over a row `width` wide (any other width is no row of the
/// head's: [`exec::Whole`]'s answer); `wafer`: the wafer's Gumbel noise ([`super::noise`]), else
/// eta-ir's.
pub struct Rows {
    pub vr: usize,
    pub width: usize,
    pub wafer: bool,
}

/// `x`'s place in descending order as an unsigned key (NaN: none).
fn key(x: f32) -> Option<u32> {
    let b = x.to_bits();
    (!x.is_nan()).then_some(if b >> 31 == 1 { !b } else { b | 1 << 31 })
}

/// A 16-bit key's bin in the one-pass cut ([`Rows::mass_nonneg`], `vm_exec.csl` select16's one pass): its
/// exponent and top three mantissa bits, `(k >> 4) & 0x7ff`, less 783, held to 0..=255
/// (exponents 98..=128 at 1..=248), halved: 128 bins 2^(1/4) apart.
fn bin7(k: u32) -> usize {
    (((k >> 4) & 0x7ff) as i32 - 783).clamp(0, 255) as usize >> 1
}

/// The 16 bits a cut orders by: a bf16's whole key, an f32's at a bf16's grain (its lanes within
/// one bf16 step tie, and a cut keeps ties whole).
fn key16(x: f32) -> Option<u32> {
    key(x).map(|k| k >> 16)
}

/// The digit `d` of `k` under `prefix` (its top `shift + w` bits past `bits`), else none.
fn digit(k: u32, bits: u32, prefix: u32, done: u32, w: u32) -> Option<usize> {
    let rest = bits - done;
    let top = if done == 0 { 0 } else { k >> rest };
    (top == prefix).then(|| ((k >> (rest - w)) & ((1 << w) - 1)) as usize)
}

/// A row's sum as its control PE halves it (vm_exec.csl op_red): the upper half added onto the
/// lower, again, down to one lane.
fn half_sum(r: &[f32]) -> f32 {
    let mut v = r.to_vec();
    let mut n = v.len();
    while n > 1 {
        let h = n / 2;
        for i in 0..h {
            v[i] += v[n - h + i];
        }
        n -= h;
    }
    v.first().copied().unwrap_or(0.0)
}

/// A 256-digit histogram's pick from the top as its control PE scans it (vm_exec.csl select16):
/// by fours, a four's sum ((h[d] + h[d-1]) + h[d-2]) + h[d-3] tested over `above`; the first
/// reaching `need` by its digits from d down to d - 2, none of them reaching it: d - 3. None where
/// no four reaches it.
fn by_fours(h: &[f32], need: f32, above: &mut f32) -> Option<usize> {
    for top in (3..h.len()).rev().step_by(4) {
        let s4 = ((h[top] + h[top - 1]) + h[top - 2]) + h[top - 3];
        if *above + s4 >= need {
            for d in (top - 2..=top).rev() {
                if *above + h[d] >= need {
                    return Some(d);
                }
                *above += h[d];
            }
            return Some(top - 3);
        }
        *above += s4;
    }
    None
}

impl Rows {
    fn rows<'a>(&self, row: &'a [f32]) -> impl Iterator<Item = (usize, &'a [f32])> {
        row.chunks(self.vr)
            .enumerate()
            .map(|(r, c)| (r * self.vr, c))
    }

    /// The rows' histogram of `pass`: per digit under `prefix` of each lane's `bits`-bit
    /// `k(i, x)`, the sum of `w(x)`, each row's own added in row order.
    fn hist(
        &self,
        row: &[f32],
        k: &dyn Fn(usize, f32) -> Option<u32>,
        w: &dyn Fn(f32) -> f32,
        (bits, prefix, done, width): (u32, u32, u32, u32),
    ) -> Vec<f32> {
        let mut total = vec![0.0f32; 1 << width];
        for (base, r) in self.rows(row) {
            let mut own = vec![0.0f32; 1 << width];
            for (i, &x) in r.iter().enumerate() {
                if let Some(d) = k(base + i, x).and_then(|k| digit(k, bits, prefix, done, width)) {
                    own[d] += w(x);
                }
            }
            total.iter_mut().zip(&own).for_each(|(t, o)| *t += o);
        }
        total
    }

    /// The radix select down `bits`-bit keys from the top: the key at which the histograms'
    /// running total (from the largest digit down) first reaches `need`, and the total above it.
    /// None where all of them don't reach it.
    fn select(
        &self,
        row: &[f32],
        bits: u32,
        k: &dyn Fn(usize, f32) -> Option<u32>,
        w: &dyn Fn(f32) -> f32,
        need: f32,
        descending: bool,
    ) -> Option<(u32, f32)> {
        let (mut prefix, mut done, mut above) = (0u32, 0u32, 0.0f32);
        while done < bits {
            let width = DIGIT.min(bits - done);
            let h = self.hist(row, k, w, (bits, prefix, done, width));
            let order: Vec<usize> = if descending {
                (0..h.len()).rev().collect()
            } else {
                (0..h.len()).collect()
            };
            let d = if descending && h.len() == 256 {
                by_fours(&h, need, &mut above)?
            } else {
                order.into_iter().find(|&d| {
                    if above + h[d] >= need {
                        true
                    } else {
                        above += h[d];
                        false
                    }
                })?
            };
            prefix = (prefix << width) | d as u32;
            done += width;
        }
        Some((prefix, above))
    }
}

impl Wide for Rows {
    fn rng(&self, keyed: Option<(u32, u32)>, stream: u32, n: usize, kind: u8) -> Vec<f32> {
        if !self.wafer {
            return exec::Whole.rng(keyed, stream, n, kind);
        }
        let (key, counter) = keyed.unwrap_or((0, stream));
        let seed = super::noise::seed(key, counter);
        (0..n as u32)
            .map(|i| match kind {
                super::isa::rng::UNIFORM => super::noise::uniform(seed, i),
                super::isa::rng::GUMBEL => super::noise::gumbel(seed, i),
                _ => super::noise::normal(seed, i),
            })
            .collect()
    }
    fn noise(&self, key: u32, counter: u32, n: usize) -> Vec<f32> {
        if !self.wafer {
            return exec::Whole.noise(key, counter, n);
        }
        let seed = super::noise::seed(key, counter);
        (0..n as u32)
            .map(|i| super::noise::gumbel(seed, i))
            .collect()
    }
    fn sum(&self, row: &[f32]) -> f32 {
        if row.len() != self.width {
            return exec::Whole.sum(row);
        }
        self.rows(row)
            .map(|(_, r)| half_sum(r))
            .fold(0.0, |a, s| a + s)
    }

    fn rank(&self, row: &[f32], k: usize) -> Vec<bool> {
        if row.len() != self.width {
            return exec::Whole.rank(row, k);
        }
        let mut keep = vec![false; row.len()];
        if k == 0 {
            return keep;
        }
        let kf = |_: usize, x: f32| key16(x);
        let t = self
            .select(row, 16, &kf, &|_| 1.0, k as f32, true)
            .map_or(0, |(t, _)| t);
        for (i, &x) in row.iter().enumerate() {
            keep[i] = key16(x).is_some_and(|kx| kx >= t);
        }
        keep
    }

    /// The wafer's one-pass cut (`vm_exec.csl` select16, PIV_APPROX): each lane's 16-bit key coarsened to
    /// its exponent and top three mantissa bits ([`bin8`]), the rows' histogram of the lanes'
    /// values by bin, the bin where the running total from the top reaches the mass kept whole.
    fn mass_nonneg(&self, row: &[f32], p: f32, rel: bool) -> Vec<bool> {
        if row.len() != self.width {
            return exec::Whole.mass_nonneg(row, p, rel);
        }
        if p.is_nan() {
            return vec![false; row.len()];
        }
        let need = if rel { p * self.sum(row) } else { p };
        let mut h = vec![0.0f32; 128];
        for (_, r) in self.rows(row) {
            let mut own = vec![0.0f32; 128];
            for &x in r {
                if let Some(k) = key16(x) {
                    own[bin7(k)] += x;
                }
            }
            h.iter_mut().zip(&own).for_each(|(t, o)| *t += o);
        }
        let mut above = 0.0f32;
        let Some(d) = by_fours(&h, need, &mut above) else {
            return row.iter().map(|x| !x.is_nan()).collect();
        };
        row.iter()
            .map(|&x| key16(x).is_some_and(|k| bin7(k) >= d))
            .collect()
    }

    fn mass(&self, row: &[f32], p: f32) -> Vec<bool> {
        if row.len() != self.width {
            return exec::Whole.mass(row, p);
        }
        let n = row.len();
        if p.is_nan() {
            return vec![false; n];
        }
        let kf = |_: usize, x: f32| key16(x);
        // the boundary lane's value (none: all of them don't reach p: every lane kept)
        let Some((t, _)) = self.select(row, 16, &kf, &|x| x, p, true) else {
            return row.iter().map(|x| !x.is_nan()).collect();
        };
        // the boundary value's ties kept whole, as a rank cut keeps them (a cut at the key's
        // granularity: no tie count, no id passes)
        row.iter()
            .map(|&x| key16(x).is_some_and(|k| k >= t))
            .collect()
    }
}

#[cfg(test)]
mod approx {
    use super::*;

    /// The one-pass cut keeps the exact cut's lanes (at the key's grain) and, past them, only
    /// lanes of the boundary's bin.
    #[test]
    fn the_one_pass_nucleus_holds_the_exact_one_and_its_bin_alone() {
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32
        };
        let (vr, rows) = (112usize, 40usize);
        let rows_ = Rows {
            vr,
            width: vr * rows,
            wafer: true,
        };
        let mut extra = 0usize;
        for case in 0..200 {
            let temp = 0.2 + 3.0 * next();
            let x: Vec<f32> = (0..vr * rows).map(|_| 8.0 * next()).collect();
            let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = x.iter().map(|&v| ((v - m) / temp).exp()).collect();
            let p = 0.05 + 0.9 * next();
            let exact = rows_.mass(&e, p * rows_.sum(&e));
            let got = rows_.mass_nonneg(&e, p, true);
            let low = e
                .iter()
                .zip(&exact)
                .filter(|(_, k)| **k)
                .map(|(v, _)| key16(*v).unwrap())
                .min()
                .unwrap();
            for (i, (&g, &x)) in got.iter().zip(&exact).enumerate() {
                assert!(g || !x, "case {case}: lane {i} of the exact cut dropped");
                if g && !x {
                    extra += 1;
                    let k = key16(e[i]).unwrap();
                    assert_eq!(
                        bin7(k),
                        bin7(low),
                        "case {case}: lane {i} past the boundary's bin"
                    );
                }
            }
        }
        eprintln!("lanes kept past the exact cut: {extra}");
    }
}
