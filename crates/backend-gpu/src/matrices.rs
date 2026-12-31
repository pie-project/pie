//! Whether a device's cooperative matrices multiply as exactly as the kernels
//! that take them need: asked of the device itself, by the dense product's own
//! tile at a product whose exact answers the host knows ([`asked`]). How the
//! unit rounds as it sums is the implementation's to choose, so a driver that
//! lists a type of matrices has not said it.

use std::sync::LazyLock;

use crate::backend::{Buffer as _, Context as _, Frame as _};
use crate::handles::Handles;
use crate::kernels_slang::linear::gemm::{self, Tactic};
use crate::kernels_slang::ssm::RowSpan;
use crate::kernels_slang::{Tensor, Tier};
use crate::serve::Serve;
use poem_ir::Dtype;

const ROWS: usize = 32;
const COLUMNS: usize = 32;
/// The terms of a sum: enough that a cut at each of them shows.
const TERMS: usize = 4096;

/// The most a kind of row's rms error may be, in rms errors of the exact
/// answers rounded once: at 1.5 the unit adds no more error than the rounding
/// itself (the two add as squares). Two generations of a discrete GPU stand at
/// 1.25 where sums of three times the terms cancel in halves, and at 1.00 in
/// bf16.
const MOST: f64 = 1.5;

/// The most the unit's errors may lean to one side past that rounding's own,
/// in its rms. A lean grows with the terms, and an attention sums twice
/// [`TERMS`] keys in one piece: there it is half a rounding at most.
const LEAN: f64 = 0.25;

/// The kinds of row asked, each with the rows it ends before.
const KINDS: [(&str, usize); 5] = [
    ("terms of one sign", 8),
    ("sums that cancel to a hundredth", 16),
    ("a few large columns", 24),
    ("values far below a half's", 28),
    ("values past a half's", ROWS),
];

/// A product asked of the unit, its operands as bf16, and its exact answers.
pub struct Product {
    act: Vec<u8>,
    weight: Vec<u8>,
    pub exact: Vec<f64>,
}

/// What `tier`'s matrices are asked. The values outside a half's range are
/// asked of bf16 alone: a tile of halves is ordinary noise there, as it holds
/// none of them by design.
#[must_use]
pub fn product(tier: Tier) -> &'static Product {
    static HALVES: LazyLock<Product> = LazyLock::new(|| lay(false));
    static BF16: LazyLock<Product> = LazyLock::new(|| lay(true));
    if tier == Tier::Bf16Matrix {
        &BF16
    } else {
        &HALVES
    }
}

fn lay(past_a_half: bool) -> Product {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    // (in [-2, 2))
    let mut noise = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f64 / f64::from(1 << 22) - 2.0
    };
    // Above zero, so an activation of one sign makes terms of one; its second
    // half its first, for the sums that cancel.
    let mut weight = Vec::with_capacity(COLUMNS * TERMS);
    for _ in 0..COLUMNS {
        let half: Vec<f64> = (0..TERMS / 2)
            .map(|_| nearest(1.0 + 0.25 * noise()))
            .collect();
        weight.extend_from_slice(&half);
        weight.extend_from_slice(&half);
    }
    let mut act = Vec::with_capacity(ROWS * TERMS);
    for row in 0..ROWS {
        let kind = KINDS
            .iter()
            .position(|&(_, end)| row < end)
            .unwrap_or_default();
        let mut terms: Vec<f64> = (0..TERMS).map(|_| noise()).collect();
        match kind {
            0 => terms.iter_mut().for_each(|v| *v = 1.0 + 0.25 * *v),
            1 => {
                let (first, second) = terms.split_at_mut(TERMS / 2);
                for (a, b) in first.iter().zip(second) {
                    *b = 0.01 * *b - a;
                }
            }
            2 => {
                for (at, times) in [(11, 50.0), (1_000, -150.0), (2_600, 280.0), (4_000, 500.0)] {
                    terms[at] = times * (1.0 + 0.05 * terms[at]);
                }
            }
            3 if past_a_half => terms.iter_mut().for_each(|v| *v *= 2f64.powi(-30)),
            4 if past_a_half => terms.iter_mut().for_each(|v| *v *= 2f64.powi(17)),
            _ => {}
        }
        act.extend(terms.into_iter().map(nearest));
    }
    let exact = act
        .chunks(TERMS)
        .flat_map(|a| {
            weight
                .chunks(TERMS)
                .map(move |w| a.iter().zip(w).map(|(a, w)| a * w).sum())
        })
        .collect();
    Product {
        act: stored(&act),
        weight: stored(&weight),
        exact,
    }
}

/// `values`, each a bf16's, as a device reads them.
fn stored(values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| (((v as f32).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// The step between bf16 values of `v`'s size.
fn step(v: f64) -> f64 {
    let exponent = (v.to_bits() >> 52) & 0x7ff;
    f64::from_bits(exponent.saturating_sub(7) << 52)
}

/// The bf16 value nearest `v`, ties to even.
fn nearest(v: f64) -> f64 {
    if v == 0.0 {
        return v;
    }
    let step = step(v);
    (v / step).round_ties_even() * step
}

/// `exact` as a unit answers that cuts off toward zero where it should round:
/// a test's device whose matrices are refused.
#[must_use]
pub fn cut_off(exact: &[f64]) -> Vec<f64> {
    exact
        .iter()
        .map(|&v| (v / step(v)).trunc() * step(v))
        .collect()
}

/// `tier`'s tile fired at [`product`]: its answers.
pub fn asked<B: Serve>(device: &B::Context, tier: Tier) -> crate::error::Result<Vec<f64>> {
    let Product { act, weight, .. } = product(tier);
    let handles = Handles::<B>::new();
    let lay = |rows: usize, width: usize, fill: Option<&[u8]>| {
        let bytes = 2 * rows * width;
        let mut buf = B::Buffer::zeroed(device, bytes as u64, crate::books::owners::TUNING)?;
        if let Some(fill) = fill {
            buf.write(0, fill)?;
        }
        let handle = handles.bind(&buf, 0, buf.bytes())?;
        let tensor = Tensor::new(handle, rows as u32, width as u32, Dtype::Bf16);
        Ok::<_, crate::error::Fault>((buf, tensor))
    };
    let (_act, act) = lay(ROWS, TERMS, Some(act))?;
    let (_weight, weight) = lay(COLUMNS, TERMS, Some(weight))?;
    let (landed, out) = lay(ROWS, COLUMNS, None)?;
    let tactic = Tactic {
        tier,
        vector: 0,
        wide: false,
    };
    let pipelines = B::Pipelines::default();
    let frame = device.frame()?;
    {
        let sink = B::sink(device, &frame, &pipelines, &handles);
        gemm::matmul(&sink, tactic, act, weight, out, RowSpan::whole(act)).map_err(|e| {
            crate::error::Fault::Device {
                call: "the check of the device's matrices",
                why: e.to_string(),
            }
        })?;
    }
    frame.commit()?;
    let mut bytes = vec![0; 2 * ROWS * COLUMNS];
    landed.read(0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&v| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(v)) << 16)))
        .collect())
}

/// The worst figures of the kinds of row asked, in rms errors of the exact
/// answers rounded once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Figures {
    pub rms: f64,
    pub lean: f64,
}

impl std::fmt::Display for Figures {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "an rms error of at most {:.3} and a lean of at most {:.3} of one rounding's",
            self.rms, self.lean
        )
    }
}

/// `answers` against the `exact` ones: their worst figures, or the first
/// that refuses the unit, named.
pub fn judged(answers: &[f64], exact: &[f64]) -> Result<Figures, String> {
    let mut worst = Figures {
        rms: 0.0,
        lean: 0.0,
    };
    let mut start = 0;
    for (kind, end) in KINDS {
        let of = start * COLUMNS..end * COLUMNS;
        start = end;
        let (mut own, mut once, mut signed, mut outward) = (0.0, 0.0, 0.0, 0.0);
        for (&answer, &exact) in answers[of.clone()].iter().zip(&exact[of.clone()]) {
            let rounded = nearest(exact);
            own += (answer - exact).powi(2);
            once += (rounded - exact).powi(2);
            signed += answer - rounded;
            outward += (answer - rounded) * exact.signum();
        }
        let count = of.len() as f64;
        let rounding = (once / count).sqrt();
        let rms = (own / count).sqrt() / rounding;
        let lean = signed.abs().max(outward.abs()) / count / rounding;
        // (an answer that is no number is within neither)
        if !matches!(rms.partial_cmp(&MOST), Some(o) if o.is_le()) {
            return Err(format!(
                "{kind}: an rms error of {rms:.3} of one rounding's, past {MOST}"
            ));
        }
        if lean > LEAN {
            return Err(format!(
                "{kind}: a lean of {lean:.3} of one rounding's rms error, past {LEAN}"
            ));
        }
        worst.rms = worst.rms.max(rms);
        worst.lean = worst.lean.max(lean);
    }
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Answers rounded once pass at one rounding; ones cut off toward zero,
    /// and a lone answer that is no number, are refused.
    #[test]
    fn a_unit_that_cuts_off_is_refused() {
        for tier in [Tier::Coopmat, Tier::Bf16Matrix] {
            let exact = &product(tier).exact;
            let mut answers: Vec<f64> = exact.iter().map(|&v| nearest(v)).collect();
            assert_eq!(
                judged(&answers, exact),
                Ok(Figures {
                    rms: 1.0,
                    lean: 0.0
                })
            );
            answers[700] = f64::NAN;
            assert!(judged(&answers, exact).is_err());
            assert!(judged(&cut_off(exact), exact).is_err());
        }
    }
}
