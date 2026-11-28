//! Out-of-band Kernel Sanitizer Graduation Gate (Poem 3.0 Phase 4).
//!
//! Before any synthesized or custom `.piepack` kernel graduates into a live
//! serving shard, it must pass the **NaN-Padded Graph Replay Gate**:
//! - Captured at `bucket = 16` rows, replayed at `live = 7, offset = 5`.
//! - Input and output padding rows (`0..offset` and `(offset + live)..bucket`)
//!   are initialized with a distinct signaling-style `NaN` bit pattern
//!   (`POISON_F32_BITS` / `POISON_BF16_BITS`).
//! - After replay:
//!   1. Every live element in `offset..(offset + live)` must match the reference
//!      within `abs_tol`.
//!   2. Every padding element outside `offset..(offset + live)` MUST retain its
//!      exact poison bit pattern (detecting OOB writes, frozen host row counts,
//!      or padding clobbers with 100% precision).

use std::fmt;

/// Default graduation geometry (`bucket = 16 -> live = 7, offset = 5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SanitizerWindow {
    pub bucket: usize,
    pub live: usize,
    pub offset: usize,
    pub width: usize,
}

impl Default for SanitizerWindow {
    fn default() -> Self {
        Self {
            bucket: 16,
            live: 7,
            offset: 5,
            width: 64,
        }
    }
}

/// Distinct NaN bit pattern used to poison f32 padding rows.
pub const POISON_F32_BITS: u32 = 0x7fc0_beef;

/// Distinct NaN bit pattern used to poison bf16 padding rows.
pub const POISON_BF16_BITS: u16 = 0x7fc5;

/// Failure reported by the out-of-band sanitizer gate.
#[derive(Debug, Clone, PartialEq)]
pub enum SanitizerFailure {
    InvalidWindow,
    LengthMismatch {
        expected: usize,
        actual: usize,
    },
    PaddingClobbered {
        row: usize,
        col: usize,
        expected_bits: u32,
        actual_bits: u32,
    },
    LiveValueDiverged {
        row: usize,
        col: usize,
        got: f32,
        want: f32,
        tol: f32,
    },
}

impl fmt::Display for SanitizerFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SanitizerFailure::InvalidWindow => f.write_str("invalid sanitizer window geometry"),
            SanitizerFailure::LengthMismatch { expected, actual } => {
                write!(f, "output length mismatch: expected {expected}, got {actual}")
            }
            SanitizerFailure::PaddingClobbered {
                row,
                col,
                expected_bits,
                actual_bits,
            } => write!(
                f,
                "padding row clobbered at ({row}, {col}): expected poison {expected_bits:#x}, \
                 got {actual_bits:#x}"
            ),
            SanitizerFailure::LiveValueDiverged {
                row,
                col,
                got,
                want,
                tol,
            } => write!(
                f,
                "live output diverged at ({row}, {col}): got {got}, want {want} (tol {tol})"
            ),
        }
    }
}

impl std::error::Error for SanitizerFailure {}

/// Builds a `bucket * width` f32 buffer poisoned with [`POISON_F32_BITS`]
/// outside `offset..(offset + live)` and populated from `live_data` inside.
pub fn poison_f32_buffer(
    win: SanitizerWindow,
    live_data: &[f32],
) -> Result<Vec<f32>, SanitizerFailure> {
    if win.offset + win.live > win.bucket || win.width == 0 {
        return Err(SanitizerFailure::InvalidWindow);
    }
    let live_len = win.live * win.width;
    if live_data.len() != live_len {
        return Err(SanitizerFailure::LengthMismatch {
            expected: live_len,
            actual: live_data.len(),
        });
    }
    let mut buf = vec![f32::from_bits(POISON_F32_BITS); win.bucket * win.width];
    let start = win.offset * win.width;
    buf[start..start + live_len].copy_from_slice(live_data);
    Ok(buf)
}

/// Verifies an f32 output buffer produced by a candidate kernel against
/// `want_live` (length `win.live * win.width`), checking both live accuracy
/// and exact bit-level preservation of [`POISON_F32_BITS`] on all padding rows.
pub fn verify_f32_output(
    win: SanitizerWindow,
    got: &[f32],
    want_live: &[f32],
    abs_tol: f32,
) -> Result<(), SanitizerFailure> {
    if win.offset + win.live > win.bucket || win.width == 0 {
        return Err(SanitizerFailure::InvalidWindow);
    }
    let total = win.bucket * win.width;
    if got.len() != total {
        return Err(SanitizerFailure::LengthMismatch {
            expected: total,
            actual: got.len(),
        });
    }
    let live_len = win.live * win.width;
    if want_live.len() != live_len {
        return Err(SanitizerFailure::LengthMismatch {
            expected: live_len,
            actual: want_live.len(),
        });
    }
    for r in 0..win.bucket {
        let is_live = r >= win.offset && r < win.offset + win.live;
        for c in 0..win.width {
            let v = got[r * win.width + c];
            if !is_live {
                if v.to_bits() != POISON_F32_BITS {
                    return Err(SanitizerFailure::PaddingClobbered {
                        row: r,
                        col: c,
                        expected_bits: POISON_F32_BITS,
                        actual_bits: v.to_bits(),
                    });
                }
            } else {
                let want = want_live[(r - win.offset) * win.width + c];
                if !v.is_finite() || (v - want).abs() > abs_tol {
                    return Err(SanitizerFailure::LiveValueDiverged {
                        row: r,
                        col: c,
                        got: v,
                        want,
                        tol: abs_tol,
                    });
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizer_accepts_clean_window_and_rejects_padding_clobber_and_nan_leak() {
        let win = SanitizerWindow {
            bucket: 16,
            live: 7,
            offset: 5,
            width: 8,
        };
        let want: Vec<f32> = (0..win.live * win.width).map(|i| i as f32 * 0.5).collect();
        let mut out = poison_f32_buffer(win, &want).unwrap();
        assert_eq!(verify_f32_output(win, &out, &want, 1e-5), Ok(()));

        // Inject a padding clobber at row 12 (first row past offset+live=12).
        out[12 * win.width] = 0.0;
        assert!(matches!(
            verify_f32_output(win, &out, &want, 1e-5),
            Err(SanitizerFailure::PaddingClobbered { row: 12, col: 0, .. })
        ));

        // Restore padding and inject a NaN leak into a live row.
        out[12 * win.width] = f32::from_bits(POISON_F32_BITS);
        out[6 * win.width + 3] = f32::NAN;
        assert!(matches!(
            verify_f32_output(win, &out, &want, 1e-5),
            Err(SanitizerFailure::LiveValueDiverged { row: 6, col: 3, .. })
        ));
    }
}
