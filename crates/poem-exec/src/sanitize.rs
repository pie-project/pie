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

/// Distinct NaN bit pattern used to poison f32 padding rows and guard zones.
pub const POISON_F32_BITS: u32 = 0x7fc0_beef;

/// Distinct NaN bit pattern used to poison bf16 padding rows.
pub const POISON_BF16_BITS: u16 = 0x7fc5;

/// Pre- and post-buffer NaN guard zone size in bytes (4 KiB each side).
pub const GUARD_ZONE_BYTES: usize = 4096;

/// Pre- and post-buffer NaN guard zone size in `f32` elements (1024 each side).
pub const GUARD_ZONE_F32S: usize = GUARD_ZONE_BYTES / core::mem::size_of::<f32>();

/// Canonical 3-replay (+ empty-live) canary window sequence `(offset, live)`
/// over `bucket = 16` detecting frozen host row counts, offset drift, and
/// trailing-row padding clobbers.
pub const CANARY_REPLAY_SEQUENCE: [(usize, usize); 4] = [(2, 5), (4, 9), (3, 5), (0, 0)];

/// Per-dtype `(atol, rtol)` verification tolerances for the sanitizer gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SanitizerTolerance {
    pub atol: f32,
    pub rtol: f32,
}

impl SanitizerTolerance {
    #[must_use]
    pub const fn for_dtype(dtype: poem_ir::Dtype) -> Self {
        match dtype {
            poem_ir::Dtype::F32 => Self {
                atol: 1e-5,
                rtol: 1e-4,
            },
            poem_ir::Dtype::F16 => Self {
                atol: 5e-3,
                rtol: 5e-3,
            },
            poem_ir::Dtype::Bf16 => Self {
                atol: 1.5e-2,
                rtol: 1.5e-2,
            },
            poem_ir::Dtype::E4m3 | poem_ir::Dtype::E5m2 => Self {
                atol: 5e-2,
                rtol: 5e-2,
            },
            _ => Self {
                atol: 1e-2,
                rtol: 1e-2,
            },
        }
    }

    #[must_use]
    pub fn accepts(self, got: f32, want: f32) -> bool {
        got.is_finite() && (got - want).abs() <= self.atol + self.rtol * want.abs()
    }
}

/// Failure reported by the out-of-band sanitizer gate.
#[derive(Debug, Clone, PartialEq)]
pub enum SanitizerFailure {
    InvalidWindow,
    LengthMismatch {
        expected: usize,
        actual: usize,
    },
    GuardZoneClobbered {
        side: &'static str,
        index: usize,
        expected_bits: u32,
        actual_bits: u32,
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
    ReplayFailed {
        replay_index: usize,
        offset: usize,
        live: usize,
        cause: Box<SanitizerFailure>,
    },
}

impl fmt::Display for SanitizerFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SanitizerFailure::InvalidWindow => f.write_str("invalid sanitizer window geometry"),
            SanitizerFailure::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "output length mismatch: expected {expected}, got {actual}"
                )
            }
            SanitizerFailure::GuardZoneClobbered {
                side,
                index,
                expected_bits,
                actual_bits,
            } => write!(
                f,
                "{side} 4 KiB NaN guard zone clobbered at f32[{index}]: expected {expected_bits:#x}, \
                 got {actual_bits:#x}"
            ),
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
            SanitizerFailure::ReplayFailed {
                replay_index,
                offset,
                live,
                cause,
            } => write!(
                f,
                "canary replay #{replay_index} (offset={offset}, live={live}) failed: {cause}"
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

/// Builds a `[4 KiB pre-guard | bucket * width payload | 4 KiB post-guard]`
/// buffer poisoned with [`POISON_F32_BITS`] everywhere outside `offset..(offset + live)`.
pub fn poison_guarded_f32_buffer(
    win: SanitizerWindow,
    live_data: &[f32],
) -> Result<Vec<f32>, SanitizerFailure> {
    let payload = poison_f32_buffer(win, live_data)?;
    let mut full = vec![f32::from_bits(POISON_F32_BITS); GUARD_ZONE_F32S * 2 + payload.len()];
    full[GUARD_ZONE_F32S..GUARD_ZONE_F32S + payload.len()].copy_from_slice(&payload);
    Ok(full)
}

/// Verifies a guarded buffer (`[4 KiB pre-guard | bucket * width | 4 KiB post-guard]`)
/// with per-dtype `(atol, rtol)` tolerances and exact NaN poison bit checks on
/// both 4 KiB guard zones and all padding rows.
pub fn verify_guarded_f32_output(
    win: SanitizerWindow,
    got_guarded: &[f32],
    want_live: &[f32],
    tol: SanitizerTolerance,
) -> Result<(), SanitizerFailure> {
    if win.offset + win.live > win.bucket || win.width == 0 {
        return Err(SanitizerFailure::InvalidWindow);
    }
    let payload_len = win.bucket * win.width;
    let expected_total = GUARD_ZONE_F32S * 2 + payload_len;
    if got_guarded.len() != expected_total {
        return Err(SanitizerFailure::LengthMismatch {
            expected: expected_total,
            actual: got_guarded.len(),
        });
    }
    for (i, &v) in got_guarded[..GUARD_ZONE_F32S].iter().enumerate() {
        if v.to_bits() != POISON_F32_BITS {
            return Err(SanitizerFailure::GuardZoneClobbered {
                side: "pre",
                index: i,
                expected_bits: POISON_F32_BITS,
                actual_bits: v.to_bits(),
            });
        }
    }
    let post_start = GUARD_ZONE_F32S + payload_len;
    for (i, &v) in got_guarded[post_start..].iter().enumerate() {
        if v.to_bits() != POISON_F32_BITS {
            return Err(SanitizerFailure::GuardZoneClobbered {
                side: "post",
                index: i,
                expected_bits: POISON_F32_BITS,
                actual_bits: v.to_bits(),
            });
        }
    }
    let payload = &got_guarded[GUARD_ZONE_F32S..post_start];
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
            let v = payload[r * win.width + c];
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
                if !tol.accepts(v, want) {
                    return Err(SanitizerFailure::LiveValueDiverged {
                        row: r,
                        col: c,
                        got: v,
                        want,
                        tol: tol.atol + tol.rtol * want.abs(),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Runs the canonical 3-replay (+ empty-live `(0, 0)`) canary sequence
/// `(2, 5) -> (4, 9) -> (3, 5) -> (0, 0)` on `bucket = 16`, executing `run_candidate`
/// against fresh 4 KiB NaN-guarded input/output buffers on each replay and comparing
/// against `reference_live`.
pub fn run_3_replay_canary<F, R>(
    width: usize,
    tol: SanitizerTolerance,
    mut run_candidate: F,
    mut reference_live: R,
) -> Result<(), SanitizerFailure>
where
    F: FnMut(SanitizerWindow, &[f32], &mut [f32]),
    R: FnMut(SanitizerWindow, &[f32]) -> Vec<f32>,
{
    let bucket = 16usize;
    for (replay_index, &(offset, live)) in CANARY_REPLAY_SEQUENCE.iter().enumerate() {
        let win = SanitizerWindow {
            bucket,
            live,
            offset,
            width,
        };
        let live_in: Vec<f32> = (0..live * width)
            .map(|i| (((i + replay_index * 17) % 31) as f32 - 15.0) * 0.125)
            .collect();
        let want = reference_live(win, &live_in);
        let in_guarded = poison_guarded_f32_buffer(win, &live_in)?;
        let mut out_guarded = vec![f32::from_bits(POISON_F32_BITS); in_guarded.len()];
        let payload_end = GUARD_ZONE_F32S + bucket * width;
        run_candidate(
            win,
            &in_guarded[GUARD_ZONE_F32S..payload_end],
            &mut out_guarded[GUARD_ZONE_F32S..payload_end],
        );
        verify_guarded_f32_output(win, &out_guarded, &want, tol).map_err(|cause| {
            SanitizerFailure::ReplayFailed {
                replay_index,
                offset,
                live,
                cause: Box::new(cause),
            }
        })?;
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
            Err(SanitizerFailure::PaddingClobbered {
                row: 12,
                col: 0,
                ..
            })
        ));

        // Restore padding and inject a NaN leak into a live row.
        out[12 * win.width] = f32::from_bits(POISON_F32_BITS);
        out[6 * win.width + 3] = f32::NAN;
        assert!(matches!(
            verify_f32_output(win, &out, &want, 1e-5),
            Err(SanitizerFailure::LiveValueDiverged { row: 6, col: 3, .. })
        ));
    }

    #[test]
    fn three_replay_canary_catches_frozen_row_count_and_guard_zone_clobbers() {
        let tol = SanitizerTolerance::for_dtype(poem_ir::Dtype::F32);
        // Clean kernel respecting `(win.offset, win.live)` passes all 4 replays including `(0, 0)`.
        let ok = run_3_replay_canary(
            8,
            tol,
            |win, inp, out| {
                let start = win.offset * win.width;
                let end = (win.offset + win.live) * win.width;
                for i in start..end {
                    out[i] = inp[i] * 2.0 + 1.0;
                }
            },
            |_win, live_in| live_in.iter().map(|&x| x * 2.0 + 1.0).collect(),
        );
        assert_eq!(ok, Ok(()));

        // Buggy kernel that freezes `live = 5` from replay #0 fails on replay #1 `(4, 9)` or #3 `(0, 0)`!
        let buggy = run_3_replay_canary(
            8,
            tol,
            |win, inp, out| {
                let frozen_live = 5usize;
                let start = win.offset * win.width;
                let end = (win.offset + frozen_live).min(win.bucket) * win.width;
                for i in start..end {
                    out[i] = inp[i] * 2.0 + 1.0;
                }
            },
            |_win, live_in| live_in.iter().map(|&x| x * 2.0 + 1.0).collect(),
        );
        assert!(matches!(
            buggy,
            Err(SanitizerFailure::ReplayFailed {
                replay_index: 1,
                ..
            })
        ));

        // Verify 4 KiB guard-zone clobber detection directly.
        let win = SanitizerWindow {
            bucket: 16,
            live: 4,
            offset: 2,
            width: 8,
        };
        let want = vec![1.0f32; 4 * 8];
        let mut buf = poison_guarded_f32_buffer(win, &want).unwrap();
        assert_eq!(verify_guarded_f32_output(win, &buf, &want, tol), Ok(()));
        buf[GUARD_ZONE_F32S - 1] = 0.0; // clobber last f32 of pre-guard zone!
        assert!(matches!(
            verify_guarded_f32_output(win, &buf, &want, tol),
            Err(SanitizerFailure::GuardZoneClobbered { side: "pre", .. })
        ));
    }
}
