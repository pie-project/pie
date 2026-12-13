//! Calibrated teacher-forced logits tolerance bounds for tensor-parallel (`TP`) gates.
//!
//! BF16 models with dozens of transformer layers exhibit a finite, hardware-dependent
//! floating-point sensitivity floor even at `T = 1` when two semantically equivalent
//! kernel schedules sum FP32 reductions in different orders (for example,
//! `kernel.elemwise.rows_vec` on CUDA, batch-vs-hipBLASLt dense matmul on ROCm, or
//! MPP-vs-tile dense matmul on Metal).
//!
//! Every TP logits gate shares this module to calibrate its upper bound from a benign
//! `T = 1` perturbation measured on the same device:
//!
//! - `mean_bound = (base_mean * TP_BASELINE_MULTIPLIER).max(TP_MEAN_REL_RMSE_FLOOR)`
//! - `max_bound  = (base_max  * TP_BASELINE_MULTIPLIER).max(TP_MAX_REL_RMSE_FLOOR)`
//!
//! When no benign perturbation baseline is available or when the measured noise floor is
//! small, the fixed lower floor `(0.020, 0.035)` applies unchanged.

/// Fixed lower floor for mean per-step relative RMSE across teacher-forced steps.
pub const TP_MEAN_REL_RMSE_FLOOR: f64 = 2.0e-2;
/// Fixed lower floor for max per-step relative RMSE across teacher-forced steps.
pub const TP_MAX_REL_RMSE_FLOOR: f64 = 3.5e-2;
/// Multiplier applied to a same-device benign `T = 1` perturbation baseline.
pub const TP_BASELINE_MULTIPLIER: f64 = 1.5;

/// Measured `(mean, max)` per-step relative RMSE across teacher-forced steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelRmseStats {
    pub mean: f64,
    pub max: f64,
}

/// Calibrated `(mean, max)` relative RMSE bounds for a TP logits gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TpLogitsBounds {
    pub mean: f64,
    pub max: f64,
    pub baseline: Option<RelRmseStats>,
}

/// Relative RMS error `||a - b||_2 / ||a||_2` between two logit vectors.
#[must_use]
pub fn rel_rmse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "logits vocab length mismatch");
    let (mut diff_sq, mut ref_sq) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        diff_sq += d * d;
        ref_sq += f64::from(x) * f64::from(x);
    }
    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

/// Argmax token index of a logit vector.
#[must_use]
pub fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| u32::try_from(i).unwrap_or(u32::MAX))
}

/// Computes `(mean, max)` per-step relative RMSE between two equal-length sequences
/// of full-vocabulary logit vectors.
#[must_use]
pub fn rel_rmse_stats(reference: &[Vec<f32>], candidate: &[Vec<f32>]) -> RelRmseStats {
    assert_eq!(
        reference.len(),
        candidate.len(),
        "teacher-forced step count mismatch"
    );
    assert!(!reference.is_empty(), "teacher-forced step list is empty");
    let mut sum = 0.0f64;
    let mut max = 0.0f64;
    for (r, c) in reference.iter().zip(candidate.iter()) {
        let e = rel_rmse(r, c);
        sum += e;
        max = max.max(e);
    }
    RelRmseStats {
        mean: sum / reference.len() as f64,
        max,
    }
}

/// Computes calibrated TP logits bounds: `max(1.5 * baseline, fixed_floor)`.
#[must_use]
pub fn calibrated_tp_bounds(baseline: Option<RelRmseStats>) -> TpLogitsBounds {
    let (mean, max) = match baseline {
        Some(b) => {
            assert!(
                b.mean.is_finite() && b.mean >= 0.0 && b.max.is_finite() && b.max >= 0.0,
                "invalid TP baseline stats: {b:?}"
            );
            (
                (b.mean * TP_BASELINE_MULTIPLIER).max(TP_MEAN_REL_RMSE_FLOOR),
                (b.max * TP_BASELINE_MULTIPLIER).max(TP_MAX_REL_RMSE_FLOOR),
            )
        }
        None => (TP_MEAN_REL_RMSE_FLOOR, TP_MAX_REL_RMSE_FLOOR),
    };
    TpLogitsBounds {
        mean,
        max,
        baseline,
    }
}

/// Asserts that precomputed `(mean, max)` relative RMSE and argmax agreement stay
/// within the calibrated TP bounds.
pub fn assert_tp_metrics_within_bounds(
    label: &str,
    tp: RelRmseStats,
    argmax_matches: usize,
    total_steps: usize,
    min_argmax: usize,
    baseline: Option<RelRmseStats>,
) -> TpLogitsBounds {
    let bounds = calibrated_tp_bounds(baseline);
    match bounds.baseline {
        Some(b) => eprintln!(
            "{label} vs T=1 ({total_steps} steps): tp=(mean={:.6}, max={:.6}), \
             baseline=(mean={:.6}, max={:.6}), bounds=(mean<={:.6}, max<={:.6}), \
             argmax={argmax_matches}/{total_steps} (min={min_argmax})",
            tp.mean, tp.max, b.mean, b.max, bounds.mean, bounds.max
        ),
        None => eprintln!(
            "{label} vs T=1 ({total_steps} steps): tp=(mean={:.6}, max={:.6}), \
             bounds=(mean<={:.6}, max<={:.6}, floor), \
             argmax={argmax_matches}/{total_steps} (min={min_argmax})",
            tp.mean, tp.max, bounds.mean, bounds.max
        ),
    }
    assert!(
        tp.mean.is_finite()
            && tp.max.is_finite()
            && tp.mean <= bounds.mean
            && tp.max <= bounds.max
            && argmax_matches >= min_argmax,
        "{label} logits exceeded calibrated TP bounds: \
         tp=(mean={:.6}, max={:.6}) > bounds=(mean={:.6}, max={:.6}) \
         (baseline={:?}), argmax={argmax_matches}/{total_steps} (min={min_argmax})",
        tp.mean,
        tp.max,
        bounds.mean,
        bounds.max,
        bounds.baseline
    );
    bounds
}

/// Asserts that full-vocabulary teacher-forced logits stay within the calibrated TP
/// bounds (`max(1.5 * baseline, fixed_floor)`).
pub fn assert_tp_logits_within_bounds(
    label: &str,
    reference: &[Vec<f32>],
    candidate: &[Vec<f32>],
    min_argmax: usize,
    baseline: Option<RelRmseStats>,
) -> TpLogitsBounds {
    let tp = rel_rmse_stats(reference, candidate);
    let matches = reference
        .iter()
        .zip(candidate.iter())
        .filter(|(r, c)| argmax(r) == argmax(c))
        .count();
    assert_tp_metrics_within_bounds(label, tp, matches, reference.len(), min_argmax, baseline)
}

pub use profile::id_of as profile_id_of;

/// Probes the local device for `engine` and renders its resolved device profile
/// TOML (`# <device>\n...`), matching `pie-tune profile dump <engine>` in-process.
#[must_use]
pub fn probe_device_profile(
    engine: &str,
    profiles_dir: Option<&std::path::Path>,
) -> Option<(String, String)> {
    match engine {
        #[cfg(feature = "backend-cuda")]
        "cuda" | "rocm" => {
            let (device, facts) = backend_cuda::chip::probe(0)?;
            let (prof, _report) = backend_cuda::chip::resolve(&device, &facts, profiles_dir);
            Some((
                device.clone(),
                format!("# {device}\n{}", profile::render::dump(&prof)),
            ))
        }
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        "metal" => {
            let (device, facts) = backend_metal::chip::probe()?;
            let (prof, _report) = backend_metal::chip::resolve(&device, &facts, profiles_dir);
            Some((
                device.clone(),
                format!("# {device}\n{}", profile::render::dump(&prof)),
            ))
        }
        #[cfg(feature = "vulkan")]
        "vulkan" => {
            let (device, facts) = backend_vulkan::chip::probe()?;
            let (prof, _report) =
                backend_vulkan::chip::resolve_facts(&device, &facts, profiles_dir);
            Some((
                device.clone(),
                format!("# {device}\n{}", profile::render::dump(&prof)),
            ))
        }
        _ => {
            let _ = profiles_dir;
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrated_bounds_keep_fixed_floor_without_or_below_baseline() {
        let none = calibrated_tp_bounds(None);
        assert_eq!(none.mean, TP_MEAN_REL_RMSE_FLOOR);
        assert_eq!(none.max, TP_MAX_REL_RMSE_FLOOR);
        assert!(none.baseline.is_none());

        let small = calibrated_tp_bounds(Some(RelRmseStats {
            mean: 0.005,
            max: 0.010,
        }));
        assert_eq!(small.mean, TP_MEAN_REL_RMSE_FLOOR);
        assert_eq!(small.max, TP_MAX_REL_RMSE_FLOOR);
    }

    #[test]
    fn calibrated_bounds_scale_with_measured_bf16_sensitivity_floor() {
        let base = RelRmseStats {
            mean: 0.016,
            max: 0.027,
        };
        let b = calibrated_tp_bounds(Some(base));
        assert!((b.mean - 0.024).abs() < 1e-12);
        assert!((b.max - 0.0405).abs() < 1e-12);
        assert_eq!(b.baseline, Some(base));

        // Partial scaling: mean scales above floor while max stays clamped at floor.
        let mixed = calibrated_tp_bounds(Some(RelRmseStats {
            mean: 0.015,
            max: 0.020,
        }));
        assert!((mixed.mean - 0.0225).abs() < 1e-12);
        assert_eq!(mixed.max, TP_MAX_REL_RMSE_FLOOR);
    }

    #[test]
    fn rel_rmse_and_argmax_handle_reference_sequences() {
        let r = vec![vec![1.0f32, 3.0, 2.0], vec![0.0, 4.0, 1.0]];
        let c = vec![vec![1.0f32, 3.0, 2.0], vec![0.0, 4.0, 1.0]];
        let stats = rel_rmse_stats(&r, &c);
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.max, 0.0);
        assert_tp_logits_within_bounds("exact", &r, &c, 2, None);
    }
}
