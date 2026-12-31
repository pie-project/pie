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
