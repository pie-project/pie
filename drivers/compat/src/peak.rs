//! A decoded clip scaled to the peak its model states (`peak`, a number
//! past 0, at most 1): the whole clip, every channel together, times the
//! peak over its loudest sample, as a release that divides its output by
//! its loudest sample scales it. A silent clip stays as it is, and one
//! whose loudest sample is under [`SILENT`] counts as silent: scaled up,
//! its rounding would be heard as full-scale noise. A model stating none
//! hears its clip as decoded. Applied to the whole clip, never
//! a piece of one: a piece's loudest sample is not the clip's.

use serde_json::Value;

/// The peak `meta` states (its `peak`; `None` where `meta` is none or
/// states none), refused by `at`, where in the model's meta `meta` is,
/// where it states one that is no number past 0 and at most 1.
///
/// # Errors
///
/// A `peak` that is no number, or one at 0 or less or past 1.
pub fn stated(meta: Option<&Value>, at: &str) -> Result<Option<f32>, String> {
    let Some(peak) = meta.and_then(|m| m.get("peak")) else {
        return Ok(None);
    };
    match peak.as_f64() {
        Some(p) if p > 0.0 && p <= 1.0 => Ok(Some(p as f32)),
        _ => Err(format!(
            "this model's `{at}` states a `peak` of {peak}: a peak is a number past 0, at most 1"
        )),
    }
}

/// The loudest sample a clip is silent under.
pub const SILENT: f32 = 1e-6;

/// `samples` (every channel of a whole clip) scaled to `peak` over their
/// loudest sample; left as they are where they are silent ([`SILENT`]).
pub fn to_peak(samples: &mut [f32], peak: f32) {
    let top = samples.iter().fold(0f32, |m, x| m.max(x.abs()));
    if top > SILENT {
        let scale = peak / top;
        samples.iter_mut().for_each(|x| *x *= scale);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Two channels interleaved, loud, quiet and silent: each clip's loudest
    /// sample, whichever channel holds it, lands at the peak, every other
    /// in proportion; a silent one stays silent, and so does one silent but
    /// for rounding.
    #[test]
    fn a_clip_of_two_channels_lands_its_loudest_sample_at_the_peak() {
        let mut loud = vec![0.5, -2.0, 1.0, 0.25];
        to_peak(&mut loud, 1.0);
        assert_eq!(loud, [0.25, -1.0, 0.5, 0.125]);
        let mut quiet = vec![0.01, 0.0, -0.005, 0.02];
        to_peak(&mut quiet, 0.5);
        assert_eq!(quiet, [0.25, 0.0, -0.125, 0.5]);
        let mut silent = vec![0.0; 4];
        to_peak(&mut silent, 1.0);
        assert_eq!(silent, [0.0; 4]);
        let mut rounding = vec![1e-7, 0.0, -5e-7, 2e-8];
        to_peak(&mut rounding, 1.0);
        assert_eq!(rounding, [1e-7, 0.0, -5e-7, 2e-8]);
    }

    #[test]
    fn a_peak_is_stated_past_0_and_at_most_1_or_not_at_all() {
        let audio = |peak: Value| json!({"sample_rate": 44100, "peak": peak});
        assert_eq!(stated(Some(&audio(json!(1.0))), "audio"), Ok(Some(1.0)));
        assert_eq!(stated(Some(&audio(json!(0.5))), "audio"), Ok(Some(0.5)));
        assert_eq!(
            stated(Some(&json!({"sample_rate": 44100})), "audio"),
            Ok(None)
        );
        assert_eq!(stated(None, "audio"), Ok(None));
        for peak in [json!(0), json!(-0.5), json!(1.5), json!("1")] {
            let why = stated(Some(&audio(peak.clone())), "audio").unwrap_err();
            assert!(
                why.contains("`audio`") && why.contains("past 0"),
                "{peak}: {why}"
            );
        }
    }
}
