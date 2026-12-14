//! The quantized layouts the MoE families' fixtures share: a release's
//! block FP8 and ModelOpt's NVFP4, applied to the tensors a predicate picks.

use super::Held;

/// `tensors`, each `.weight` one `picked` picks as ModelOpt's NVFP4 stores
/// it; the rest as they were.
pub fn nvfp4(tensors: Vec<Held>, picked: impl Fn(&str) -> bool) -> Vec<Held> {
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        if !(name.ends_with(".weight") && picked(&name)) {
            out.push((name, shape, dtype));
            continue;
        }
        let stem = name.strip_suffix(".weight").expect("a weight").to_string();
        let (rows, cols) = (shape[0], shape[1]);
        out.push((name, vec![rows, cols / 2], "U8"));
        out.push((
            format!("{stem}.weight_scale"),
            vec![rows, cols / 16],
            "F8_E4M3",
        ));
        out.push((format!("{stem}.weight_scale_2"), vec![], "F32"));
        out.push((format!("{stem}.input_scale"), vec![], "F32"));
    }
    out
}
