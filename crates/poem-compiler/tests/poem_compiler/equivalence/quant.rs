//! The quantized layouts the MoE families' fixtures share: a release's
//! block FP8 and ModelOpt's NVFP4, applied to the tensors a predicate picks.

use super::Held;

/// `tensors`, each one `fp8` picks as a release's block FP8 stores it: e4m3
/// codes beside f32 `_scale_inv` factors a 128-square block.
pub fn block_fp8(tensors: Vec<Held>, fp8: impl Fn(&str) -> bool) -> Vec<Held> {
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        if fp8(&name) {
            let blocks = vec![shape[0].div_ceil(128), shape[1].div_ceil(128)];
            out.push((format!("{name}_scale_inv"), blocks, "F32"));
            out.push((name, shape, "F8_E4M3"));
        } else {
            out.push((name, shape, dtype));
        }
    }
    out
}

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
