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

/// `tensors`, each stacked bank `picked` picks (`[experts, rows, cols]`, its
/// name the bank's, `legs` of them stacked along the rows) as ModelOpt's
/// NVFP4 stores it whole: pairs, `_weight_scale` a 16, and `_weight_scale_2`
/// and `_input_scale` a leg.
pub fn stacked_nvfp4(tensors: Vec<Held>, picked: impl Fn(&str) -> Option<u64>) -> Vec<Held> {
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        let Some(legs) = picked(&name) else {
            out.push((name, shape, dtype));
            continue;
        };
        let (experts, rows, cols) = (shape[0], shape[1], shape[2]);
        let scalars = match legs {
            1 => vec![experts],
            legs => vec![experts, legs],
        };
        out.push((
            format!("{name}_weight_scale"),
            vec![experts, rows, cols / 16],
            "F8_E4M3",
        ));
        out.push((format!("{name}_weight_scale_2"), scalars.clone(), "F32"));
        out.push((format!("{name}_input_scale"), scalars, "F32"));
        out.push((name, vec![experts, rows, cols / 2], "U8"));
    }
    out
}

/// `tensors`, each layer's routed experts (`experts.gate_up_proj`, gate rows
/// then up's, and `experts.down_proj`) stored one by one under their legs.
pub fn one_by_one(tensors: Vec<Held>) -> Vec<Held> {
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        let legs: &[&str] = match &name {
            n if n.ends_with(".experts.gate_up_proj") => &["gate_proj", "up_proj"],
            n if n.ends_with(".experts.down_proj") => &["down_proj"],
            _ => {
                out.push((name, shape, dtype));
                continue;
            }
        };
        let (bank, _) = name.rsplit_once('.').expect("a bank's name");
        for e in 0..shape[0] {
            for leg in legs {
                let rows = shape[1] / legs.len() as u64;
                let name = format!("{bank}.{e}.{leg}.weight");
                out.push((name, vec![rows, shape[2]], dtype));
            }
        }
    }
    out
}

/// `tensors`, a miniature's, as the published release `release` (its list in
/// `pins/releases/`) stores its own: each name, its numbers aside, must be
/// one of the release's, stored at the dtype the release stores it at; a
/// float a fixture states at another width takes the release's.
pub fn spelled_as(tensors: &mut [Held], release: &str) {
    let bare = |name: &str| -> String {
        (name.split(['.', '_']))
            .map(|part| match part.bytes().all(|b| b.is_ascii_digit()) {
                true => "#",
                false => part,
            })
            .collect::<Vec<_>>()
            .join(".")
    };
    let mut published: std::collections::BTreeMap<String, Vec<&str>> = Default::default();
    for (name, _, dtype) in super::retired::release(release).0 {
        let dtypes = published.entry(bare(&name)).or_default();
        if !dtypes.contains(&dtype) {
            dtypes.push(dtype);
        }
    }
    let float = |dtype: &str| ["BF16", "F32"].contains(&dtype);
    for (name, _, dtype) in tensors {
        let stored = (published.get(&bare(name)))
            .unwrap_or_else(|| panic!("`{release}` stores no tensor as `{name}`"));
        match stored[..] {
            _ if stored.contains(dtype) => {}
            [only] if float(only) && float(dtype) => *dtype = only,
            _ => panic!("`{release}` stores `{name}` as {stored:?}, not {dtype}"),
        }
    }
}
