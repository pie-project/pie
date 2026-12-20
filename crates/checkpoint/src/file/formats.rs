//! The format each weight of a `.zt` file is stored at, as its objects'
//! types state it.

use std::collections::BTreeMap;

use dtype::Dtype;

/// The format each object of `src` stores its weight at, by the object's
/// name: the format whose type its own is (`g64_u4_bf16_b_bf16`, `u4g64`;
/// `g128x128_e4m3_e8m0_n`, `fp8b128`), else its plain elements' type. An
/// object of a type no format spells is left out, for a load that reads
/// it to refuse by name.
pub fn artifact_formats(src: &ztensor::Source) -> Result<BTreeMap<String, Dtype>, String> {
    let mut formats = BTreeMap::new();
    for name in src.names() {
        let tensor = src
            .tensor(name)
            .map_err(|e| format!("read `{name}`: {e}"))?;
        if ztensor::vocab::profile_in(tensor.attributes()).is_some() {
            continue;
        }
        let Some(term) = tensor.term() else {
            continue;
        };
        let spelled = Dtype::ALL
            .iter()
            .copied()
            .find(|d| !d.placed() && ztensor::Term::parse(d.term()).is_ok_and(|t| t == *term));
        if let Some(dtype) = spelled {
            formats.insert(name.to_string(), dtype);
        }
    }
    Ok(formats)
}
