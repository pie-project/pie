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
            if let Some(dtype) = tensor.layout().and_then(termless) {
                formats.insert(name.to_string(), dtype);
            }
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

/// The format a block laid out at `layout` (`gguf.ptq1_0/2`) stores, where
/// its layout states no type: a codebook block the type grammar cannot spell
/// (PTQ1_0's base-3 trits) is named by its layout alone.
fn termless(layout: &str) -> Option<Dtype> {
    let block = layout.strip_prefix("gguf.")?.strip_suffix("/2")?;
    Dtype::ALL
        .iter()
        .copied()
        .find(|d| !d.placed() && d.gguf_block() == Some(block))
}
