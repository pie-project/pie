//! The format each plane of a serving artifact is stored at, as its objects
//! state it.

use std::collections::BTreeMap;

use dtype::Dtype;

/// What an artifact's objects state of the weights they are
/// (`ztensor::format::plane_of`): each one's format, by the object's name;
/// none where `src` is no artifact stating it (a release's tensors). An
/// artifact some of whose objects state it and some not, or one stating a
/// format this build does not spell, is refused.
pub fn artifact_formats(src: &ztensor::Source) -> Result<Option<BTreeMap<String, Dtype>>, String> {
    use ztensor::format::plane_of::{PlaneOf, Role};
    let mut formats = BTreeMap::new();
    let mut unstated = Vec::new();
    for name in src.names() {
        let tensor = src
            .tensor(name)
            .map_err(|e| format!("read `{name}`: {e}"))?;
        if ztensor::vocab::profile_in(tensor.attributes()).is_some() {
            continue;
        }
        match PlaneOf::of(tensor.attributes()).map_err(|e| format!("`{name}`: {e}"))? {
            None => unstated.push(name.to_string()),
            Some(PlaneOf { role, .. }) if role != Role::Codes => {}
            Some(PlaneOf { format, .. }) => {
                let dtype = Dtype::ALL
                    .iter()
                    .copied()
                    .find(|d| d.spelling() == format)
                    .ok_or_else(|| {
                        format!("`{name}` is stored `{format}`, a format this build does not spell")
                    })?;
                formats.insert(name.to_string(), dtype);
            }
        }
    }
    if formats.is_empty() {
        return Ok(None);
    }
    if let Some(first) = unstated.first() {
        return Err(format!(
            "the artifact states the format of some planes and not of `{first}` ({} in all)",
            unstated.len()
        ));
    }
    Ok(Some(formats))
}
