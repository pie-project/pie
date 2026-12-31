//! The numbers of a request: each is read as the f32 it is computed with, and
//! held to its range as one.

use std::ops::RangeInclusive;

use serde_json::{Map, Value};

use crate::ApiError;

/// The largest size a number of a request has, where nothing closer bounds
/// it: past any a request means, and well within what a model computes in.
pub const LARGEST: f32 = 1e6;

/// The guidance a request may ask for: 0 for none, and over ten times the
/// largest a served release states of itself (7.5).
pub const GUIDANCE: RangeInclusive<f32> = 0.0..=100.0;

/// The number `x` a request names `name`, as an f32 in `within`; or why it is
/// none, by that name.
///
/// # Errors
///
/// It lies outside `within`, or is no number.
pub fn held(name: &str, x: f64, within: &RangeInclusive<f32>) -> Result<f32, String> {
    let narrow = x as f32;
    if within.contains(&narrow) {
        return Ok(narrow);
    }
    let (least, most) = (within.start(), within.end());
    Err(format!(
        "`{name}` is a number from {least} to {most}, not {x}"
    ))
}

/// The number `body` states under `key`, in `within`; `None` where it states
/// none.
///
/// # Errors
///
/// A 400 naming `key`: it is no number, or lies outside `within`.
pub fn read(
    body: &Map<String, Value>,
    key: &str,
    within: &RangeInclusive<f32>,
) -> Result<Option<f32>, ApiError> {
    let refuse = |why| ApiError::openai(why, Some(key));
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => (value.as_f64())
            .ok_or_else(|| refuse(format!("`{key}` must be a number")))
            .and_then(|x| held(key, x, within).map_err(refuse))
            .map(Some),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_number_is_held_to_its_range_as_the_f32_it_becomes() {
        let read = |value: Value| {
            let body = json!({"guidance": value});
            super::read(body.as_object().unwrap(), "guidance", &GUIDANCE)
        };
        assert_eq!(read(json!(7.5)).unwrap(), Some(7.5));
        assert_eq!(read(json!(0)).unwrap(), Some(0.0));
        assert_eq!(read(Value::Null).unwrap(), None);
        for past in [
            json!(1e39),
            json!(-1e39),
            json!(1e38),
            json!(-1),
            json!("7"),
        ] {
            let refused = read(past.clone()).expect_err("no guidance");
            assert_eq!(
                (refused.status, refused.param()),
                (400, Some("guidance")),
                "{past}"
            );
        }
        assert!(held("x", f64::NAN, &GUIDANCE).is_err());
    }
}
