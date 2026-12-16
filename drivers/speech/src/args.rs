//! The driver's `driver_args`: the release's `format`, and what an operator
//! may set over it. What a format is made of (its markers, its codes, its
//! voices) is the driver's own and no argument.

use serde::{Deserialize, Deserializer};
use serde_json::Value;

/// The releases the driver speaks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Qwen3Tts,
}

const FORMATS: [(&str, Format); 1] = [("qwen3_tts", Format::Qwen3Tts)];

impl<'de> Deserialize<'de> for Format {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Format, D::Error> {
        let asked = String::deserialize(d)?;
        (FORMATS.iter())
            .find(|(name, _)| *name == asked)
            .map(|(_, format)| *format)
            .ok_or_else(|| {
                serde::de::Error::custom(format!("no format `{asked}`; it is one of {}", names()))
            })
    }
}

fn names() -> String {
    FORMATS.map(|(name, _)| format!("`{name}`")).join(", ")
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Args {
    pub format: Format,
    /// Who speaks, and in what language, where a request names none.
    pub voice: Option<String>,
    pub language: Option<String>,
    /// The sampler's, where they are not the release's own.
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub repetition_penalty: Option<f32>,
}

/// # Errors
///
/// No format, one the driver has none of, a key it does not read, or a value
/// out of its range: by name.
pub fn read(stated: Value) -> Result<Args, String> {
    if stated.get("format").is_none() {
        return Err(format!(
            "the speech driver's `driver_args` name the release's `format`: one of {}",
            names()
        ));
    }
    let args: Args = serde_path_to_error::deserialize(stated)
        .map_err(|why| format!("`driver_args.{}`: {}", why.path(), why.inner()))?;
    if args.temperature.is_some_and(|t| !(0.0..=2.0).contains(&t)) {
        return Err("`driver_args.temperature` is from 0 to 2".into());
    }
    if args.top_k == Some(0) {
        return Err("`driver_args.top_k` is at least 1".into());
    }
    if args
        .repetition_penalty
        .is_some_and(|p| !(p.is_finite() && p > 0.0))
    {
        return Err("`driver_args.repetition_penalty` is above 0".into());
    }
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_format_is_all_an_operator_writes() {
        let args = read(json!({"format": "qwen3_tts"})).unwrap();
        assert_eq!(args.format, Format::Qwen3Tts);
        assert_eq!((args.voice, args.temperature), (None, None));
    }

    #[test]
    fn what_is_wrong_is_refused_by_name() {
        for (args, named) in [
            (json!({}), "qwen3_tts"),
            (json!({"format": "other"}), "qwen3_tts"),
            (json!({"format": "qwen3_tts", "voices": {}}), "voices"),
            (
                json!({"format": "qwen3_tts", "temperature": 3}),
                "temperature",
            ),
            (json!({"format": "qwen3_tts", "top_k": 0}), "top_k"),
            (
                json!({"format": "qwen3_tts", "voice": 1}),
                "driver_args.voice",
            ),
        ] {
            let why = read(args.clone()).unwrap_err();
            assert!(why.contains(named), "{args}: {why}");
        }
    }
}
