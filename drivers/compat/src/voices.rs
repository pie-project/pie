//! The voice a request names, among those its route states.

use crate::error::ApiError;
use std::collections::BTreeMap;

/// OpenAI's own voices, which a client names without knowing the model.
pub const OPENAI_VOICES: &[&str] = &[
    "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx", "sage",
    "shimmer", "verse",
];

/// Whether `voice` is one of [`OPENAI_VOICES`].
#[must_use]
pub fn is_openai(voice: &str) -> bool {
    OPENAI_VOICES.contains(&voice.to_ascii_lowercase().as_str())
}

/// The reference `voice` names among `references`: by the route's `voices`
/// map, by its own name, or (for one of OpenAI's) the route's `default`,
/// else its one reference.
///
/// # Errors
/// It names none: a 400 that names those there are.
pub fn reference<'a, T>(
    voice: &str,
    voices: &BTreeMap<String, String>,
    default: Option<&str>,
    references: &'a BTreeMap<String, T>,
) -> Result<(&'a str, &'a T), ApiError> {
    let find = |name: &str| {
        references
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(n, r)| (n.as_str(), r))
    };
    let unknown = |name: &str| {
        let known = if references.is_empty() {
            "the route's args state no `references`".to_string()
        } else {
            let names: Vec<&str> = references.keys().map(String::as_str).collect();
            format!("it speaks as {}", names.join(", "))
        };
        ApiError::openai(
            format!("this model speaks in a reference voice, and has none `{name}`: {known}"),
            Some("voice"),
        )
    };
    let only = || match references.len() {
        1 => references.keys().next().map(String::as_str),
        _ => None,
    };
    let name = match voices.get(voice) {
        Some(mapped) => mapped.as_str(),
        None if find(voice).is_none() && is_openai(voice) => {
            default.or_else(only).ok_or_else(|| unknown(voice))?
        }
        None => voice,
    };
    find(name).ok_or_else(|| unknown(name))
}
