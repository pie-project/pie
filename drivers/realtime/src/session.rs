//! What a session is set to: what its client may update, and what this
//! model does not do, refused by name.

use compat::voices;
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// What a client set, or the route.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Set {
    pub instructions: String,
    /// The voice, by its reference's name.
    pub voice: Option<String>,
}

/// The voices of the route.
pub struct Voices<'a, T> {
    pub voices: &'a BTreeMap<String, String>,
    pub default: Option<&'a str>,
    pub references: &'a BTreeMap<String, T>,
}

impl Set {
    /// This with `update`'s fields; `begun` once the conversation has.
    ///
    /// # Errors
    /// What `update` asks that this model does not do.
    pub fn updated<T>(
        &self,
        update: &Value,
        rate: u32,
        begun: bool,
        among: &Voices<'_, T>,
    ) -> Result<Set, String> {
        let mut set = self.clone();
        let asked = |path: &str| update.pointer(path).filter(|v| !v.is_null());
        if asked("/type").is_some_and(|v| v != "realtime") {
            return Err("only a `realtime` session is served here".into());
        }
        for (path, name) in [
            ("/audio/input/transcription", "transcription of the user"),
            ("/audio/input/noise_reduction", "noise reduction"),
            ("/prompt", "a stored prompt"),
        ] {
            if asked(path).is_some() {
                let field = path[1..].replace('/', ".");
                return Err(format!("{name} is not served: leave `{field}` out"));
            }
        }
        if asked("/tools").is_some_and(|v| v.as_array().is_none_or(|t| !t.is_empty())) {
            return Err("this model calls no tools".into());
        }
        if asked("/output_modalities").is_some_and(|v| *v != json!(["audio"])) {
            return Err("this model always speaks: `output_modalities` is [\"audio\"]".into());
        }
        if asked("/max_output_tokens").is_some_and(|v| v != "inf") {
            return Err("this model ends its own speech: `max_output_tokens` is \"inf\"".into());
        }
        if asked("/audio/output/speed").is_some_and(|v| v.as_f64() != Some(1.0)) {
            return Err("this model speaks at its own pace: `speed` is 1".into());
        }
        for side in ["input", "output"] {
            let format = asked(&format!("/audio/{side}/format"));
            if format.is_some_and(|f| {
                f["type"] != "audio/pcm"
                    || f.get("rate")
                        .is_some_and(|r| r.as_u64() != Some(rate.into()))
            }) {
                return Err(format!(
                    "`audio.{side}.format` is audio/pcm at {rate} here, 16-bit mono"
                ));
            }
        }
        // Its turns are its own: any detector asked for is it, but a client
        // that would end turns itself cannot.
        if update.pointer("/audio/input/turn_detection") == Some(&Value::Null) {
            return Err(
                "this model decides itself when to speak: `turn_detection` cannot be null".into(),
            );
        }
        if let Some(text) = asked("/instructions") {
            let text = text.as_str().ok_or("`instructions` is text")?;
            if begun && text != set.instructions {
                return Err(
                    "`instructions` are read as the conversation begins, and it has".into(),
                );
            }
            set.instructions = text.into();
        }
        if let Some(voice) = asked("/audio/output/voice") {
            let voice = voice.as_str().ok_or("`voice` is a name")?;
            let (name, _) = voices::reference(voice, among.voices, among.default, among.references)
                .map_err(|why| why.message().to_string())?;
            if begun && set.voice.as_deref() != Some(name) {
                return Err("`voice` is taken as the conversation begins, and it has".into());
            }
            set.voice = Some(name.into());
        }
        Ok(set)
    }

    /// The session as its client is told it.
    #[must_use]
    pub fn told(&self, id: &str, model: &str, rate: u32) -> Value {
        let format = json!({"type": "audio/pcm", "rate": rate});
        json!({
            "type": "realtime",
            "object": "realtime.session",
            "id": id,
            "model": model,
            "output_modalities": ["audio"],
            "instructions": self.instructions,
            "tools": [],
            "tool_choice": "auto",
            "max_output_tokens": "inf",
            "tracing": null,
            "prompt": null,
            "audio": {
                "input": {
                    "format": format,
                    "transcription": null,
                    "noise_reduction": null,
                    "turn_detection": {
                        "type": "semantic_vad",
                        "eagerness": "auto",
                        "create_response": true,
                        "interrupt_response": true,
                    },
                },
                "output": {"format": format, "voice": self.voice, "speed": 1.0},
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_update_sets_what_the_model_takes_and_is_refused_for_the_rest() {
        let references = BTreeMap::from([("ann".to_string(), ())]);
        let among = Voices {
            voices: &BTreeMap::new(),
            default: None,
            references: &references,
        };
        let set = Set::default();
        let ask = json!({"type": "realtime", "instructions": "Be Ann.",
            "audio": {"input": {"turn_detection": {"type": "server_vad"}},
                      "output": {"voice": "marin", "format": {"type": "audio/pcm", "rate": 24000}}}});
        let set = set.updated(&ask, 24_000, false, &among).unwrap();
        assert_eq!(set.instructions, "Be Ann.");
        assert_eq!(set.voice.as_deref(), Some("ann"));
        // The same again changes nothing, begun or not; another does.
        assert_eq!(set.updated(&ask, 24_000, true, &among).as_ref(), Ok(&set));
        for (update, says) in [
            (json!({"instructions": "Be Bo."}), "begins"),
            (json!({"tools": [{"type": "function"}]}), "tools"),
            (
                json!({"audio": {"input": {"turn_detection": null}}}),
                "null",
            ),
            (
                json!({"audio": {"input": {"format": {"type": "audio/pcmu"}}}}),
                "24000",
            ),
            (json!({"audio": {"output": {"voice": "zork"}}}), "zork"),
            (json!({"type": "transcription"}), "realtime"),
        ] {
            let why = set.updated(&update, 24_000, true, &among).unwrap_err();
            assert!(why.contains(says), "{update}: {why}");
        }
    }
}
