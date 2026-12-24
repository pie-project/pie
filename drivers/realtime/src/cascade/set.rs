//! What a conversation of three models is set to by its client, and what is
//! refused by name.

use crate::wire::Format;
use serde_json::{Value, json};

/// What a client set, or the route.
#[derive(Clone, Debug, PartialEq)]
pub struct Set {
    pub instructions: String,
    pub voice: Option<String>,
    /// The functions the chat model may call, as a chat states them.
    pub tools: Vec<Value>,
    /// The client's audio, and what it is sent.
    pub input: Format,
    pub output: Format,
}

impl Set {
    /// Nothing set, audio at `rate` both ways.
    #[must_use]
    pub fn new(rate: u32) -> Set {
        Set {
            instructions: String::new(),
            voice: None,
            tools: Vec::new(),
            input: Format::Pcm(rate),
            output: Format::Pcm(rate),
        }
    }

    /// This with `update`'s fields, PCM at `rate`; `begun` once audio has
    /// come or gone.
    ///
    /// # Errors
    /// What `update` asks that is not served.
    pub fn updated(&self, update: &Value, rate: u32, begun: bool) -> Result<Set, String> {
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
        if asked("/output_modalities").is_some_and(|v| *v != json!(["audio"])) {
            return Err("speech is what is served: `output_modalities` is [\"audio\"]".into());
        }
        for (path, only) in [
            ("/tool_choice", json!("auto")),
            ("/max_output_tokens", json!("inf")),
            ("/audio/output/speed", json!(1.0)),
            ("/truncation", json!("auto")),
        ] {
            let same = |v: &Value| *v == only || v.as_f64().is_some_and(|x| only == json!(x));
            if asked(path).is_some_and(|v| !same(v)) {
                let field = path[1..].replace('/', ".");
                return Err(format!("`{field}` is {only} here"));
            }
        }
        for (side, held) in [("input", &mut set.input), ("output", &mut set.output)] {
            if let Some(format) = asked(&format!("/audio/{side}/format")) {
                let format = (Format::of(format, rate))
                    .map_err(|why| format!("`audio.{side}.format` {why}"))?;
                if begun && format != *held {
                    return Err(format!(
                        "`audio.{side}.format` is taken before the first audio, and it has come"
                    ));
                }
                *held = format;
            }
        }
        if update.pointer("/audio/input/turn_detection") == Some(&Value::Null) {
            return Err(
                "a model tells the user's turns here: `turn_detection` cannot be null".into(),
            );
        }
        if let Some(text) = asked("/instructions") {
            set.instructions = text.as_str().ok_or("`instructions` is text")?.into();
        }
        if let Some(voice) = asked("/audio/output/voice") {
            set.voice = Some(voice.as_str().ok_or("`voice` is a name")?.into());
        }
        if let Some(tools) = asked("/tools") {
            let tools = tools.as_array().ok_or("`tools` is a list")?;
            set.tools = tools.iter().map(function).collect::<Result<_, _>>()?;
        }
        Ok(set)
    }

    /// The session as its client is told it.
    #[must_use]
    pub fn told(&self, id: &str, model: &str) -> Value {
        let tool = |t: &Value| {
            let mut tool = t["function"].clone();
            tool["type"] = "function".into();
            tool
        };
        json!({
            "type": "realtime",
            "object": "realtime.session",
            "id": id,
            "model": model,
            "output_modalities": ["audio"],
            "instructions": self.instructions,
            "tools": self.tools.iter().map(tool).collect::<Vec<_>>(),
            "tool_choice": "auto",
            "max_output_tokens": "inf",
            "truncation": "auto",
            "tracing": null,
            "prompt": null,
            "audio": {
                "input": {
                    "format": self.input.told(),
                    "transcription": null,
                    "noise_reduction": null,
                    "turn_detection": {
                        "type": "semantic_vad",
                        "eagerness": "auto",
                        "create_response": true,
                        "interrupt_response": true,
                    },
                },
                "output": {"format": self.output.told(), "voice": self.voice, "speed": 1.0},
            },
        })
    }
}

/// A session's tool, as a chat states it.
fn function(tool: &Value) -> Result<Value, String> {
    if tool["type"] != "function" || !tool["name"].is_string() {
        return Err("a tool is a `function` with a `name`".into());
    }
    let mut function = json!({});
    for key in ["name", "description", "parameters"] {
        if !tool[key].is_null() {
            function[key] = tool[key].clone();
        }
    }
    Ok(json!({"type": "function", "function": function}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_update_sets_the_tools_and_voice_and_is_refused_for_the_rest() {
        let ask = json!({"type": "realtime", "instructions": "Help.", "tool_choice": "auto",
            "tools": [{"type": "function", "name": "look", "parameters": {"type": "object"}}],
            "max_output_tokens": "inf", "audio": {"output": {"voice": "ann", "speed": 1.0,
            "format": {"type": "audio/pcm", "rate": 24000}}}});
        let set = Set::new(24_000).updated(&ask, 24_000, false).unwrap();
        assert_eq!((set.voice.as_deref(), set.tools.len()), (Some("ann"), 1));
        assert_eq!(set.tools[0]["function"]["name"], "look");
        assert_eq!(set.told("s", "m")["tools"][0]["name"], "look");
        let phone = json!({"audio": {"output": {"format": {"type": "audio/pcmu"}}}});
        let called = set.updated(&phone, 24_000, false).unwrap();
        assert_eq!((called.input.rate(), called.output.rate()), (24_000, 8000));
        for (update, says) in [
            (
                json!({"audio": {"input": {"turn_detection": null}}}),
                "null",
            ),
            (phone, "before"),
            (json!({"tool_choice": "required"}), "tool_choice"),
            (json!({"max_output_tokens": 5}), "max_output_tokens"),
            (json!({"tools": [{"type": "mcp"}]}), "function"),
        ] {
            let why = set.updated(&update, 24_000, true).unwrap_err();
            assert!(why.contains(says), "{update}: {why}");
        }
    }
}
