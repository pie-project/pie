//! A template that writes every message by its role's pattern: text with one
//! `{}` where the message goes. The patterns are the deployment's
//! `driver_args`; a deployment that states none has no chat template and
//! serves completions alone.
//!
//! Where an output's thinking or tool calls would be read, there is
//! nothing: these templates write neither.

use inferlet::pieces::Pieces;
use inferlet_wire::{ChatRequest, Role, ToolChoice};
use serde_json::Value;

const KNOBS: &str = "`system`, `user`, `assistant`, `cue`, `stop`, `end`, `strip` and `squeeze`";

/// What a pattern writes before and after its message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pattern {
    before: String,
    after: String,
}

impl Pattern {
    fn of(knob: &str, text: &str) -> Result<Self, String> {
        match text.split_once("{}") {
            Some((before, after)) if !after.contains("{}") => Ok(Self {
                before: before.into(),
                after: after.into(),
            }),
            _ => Err(format!(
                "`driver_args.{knob}` is a pattern with one `{{}}` where the message goes, not \
                 {text:?}"
            )),
        }
    }
}

/// How a chat is written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chat {
    /// `None` refuses a system message.
    pub system: Option<Pattern>,
    pub user: Pattern,
    pub assistant: Pattern,
    /// What opens the turn the model answers in.
    pub cue: String,
    /// Each message is written without the whitespace around it.
    pub strip: bool,
    /// Each two newlines of a user's or an assistant's message are written
    /// one, where a blank line separates turns.
    pub squeeze: bool,
}

/// The template as `driver_args` state it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    /// `None` for a model with no chat template.
    pub chat: Option<Chat>,
    /// The literals of the tokens that end the model's turn.
    pub stops: Vec<String>,
}

impl Template {
    /// `user`, `assistant` and `cue` are stated together or not at all; a
    /// key this driver does not read, or a value of another type, is
    /// refused by name.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let empty = serde_json::Map::new();
        let args = match args {
            Value::Null => &empty,
            Value::Object(args) => args,
            other => {
                return Err(format!(
                    "the turns driver's `driver_args` is a table, not {other}"
                ));
            }
        };
        let (mut system, mut user, mut assistant) = (None, None, None);
        let (mut cue, mut stop, mut end) = (None, None, None);
        let (mut strip, mut squeeze) = (None, None);
        for (key, value) in args {
            let text = || {
                value
                    .as_str()
                    .ok_or_else(|| format!("`driver_args.{key}` is a string, not {value}"))
            };
            let flag = || {
                value
                    .as_bool()
                    .ok_or_else(|| format!("`driver_args.{key}` is a boolean, not {value}"))
            };
            match key.as_str() {
                "system" => system = Some(Pattern::of(key, text()?)?),
                "user" => user = Some(Pattern::of(key, text()?)?),
                "assistant" => assistant = Some(Pattern::of(key, text()?)?),
                "cue" => cue = Some(text()?.to_string()),
                "stop" => stop = Some(text()?.to_string()),
                "end" => end = Some(text()?.to_string()),
                "strip" => strip = Some(flag()?),
                "squeeze" => squeeze = Some(flag()?),
                other => {
                    return Err(format!(
                        "the turns driver reads {KNOBS} from `driver_args`, not `{other}`"
                    ));
                }
            }
        }
        let stop =
            stop.ok_or("the turns driver needs `driver_args.stop`: the token that ends a turn")?;
        let chat = match (user, assistant, cue) {
            (Some(user), Some(assistant), Some(cue)) => Some(Chat {
                system,
                user,
                assistant,
                cue,
                strip: strip.unwrap_or(false),
                squeeze: squeeze.unwrap_or(false),
            }),
            (None, None, None) if system.is_none() && strip.is_none() && squeeze.is_none() => None,
            _ => {
                return Err(
                    "the turns driver writes a chat by `driver_args`' `user`, `assistant` and \
                     `cue`: state all three, or none of the chat's knobs for a model with no \
                     chat template"
                        .into(),
                );
            }
        };
        Ok(Self {
            chat,
            stops: std::iter::once(stop).chain(end).collect(),
        })
    }

    /// The stops' ids, by `id`.
    pub fn stop_ids(&self, id: impl Fn(&str) -> Option<u32>) -> Result<Vec<u32>, String> {
        self.stops
            .iter()
            .map(|literal| {
                id(literal).ok_or_else(|| {
                    format!("this tokenizer has no `{literal}`, which `driver_args` names a stop")
                })
            })
            .collect()
    }

    /// Why this template cannot hold `req`, where it cannot.
    pub fn refuses(&self, req: &ChatRequest) -> Option<String> {
        if req.forces_tool_call() {
            return Some(
                "`tool_choice` forces a call, but this model has no tool-call format".into(),
            );
        }
        if !req.tools.is_empty() && req.tool_choice != ToolChoice::None {
            return Some("`tools` are given, but this model's template describes none".into());
        }
        if req.raw_prompt.is_some() || req.prompt_tokens.is_some() {
            return None;
        }
        let Some(chat) = &self.chat else {
            return Some(
                "this model has no chat template: ask for a completion (`/v1/completions`)".into(),
            );
        };
        req.messages.iter().find_map(|m| {
            if m.role == Role::Tool || !m.tool_calls.is_empty() {
                Some("this model's template writes no tool calls or results".to_string())
            } else if m.role == Role::System && chat.system.is_none() {
                Some("this model's template writes no system message".to_string())
            } else if !m.images.is_empty() {
                Some("this model's template writes no pictures".to_string())
            } else {
                None
            }
        })
    }
}

impl Chat {
    /// The conversation and the cue. A turn may open on plain text, so no
    /// message's end is marked ([`Pieces::close`]).
    pub fn write(&self, req: &ChatRequest) -> Pieces {
        let mut pieces = Pieces::new();
        for m in &req.messages {
            let (pattern, squeeze) = match m.role {
                Role::System => (self.system.as_ref(), false),
                Role::User => (Some(&self.user), self.squeeze),
                Role::Assistant => (Some(&self.assistant), self.squeeze),
                Role::Tool => (None, false),
            };
            // A role with no pattern was refused ([`Template::refuses`]).
            let Some(pattern) = pattern else { continue };
            let text = if self.strip {
                m.content.trim()
            } else {
                &m.content
            };
            pieces.control(&pattern.before);
            if squeeze {
                pieces.data(&text.replace("\n\n", "\n"));
            } else {
                pieces.data(text);
            }
            pieces.control(&pattern.after);
        }
        pieces.control(&self.cue);
        pieces
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferlet_wire::Message;
    use serde_json::json;

    fn falcon() -> Value {
        json!({"system": "{}", "user": "\n\nUser: {}", "assistant": "\n\nAssistant: {}",
               "cue": "\n\nAssistant:", "stop": "<|endoftext|>", "strip": true, "squeeze": true})
    }

    fn request(messages: &[(Role, &str)]) -> ChatRequest {
        ChatRequest::new(messages.iter().map(|&(r, c)| Message::text(r, c)).collect())
    }

    #[test]
    fn each_message_is_written_by_its_roles_pattern() {
        let t = Template::of_args(&falcon()).unwrap();
        let req = request(&[
            (Role::System, " Be\n\nbrief. "),
            (Role::User, "a\n\nb\n\n\nc {} "),
            (Role::Assistant, "ok"),
            (Role::User, "d"),
        ]);
        assert_eq!(t.refuses(&req), None);
        assert_eq!(
            t.chat.unwrap().write(&req).text(),
            "Be\n\nbrief.\n\nUser: a\nb\n\nc {}\n\nAssistant: ok\n\nUser: d\n\nAssistant:"
        );
    }

    #[test]
    fn a_model_with_no_patterns_serves_completions_alone() {
        let t = Template::of_args(&json!({"stop": "</s>"})).unwrap();
        assert_eq!(t.chat, None);
        let mut req = request(&[(Role::User, "hi")]);
        assert!(t.refuses(&req).unwrap().contains("no chat template"));
        req.messages.clear();
        req.raw_prompt = Some("hi".into());
        assert_eq!(t.refuses(&req), None);
    }

    #[test]
    fn what_the_template_cannot_hold_is_refused_by_name() {
        let t = Template::of_args(&falcon()).unwrap();
        let mut req = request(&[(Role::User, "hi")]);
        req.tools = vec![r#"{"type":"function","function":{"name":"f"}}"#.into()];
        assert!(t.refuses(&req).unwrap().contains("`tools`"));
        req.tool_choice = ToolChoice::Required;
        assert!(t.refuses(&req).unwrap().contains("`tool_choice`"));
        req.tool_choice = ToolChoice::None;
        assert_eq!(t.refuses(&req), None);
        let req = request(&[(Role::User, "hi"), (Role::Tool, "7")]);
        assert!(t.refuses(&req).unwrap().contains("results"));

        let mut args = falcon();
        args.as_object_mut().unwrap().remove("system");
        let t = Template::of_args(&args).unwrap();
        let req = request(&[(Role::System, "s"), (Role::User, "hi")]);
        assert!(t.refuses(&req).unwrap().contains("system message"));
    }

    #[test]
    fn driver_args_are_refused_by_name() {
        let refused = |args: Value| Template::of_args(&args).unwrap_err();
        assert!(refused(json!({})).contains("driver_args.stop"));
        assert!(refused(json!({"stop": "s", "bos": "x"})).contains("`bos`"));
        assert!(refused(json!({"stop": "s", "strip": "x"})).contains("driver_args.strip"));
        assert!(refused(json!({"stop": "s", "strip": true})).contains("all three"));
        assert!(refused(json!({"stop": "s", "user": "{}"})).contains("all three"));
        assert!(refused(json!({"stop": "s", "user": "{} {}"})).contains("driver_args.user"));
        assert!(refused(json!({"stop": "s", "user": "x"})).contains("driver_args.user"));
        assert!(refused(json!([1])).contains("table"));
        let t = Template::of_args(&json!({"stop": "a", "end": "b"})).unwrap();
        assert_eq!(t.stop_ids(|s| (s == "a").then_some(1)), {
            Err("this tokenizer has no `b`, which `driver_args` names a stop".into())
        });
    }
}
