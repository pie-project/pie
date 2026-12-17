//! A template that writes every message by its role's pattern: text with one
//! `{}` where the message goes. The patterns are the route's
//! `args`; a route that states none has no chat template and
//! serves completions alone.
//!
//! Where an output's thinking or tool calls would be read, there is
//! nothing: these templates write neither.

use crate::args::{Args, one_of};
use crate::vision::Vision;
use crate::{ChatRequest, Message, Part, Role, ToolChoice};
use inferlet::pieces::Pieces;
use serde_json::{Value, json};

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
                "`args.{knob}` is a pattern with one `{{}}` where the message goes, not \
                 {text:?}"
            )),
        }
    }
}

/// How a chat is written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chat {
    /// What opens the conversation, ahead of its first message.
    pub open: String,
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
    /// A user's pictures are written ahead of all the turn's text, wherever
    /// the client put them (`pictures = "first"`); otherwise they are refused.
    pub pictures: bool,
}

/// The template as `args` state it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    /// `None` for a model with no chat template.
    pub chat: Option<Chat>,
    /// The literals of the tokens that end the model's turn.
    pub stops: Vec<String>,
    /// How the release reads a picture; `None` refuses one.
    pub vision: Option<Vision>,
}

/// A release's knobs, and how it reads a picture.
#[derive(Clone, Copy)]
struct Release {
    knobs: fn() -> Value,
    vision: fn() -> Option<Vision>,
}

/// A format's name, and what it reads as.
type Named = (&'static str, Release);

/// A release that reads no pictures.
const fn plain(knobs: fn() -> Value) -> Release {
    Release {
        knobs,
        vision: || None,
    }
}

/// What `args.format` names: the knobs a chat release states.
const FORMATS: &[Named] = &[
    (
        "phi4",
        plain(|| {
            json!({
                "system": "<|im_start|>system<|im_sep|>{}<|im_end|>",
                "user": "<|im_start|>user<|im_sep|>{}<|im_end|>",
                "assistant": "<|im_start|>assistant<|im_sep|>{}<|im_end|>",
                "cue": "<|im_start|>assistant<|im_sep|>",
                "stop": "<|im_end|>",
                "end": "<|endoftext|>",
            })
        }),
    ),
    (
        "phi4_mini",
        plain(|| {
            json!({
                "system": "<|system|>{}<|end|>",
                "user": "<|user|>{}<|end|>",
                "assistant": "<|assistant|>{}<|end|>",
                "cue": "<|assistant|>",
                "stop": "<|end|>",
                "end": "<|endoftext|>",
            })
        }),
    ),
    (
        "falcon",
        plain(|| {
            json!({
                "system": "{}",
                "user": "\n\nUser: {}",
                "assistant": "\n\nAssistant: {}",
                "cue": "\n\nAssistant:",
                "stop": "<|endoftext|>",
                "strip": true,
                "squeeze": true,
            })
        }),
    ),
    (
        "paddleocr_vl",
        Release {
            knobs: || {
                json!({
                    "open": "<|begin_of_sentence|>",
                    "system": "{}\n",
                    "user": "User: {}\n",
                    "assistant": "Assistant:\n{}</s>",
                    "cue": "Assistant:\n",
                    "stop": "</s>",
                    "pictures": "first",
                })
            },
            vision: || Some(Vision::paddleocr()),
        },
    ),
    (
        "unlimited_ocr",
        Release {
            knobs: || {
                json!({
                    "open": "<｜begin▁of▁sentence｜>",
                    "user": "{}",
                    "assistant": "{}<｜end▁of▁sentence｜>",
                    "cue": "",
                    "stop": "<｜end▁of▁sentence｜>",
                    "pictures": "first",
                })
            },
            vision: || Some(Vision::unlimited_ocr()),
        },
    ),
    (
        "granite_docling",
        Release {
            knobs: || {
                json!({
                    "system": "<|start_of_role|>system<|end_of_role|>{}<|end_of_text|>\n",
                    "user": "<|start_of_role|>user<|end_of_role|>{}<|end_of_text|>\n",
                    "assistant": "<|start_of_role|>assistant<|end_of_role|>{}<|end_of_text|>\n",
                    "cue": "<|start_of_role|>assistant<|end_of_role|>",
                    "stop": "<|end_of_text|>",
                    "pictures": "first",
                })
            },
            vision: || Some(Vision::granite_docling()),
        },
    ),
];

impl Template {
    /// The knobs of the `format` stated, if any, each under the one stated
    /// for itself. `user`, `assistant` and `cue` are stated together or not
    /// at all; what this driver does not read is refused by name.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let mut args = Args::of("turns", args)?;
        let release = args.stated_format(FORMATS)?;
        let vision = release.and_then(|release| (release.vision)());
        let format = release.map(|release| (release.knobs)());
        let mut knob = |key: &'static str| {
            let of_format = || format.as_ref()?.get(key).cloned();
            args.take(key).or_else(of_format)
        };
        let mut text = |key| match knob(key) {
            None => Ok(None),
            Some(Value::String(text)) => Ok(Some(text)),
            Some(value) => Err(format!("`args.{key}` is a string, not {value}")),
        };
        let (open, cue) = (text("open")?, text("cue")?);
        let (stop, end) = (text("stop")?, text("end")?);
        let mut pattern = |key| text(key)?.map(|text| Pattern::of(key, &text)).transpose();
        let (system, user) = (pattern("system")?, pattern("user")?);
        let assistant = pattern("assistant")?;
        let mut flag = |key| match knob(key) {
            None => Ok(None),
            Some(Value::Bool(flag)) => Ok(Some(flag)),
            Some(value) => Err(format!("`args.{key}` is a boolean, not {value}")),
        };
        let (strip, squeeze) = (flag("strip")?, flag("squeeze")?);
        let pictures = match knob("pictures") {
            None => None,
            Some(value) if value == "first" => Some(true),
            Some(value) => {
                return Err(format!("`args.pictures` is \"first\", not {value}"));
            }
        };
        args.finish()?;
        let stop = stop.ok_or_else(|| {
            format!(
                "the turns driver needs `args.format`, {}, or for a model with no chat \
                 template `args.stop`, the token that ends its text",
                one_of(FORMATS)
            )
        })?;
        let chat = match (user, assistant, cue) {
            (Some(user), Some(assistant), Some(cue)) => Some(Chat {
                open: open.unwrap_or_default(),
                system,
                user,
                assistant,
                cue,
                strip: strip.unwrap_or(false),
                squeeze: squeeze.unwrap_or(false),
                pictures: pictures.unwrap_or(false),
            }),
            (None, None, None)
                if open.is_none()
                    && system.is_none()
                    && strip.is_none()
                    && squeeze.is_none()
                    && pictures.is_none() =>
            {
                None
            }
            _ => {
                return Err(
                    "the turns driver writes a chat by `args`' `user`, `assistant` and \
                     `cue`: state all three, or none of the chat's knobs for a model with no \
                     chat template"
                        .into(),
                );
            }
        };
        Ok(Self {
            chat,
            stops: std::iter::once(stop).chain(end).collect(),
            vision,
        })
    }

    /// The stops' ids, by `id`.
    pub fn stop_ids(&self, id: impl Fn(&str) -> Option<u32>) -> Result<Vec<u32>, String> {
        self.stops
            .iter()
            .map(|literal| {
                id(literal).ok_or_else(|| {
                    format!("this tokenizer has no `{literal}`, which `args` names a stop")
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
            } else if !m.images.is_empty() && !(chat.pictures && m.role == Role::User) {
                Some("this model's template writes no pictures".to_string())
            } else {
                None
            }
        })
    }
}

impl Chat {
    /// The conversation and the cue, each picture by `picture`. A turn may
    /// open on plain text, so no message's end is marked ([`Pieces::close`]).
    pub fn write(
        &self,
        req: &ChatRequest,
        mut picture: impl FnMut(&mut Pieces, &[u8]) -> Result<(), String>,
    ) -> Result<Pieces, String> {
        let mut pieces = Pieces::new();
        pieces.control(&self.open);
        for m in &req.messages {
            let (pattern, squeeze) = match m.role {
                Role::System => (self.system.as_ref(), false),
                Role::User => (Some(&self.user), self.squeeze),
                Role::Assistant => (Some(&self.assistant), self.squeeze),
                Role::Tool => (None, false),
            };
            // A role with no pattern was refused ([`Template::refuses`]).
            let Some(pattern) = pattern else { continue };
            let said = text(m);
            let text = if self.strip { said.trim() } else { &said };
            pieces.control(&pattern.before);
            for bytes in &m.images {
                picture(&mut pieces, bytes)?;
            }
            if squeeze {
                pieces.data(&text.replace("\n\n", "\n"));
            } else {
                pieces.data(text);
            }
            pieces.control(&pattern.after);
        }
        pieces.control(&self.cue);
        Ok(pieces)
    }
}

/// A message's text, its parts one after another with nothing between, as
/// the templates write them.
fn text(m: &Message) -> String {
    m.parts
        .iter()
        .filter_map(|part| match part {
            Part::Text(text) => Some(text.as_str()),
            Part::Image(_) => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Message;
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
            t.chat.unwrap().write(&req, |_, _| Ok(())).unwrap().text(),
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
    fn pictures_lead_a_turn_where_the_template_writes_them_and_else_are_refused() {
        let mut m = Message::text(Role::User, "a");
        m.push_image(vec![7]);
        m.push_text("b");
        let req = ChatRequest::new(vec![m]);
        let mut args = falcon();
        let blind = Template::of_args(&args).unwrap();
        assert!(blind.refuses(&req).unwrap().contains("pictures"));
        args["pictures"] = json!("first");
        args["open"] = json!("<s>");
        let t = Template::of_args(&args).unwrap();
        assert_eq!(t.refuses(&req), None);
        let written = t.chat.unwrap().write(&req, |p, bytes| {
            p.control(&format!("[{}]", bytes[0]));
            Ok(())
        });
        assert_eq!(written.unwrap().text(), "<s>\n\nUser: [7]ab\n\nAssistant:");
    }

    #[test]
    fn args_are_refused_by_name() {
        let refused = |args: Value| Template::of_args(&args).unwrap_err();
        assert!(refused(json!({})).contains("args.stop"));
        assert!(refused(json!({"stop": "s", "bos": "x"})).contains("`bos`"));
        assert!(refused(json!({"stop": "s", "strip": "x"})).contains("args.strip"));
        assert!(refused(json!({"stop": "s", "strip": true})).contains("all three"));
        assert!(refused(json!({"stop": "s", "user": "{}"})).contains("all three"));
        assert!(refused(json!({"stop": "s", "user": "{} {}"})).contains("args.user"));
        assert!(refused(json!({"stop": "s", "user": "x"})).contains("args.user"));
        assert!(refused(json!({"stop": "s", "open": "x"})).contains("all three"));
        assert!(refused(json!({"stop": "s", "pictures": true})).contains("args.pictures"));
        assert!(refused(json!([1])).contains("table"));
        let t = Template::of_args(&json!({"stop": "a", "end": "b"})).unwrap();
        assert_eq!(t.stop_ids(|s| (s == "a").then_some(1)), {
            Err("this tokenizer has no `b`, which `args` names a stop".into())
        });
    }
}
