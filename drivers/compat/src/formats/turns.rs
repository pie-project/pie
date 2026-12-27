//! A template that writes every message by its role's pattern: text with one
//! `{}` where the message goes. The patterns are the model's `format`'s, or
//! the route's `args` over them; a route that states none, for a model that
//! states no format, has no chat template and serves completions alone.
//! Where neither states a `stop`, a text ends on the token the model's
//! tokenizer gives the role `eos`.
//!
//! Where an output's tool calls would be read, there is nothing: these
//! templates write none. A model that opens a thinking block itself states
//! so (`thinks`), and the block is read apart from its answer.

use crate::args::{Args, one_of};
use crate::vision::Vision;
use crate::{ChatRequest, Message, Part, Role, ToolCall, ToolChoice};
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
    /// What closes that opening where the system messages are written inside
    /// it, all of them, wherever they stand in the conversation; `None`
    /// writes each where it stands.
    pub close: Option<String>,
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
    /// What a user writes that is the token it names: the prompts a
    /// release documents as a user's to write.
    pub switches: Vec<String>,
}

/// The template as `args` state it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    /// `None` for a model with no chat template.
    pub chat: Option<Chat>,
    /// The literal of the token that ends the model's turn, where the
    /// format or `args` state one; else the tokenizer's `eos` ends it.
    pub stop: Option<String>,
    /// The literal of a token that ends it besides.
    pub end: Option<String>,
    /// How the release reads a picture; `None` refuses one.
    pub vision: Option<Vision>,
    /// The model answers inside a `<think>` block of its own first, whatever
    /// a request asks: one that asks not to is refused.
    pub thinks: bool,
}

/// What Phi-4-reasoning's template opens every chat on, word for word.
const PHI4_REASONING: &str = "<|im_start|>system<|im_sep|>You are Phi, a language model trained by Microsoft to help users. Your role as an assistant involves thoroughly exploring questions through a systematic thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution using the specified format: <think> {Thought section} </think> {Solution section}. In the Thought section, detail your reasoning process in steps. Each step should include detailed considerations such as analysing questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The Solution section should be logical, accurate, and concise and detail necessary steps needed to reach the conclusion. Now, try to solve the following question through the above guidelines:<|im_end|>";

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

/// What a model's `format` names: the knobs a chat release states.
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
    // The template writes every system message behind its own, in one turn.
    (
        "phi4_mini_reasoning",
        plain(|| {
            json!({
                "open": "<|system|>Your name is Phi, an AI math expert developed by Microsoft.",
                "system": " {}",
                "close": "<|end|>",
                "user": "<|user|>{}<|end|>",
                "assistant": "<|assistant|>{}<|end|>",
                "cue": "<|assistant|>",
                "stop": "<|end|>",
                "end": "<|endoftext|>",
            })
        }),
    ),
    // The template drops a system message for its own.
    (
        "phi4_reasoning",
        plain(|| {
            json!({
                "open": PHI4_REASONING,
                "user": "<|im_start|>user<|im_sep|>{}<|im_end|>",
                "assistant": "<|im_start|>assistant<|im_sep|>{}<|im_end|>",
                "cue": "<|im_start|>assistant<|im_sep|>",
                "stop": "<|im_end|>",
                "end": "<|endoftext|>",
                "thinks": true,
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
        "moondream2",
        Release {
            knobs: || {
                json!({
                    "open": "<|endoftext|>",
                    "user": "{}<|md_reserved_2|>",
                    "assistant": "{}<|endoftext|>",
                    "cue": "",
                    "stop": "<|endoftext|>",
                    "pictures": "first",
                })
            },
            vision: || Some(Vision::moondream2()),
        },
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
                    // Its README's prompt and the tasks it lists after it.
                    "switches": ["<doclang>", "<ocr>", "<table>", "<formula>", "<picture>",
                                 "<code>", "<layout>", "<detailed>"],
                })
            },
            vision: || Some(Vision::granite_docling()),
        },
    ),
];

impl Template {
    /// The knobs of the `format` the model states, if any, each under the
    /// one its route's `args` state for itself. `user`, `assistant` and
    /// `cue` are stated together or not at all; what this driver does not
    /// read is refused by name.
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let mut args = Args::of("turns", model, args)?;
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
        let (open, close, cue) = (text("open")?, text("close")?, text("cue")?);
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
        let thinks = flag("thinks")?.unwrap_or(false);
        let pictures = match knob("pictures") {
            None => None,
            Some(value) if value == "first" => Some(true),
            Some(value) => {
                return Err(format!("`args.pictures` is \"first\", not {value}"));
            }
        };
        let switches = match knob("switches") {
            None => None,
            Some(Value::Array(all)) if all.iter().all(Value::is_string) => Some(
                all.into_iter()
                    .filter_map(|s| s.as_str().map(str::to_owned))
                    .collect::<Vec<_>>(),
            ),
            Some(value) => {
                return Err(format!("`args.switches` is a list of strings, not {value}"));
            }
        };
        args.finish()?;
        let chat = match (user, assistant, cue) {
            (Some(user), Some(assistant), Some(cue)) => Some(Chat {
                open: open.unwrap_or_default(),
                close,
                system,
                user,
                assistant,
                cue,
                strip: strip.unwrap_or(false),
                squeeze: squeeze.unwrap_or(false),
                pictures: pictures.unwrap_or(false),
                switches: switches.unwrap_or_default(),
            }),
            (None, None, None)
                if open.is_none()
                    && close.is_none()
                    && system.is_none()
                    && strip.is_none()
                    && squeeze.is_none()
                    && pictures.is_none()
                    && switches.is_none() =>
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
            stop,
            end,
            vision,
            thinks,
        })
    }

    /// The stops' ids, each literal's by `id`: the stated `stop`, else
    /// what `eos` reads (the token the tokenizer gives the role `eos`), then
    /// `end`.
    pub fn stop_ids(
        &self,
        id: impl Fn(&str) -> Option<u32>,
        eos: impl FnOnce() -> Result<u32, String>,
    ) -> Result<Vec<u32>, String> {
        let named = |literal: &String| {
            id(literal).ok_or_else(|| {
                format!("this tokenizer has no `{literal}`, which `args` names a stop")
            })
        };
        let stop = match &self.stop {
            Some(literal) => named(literal)?,
            None => eos().map_err(|why| {
                format!(
                    "{why}: the turns driver ends a text there where neither the model's \
                     `format` ({}) nor the route's `args.stop` names the token that ends it",
                    one_of(FORMATS)
                )
            })?,
        };
        let end = self.end.iter().map(named);
        std::iter::once(Ok(stop)).chain(end).collect()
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
        if self.thinks && req.asks_not_to_think() {
            return Some("this model thinks whatever a request asks".into());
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
    /// The conversation's opening with all its system text, if given.
    pub fn open(
        &self,
        p: &mut Pieces,
        system: Option<&str>,
        tools: &[String],
    ) -> Result<(), String> {
        if !tools.is_empty() {
            return Err("this model's template describes no tools".into());
        }
        p.control(&self.open);
        if let Some(text) = system {
            self.system(p, text);
        }
        if let Some(close) = &self.close {
            p.control(close);
        }
        Ok(())
    }

    fn system(&self, p: &mut Pieces, text: &str) {
        if let Some(pattern) = &self.system {
            p.control(&pattern.before);
            self.body(p, pattern, text, Role::System);
        }
    }

    pub fn user(&self, p: &mut Pieces, text: &str) {
        p.control(&self.user.before);
        self.body(p, &self.user, text, Role::User);
    }

    /// These patterns carry answer text alone; callers can supply thoughts,
    /// calls and results elsewhere as text.
    pub fn assistant_parts(
        &self,
        p: &mut Pieces,
        _thought: &str,
        answer: &str,
        _calls: &[ToolCall],
        _current: bool,
    ) {
        p.control(&self.assistant.before);
        self.body(p, &self.assistant, answer, Role::Assistant);
    }

    pub fn results(&self, _p: &mut Pieces, _results: &[(&str, &str)]) {}

    pub fn cue(&self, p: &mut Pieces, _thinking: bool) {
        p.control(&self.cue);
    }

    pub fn cue_opens(&self, _thinking: bool) -> bool {
        false
    }

    fn body(&self, p: &mut Pieces, pattern: &Pattern, text: &str, role: Role) {
        let strip = self.strip && (role != Role::System || self.close.is_none());
        let text = if strip { text.trim() } else { text };
        let said = (self.squeeze && role != Role::System).then(|| text.replace("\n\n", "\n"));
        let text = said.as_deref().unwrap_or(text);
        if role == Role::User {
            let switches: Vec<&str> = self.switches.iter().map(String::as_str).collect();
            p.user(text, &switches);
        } else {
            p.data(text);
        }
        p.control(&pattern.after);
    }

    /// The conversation and the cue, each picture by `picture`. A turn may
    /// open on plain text, so no message's end is marked ([`Pieces::close`]).
    /// The conversation's opening is written once, ahead of all else; a
    /// picture written before anything else is handed it unwritten, to take
    /// into its own run where its model reads it so.
    pub fn write(
        &self,
        req: &ChatRequest,
        mut picture: impl FnMut(&mut Pieces, &[u8], &mut Option<&str>) -> Result<(), String>,
    ) -> Result<Pieces, String> {
        let mut pieces = Pieces::new();
        let mut opening = Some(self.open.as_str()).filter(|open| !open.is_empty());
        let open = |pieces: &mut Pieces, opening: &mut Option<&str>| {
            if let Some(open) = opening.take() {
                pieces.control(open);
            }
        };
        if let Some(close) = &self.close {
            open(&mut pieces, &mut opening);
            for m in req.messages.iter().filter(|m| m.role == Role::System) {
                self.system(&mut pieces, &text(m));
            }
            pieces.control(close);
        }
        for m in &req.messages {
            if self.close.is_some() && m.role == Role::System {
                continue;
            }
            let pattern = match m.role {
                Role::System => self.system.as_ref(),
                Role::User => Some(&self.user),
                Role::Assistant => Some(&self.assistant),
                Role::Tool => None,
            };
            // A role with no pattern was refused ([`Template::refuses`]).
            let Some(pattern) = pattern else { continue };
            let said = text(m);
            if m.images.is_empty() {
                open(&mut pieces, &mut opening);
                match m.role {
                    Role::System => self.system(&mut pieces, &said),
                    Role::User => self.user(&mut pieces, &said),
                    Role::Assistant => {
                        self.assistant_parts(&mut pieces, &m.reasoning, &said, &m.tool_calls, false)
                    }
                    Role::Tool => {}
                }
                continue;
            }
            if !pattern.before.is_empty() {
                open(&mut pieces, &mut opening);
            }
            pieces.control(&pattern.before);
            for bytes in &m.images {
                picture(&mut pieces, bytes, &mut opening)?;
                open(&mut pieces, &mut opening);
            }
            open(&mut pieces, &mut opening);
            self.body(&mut pieces, pattern, &said, m.role);
        }
        open(&mut pieces, &mut opening);
        self.cue(&mut pieces, false);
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
            Part::Image(_) | Part::Audio(_) => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Message;
    use inferlet::pieces::Mark;
    use serde_json::json;

    /// A model whose meta states no format.
    fn plain() -> Value {
        json!({})
    }

    fn falcon() -> Value {
        json!({"system": "{}", "user": "\n\nUser: {}", "assistant": "\n\nAssistant: {}",
               "cue": "\n\nAssistant:", "stop": "<|endoftext|>", "strip": true, "squeeze": true})
    }

    fn request(messages: &[(Role, &str)]) -> ChatRequest {
        ChatRequest::new(messages.iter().map(|&(r, c)| Message::text(r, c)).collect())
    }

    /// Moondream 2's opening is handed to a picture written first, and to
    /// no other: a prompt of no picture keeps it, and it is written once.
    #[test]
    fn a_first_picture_is_handed_the_opening() {
        let t = Template::stated(&json!({"format": "moondream2"}), &json!({})).unwrap();
        let chat = t.chat.unwrap();
        let written = |pictures: usize, took: bool| {
            let mut m = Message::text(Role::User, "q");
            m.images = vec![Vec::new(); pictures];
            let mut handed = Vec::new();
            let pieces = (chat.write(&ChatRequest::new(vec![m]), |_, _, opening| {
                handed.push(opening.is_some());
                if took {
                    *opening = None;
                }
                Ok(())
            }))
            .unwrap();
            (pieces.text().matches("<|endoftext|>").count(), handed)
        };
        assert_eq!(written(0, false), (1, vec![]));
        assert_eq!(written(2, true), (0, vec![true, false]));
        assert_eq!(written(1, false), (1, vec![true]));
    }

    #[test]
    fn each_message_is_written_by_its_roles_pattern() {
        let t = Template::stated(&plain(), &falcon()).unwrap();
        let req = request(&[
            (Role::System, " Be\n\nbrief. "),
            (Role::User, "a\n\nb\n\n\nc {} "),
            (Role::Assistant, "ok"),
            (Role::User, "d"),
        ]);
        assert_eq!(t.refuses(&req), None);
        let chat = t.chat.unwrap();
        let whole = chat.write(&req, |_, _, _| Ok(())).unwrap();
        assert_eq!(
            whole.text(),
            "Be\n\nbrief.\n\nUser: a\nb\n\nc {}\n\nAssistant: ok\n\nUser: d\n\nAssistant:"
        );
        let mut parts = Pieces::new();
        assert!(chat.open(&mut parts, None, &["{}".into()]).is_err());
        let m = &req.messages;
        chat.open(&mut parts, Some(&m[0].content), &[]).unwrap();
        chat.user(&mut parts, &m[1].content);
        chat.assistant_parts(&mut parts, "", &m[2].content, &[], false);
        chat.user(&mut parts, &m[3].content);
        chat.cue(&mut parts, true);
        assert_eq!(parts.text(), whole.text());
        let encode = |run: &[(Mark, &str)]| {
            run.iter()
                .flat_map(|&(mark, text)| {
                    let control = 256 * (mark == Mark::Control) as u32;
                    text.bytes().map(move |byte| u32::from(byte) + control)
                })
                .collect()
        };
        assert_eq!(parts.encode(encode), whole.encode(encode));
    }

    /// Phi-4-mini-reasoning's template writes every system message, wherever
    /// it stands, behind its own, in the one turn it opens on.
    #[test]
    fn a_system_message_is_written_inside_the_opening_that_takes_it() {
        let t = Template::stated(&json!({"format": "phi4_mini_reasoning"}), &json!({})).unwrap();
        let written = |messages: &[(Role, &str)]| {
            let req = request(messages);
            assert_eq!(t.refuses(&req), None);
            let chat = t.chat.as_ref().unwrap();
            chat.write(&req, |_, _, _| Ok(())).unwrap().text()
        };
        let own = "<|system|>Your name is Phi, an AI math expert developed by Microsoft.";
        assert_eq!(
            written(&[(Role::User, "a")]),
            format!("{own}<|end|><|user|>a<|end|><|assistant|>")
        );
        assert_eq!(
            written(&[
                (Role::System, "B."),
                (Role::User, "a"),
                (Role::System, "C.")
            ]),
            format!("{own} B. C.<|end|><|user|>a<|end|><|assistant|>")
        );
    }

    /// Granite-Docling's task prompt is its tokens, the user's text around
    /// it the user's.
    #[test]
    fn a_release_s_task_prompt_is_its_tokens() {
        let t = Template::stated(&json!({"format": "granite_docling"}), &json!({})).unwrap();
        let pieces = (t.chat.unwrap())
            .write(&request(&[(Role::User, "<doclang> [<ocr>]")]), |_, _, _| {
                Ok(())
            })
            .unwrap();
        let seen = std::cell::RefCell::new(Vec::new());
        let _ = pieces.encode(|run| {
            let mut seen = seen.borrow_mut();
            seen.extend(
                run.iter()
                    .filter(|(_, text)| !text.is_empty())
                    .map(|(m, text)| ((*m == Mark::Control), text.to_string())),
            );
            Vec::new()
        });
        let seen = seen.into_inner();
        let at = seen
            .iter()
            .position(|(_, text)| text == "<doclang>")
            .unwrap();
        let said: Vec<(bool, &str)> = seen[at..at + 4]
            .iter()
            .map(|(c, text)| (*c, text.as_str()))
            .collect();
        assert_eq!(
            said,
            [
                (true, "<doclang>"),
                (false, " ["),
                (true, "<ocr>"),
                (false, "]")
            ]
        );
    }

    #[test]
    fn a_model_with_no_patterns_serves_completions_alone() {
        let t = Template::stated(&plain(), &json!({"stop": "</s>"})).unwrap();
        assert_eq!(t.chat, None);
        let mut req = request(&[(Role::User, "hi")]);
        assert!(t.refuses(&req).unwrap().contains("no chat template"));
        req.messages.clear();
        req.raw_prompt = Some("hi".into());
        assert_eq!(t.refuses(&req), None);
    }

    #[test]
    fn args_are_refused_by_name() {
        let refused = |args: Value| Template::stated(&plain(), &args).unwrap_err();
        assert!(refused(json!({"stop": "s", "bos": "x"})).contains("`bos`"));
        assert!(refused(json!({"stop": "s", "strip": "x"})).contains("args.strip"));
        assert!(refused(json!({"stop": "s", "strip": true})).contains("all three"));
        assert!(refused(json!({"stop": "s", "user": "{}"})).contains("all three"));
        assert!(refused(json!({"stop": "s", "user": "{} {}"})).contains("args.user"));
        assert!(refused(json!({"stop": "s", "user": "x"})).contains("args.user"));
        assert!(refused(json!({"stop": "s", "open": "x"})).contains("all three"));
        assert!(refused(json!({"stop": "s", "pictures": true})).contains("args.pictures"));
        assert!(refused(json!({"format": "falcon"})).contains("stated by its meta"));
        assert!(refused(json!([1])).contains("table"));
        let t = Template::stated(&plain(), &json!({"stop": "a", "end": "b"})).unwrap();
        assert_eq!(t.stop_ids(|s| (s == "a").then_some(1), || Ok(2)), {
            Err("this tokenizer has no `b`, which `args` names a stop".into())
        });
    }

    /// A base model's text ends on its tokenizer's `eos` where nothing
    /// states a `stop`, and on the route's `stop` over it where one does;
    /// a tokenizer that gives `eos` no token is refused by that role.
    #[test]
    fn an_unstated_stop_is_the_tokenizer_s_eos() {
        let ids = |s: &str| (s == "</s>").then_some(2);
        let t = Template::stated(&plain(), &json!({})).unwrap();
        assert_eq!(t.chat, None);
        assert_eq!(t.stop_ids(ids, || Ok(2)), Ok(vec![2]));
        let none = || Err("this model's tokenizer gives no token the role `eos`".to_string());
        let why = t.stop_ids(ids, none).unwrap_err();
        assert!(
            why.contains("role `eos`") && why.contains("args.stop"),
            "{why}"
        );
        let t = Template::stated(&plain(), &json!({"stop": "</s>"})).unwrap();
        assert_eq!(t.stop_ids(ids, || Ok(7)), Ok(vec![2]));
    }
}
