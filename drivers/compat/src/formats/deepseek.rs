//! The DeepSeek turn protocol as the host's template writes it, token for
//! token: a conversation opened on `<｜begin▁of▁sentence｜>`, the system
//! prompt and the tool instructions as bare text after it, turns marked
//! `<｜User｜>` and `<｜Assistant｜>`, an assistant turn closed by
//! `<｜end▁of▁sentence｜>` with its reasoning dropped, tool results each in
//! its own `<｜tool▁outputs▁begin｜>` block, calls written as
//! `<｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME` and a fenced JSON body.
//!
//! Where the host's template wrote nothing of its own it fell back to the
//! generic ones, and so does this: an assistant turn's past calls are
//! written `<tool_call>{"name": …, "arguments": …}</tool_call>`, and the
//! cue without thinking is the cue.
//!
//! Its text goes through the model's own `encode`, as the host's template
//! did, so a prompt is the same tokens it was.

pub mod demux;

pub mod prompt;

use crate::Effort;
use crate::args::Args;
use serde_json::Value;

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
const SYSTEM: &str = "<｜System｜>";
pub const TOOL_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
pub const TOOL_CALLS_END: &str = "<｜tool▁calls▁end｜>";
pub const TOOL_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
pub const TOOL_CALL_END: &str = "<｜tool▁call▁end｜>";
pub const TOOL_SEP: &str = "<｜tool▁sep｜>";
const JSON_OPEN: &str = "\n```json\n";
const JSON_CLOSE: &str = "\n```";

/// The reference template's tool instructions, word for word.
const TOOLS_HEAD: &str = "You are a helpful assistant with tool calling capabilities. When a tool call is needed, you MUST use the following format to issue the call:\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>FUNCTION_NAME\n```json\n{\"param1\": \"value1\", \"param2\": \"value2\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>\n\nMake sure the JSON is valid.\n\n## Tools\n\n### Function\n\nYou have the following functions available:\n\n";

/// What V4 opens a thinking request at the most effort on, word for word.
const MOST_EFFORT: &str = "Reasoning Effort: Absolute maximum with no shortcuts permitted.\nYou MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\nExplicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";

/// The JSON value production of a tool grammar, as the host's.
const JSON_GRAMMAR: &str = r#"json-object ::= "{" ws (json-members ws)? "}"
json-members ::= json-pair (ws "," ws json-pair)*
json-pair ::= json-string ws ":" ws json-value
json-value ::= json-string | json-number | json-object | json-array | "true" | "false" | "null"
json-string ::= "\"" json-chars "\""
json-chars ::= json-char*
json-char ::= [^"\\\x00-\x1f] | "\\" ["\\/bfnrt] | "\\u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]
json-number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
json-array ::= "[" ws (json-value (ws "," ws json-value)* ws)? "]"
ws ::= [ \t\n\r]{0,20}
"#;

/// The special tokens the protocol marks turns, blocks and results with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Specials {
    pub bos: u32,
    pub user: u32,
    pub assistant: u32,
    pub end_of_sentence: u32,
    /// `<｜System｜>`, `None` where the tokenizer lacks it (before V4.1).
    pub system: Option<u32>,
    /// `<|EOT|>`, a second stop, `None` where the tokenizer lacks it (R1's
    /// Llama distills, R1-0528-Qwen3-8B): turns close on the first alone.
    pub end_of_turn: Option<u32>,
    /// `<think>` and `</think>`, `None` where the tokenizer has neither
    /// (DeepSeek-V3's): the model then reasons in no block.
    pub think: Option<(u32, u32)>,
    /// The result markers, `None` where the tokenizer lacks the tool
    /// tokens (R1's distills): the model then calls no tools, as the host's
    /// template had it.
    pub tools: Option<ToolMarkers>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolMarkers {
    pub outputs_begin: u32,
    pub outputs_end: u32,
    pub output_begin: u32,
    pub output_end: u32,
}

/// Every tool token the protocol writes or the model calls with: a
/// tokenizer without all of them cannot hold a tool turn.
const TOOL_TOKENS: [&str; 9] = [
    TOOL_CALLS_BEGIN,
    TOOL_CALLS_END,
    TOOL_CALL_BEGIN,
    TOOL_CALL_END,
    TOOL_SEP,
    "<｜tool▁outputs▁begin｜>",
    "<｜tool▁outputs▁end｜>",
    "<｜tool▁output▁begin｜>",
    "<｜tool▁output▁end｜>",
];

impl Specials {
    /// Found by their literals through `id` (the model's: [`Specials::of_model`]).
    pub fn find(id: impl Fn(&str) -> Option<u32>) -> Result<Self, String> {
        let tools = TOOL_TOKENS
            .iter()
            .map(|literal| id(literal))
            .collect::<Option<Vec<u32>>>()
            .map(|ids| ToolMarkers {
                outputs_begin: ids[5],
                outputs_end: ids[6],
                output_begin: ids[7],
                output_end: ids[8],
            });
        // One of the two alone marks no block: refused by the other's name.
        let has_think = id(THINK_OPEN).is_some() || id(THINK_CLOSE).is_some();
        let end_of_turn = id("<|EOT|>");
        let system = id(SYSTEM);
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the DeepSeek driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        let think = if has_think {
            Some((id(THINK_OPEN)?, id(THINK_CLOSE)?))
        } else {
            None
        };
        Ok(Self {
            bos: id("<｜begin▁of▁sentence｜>")?,
            user: id("<｜User｜>")?,
            assistant: id("<｜Assistant｜>")?,
            end_of_sentence: id("<｜end▁of▁sentence｜>")?,
            system,
            end_of_turn,
            think,
            tools,
        })
    }

    pub fn of_model() -> Result<Self, String> {
        Self::find(inferlet::tokenizer::token_id)
    }

    /// The tokens that end the model's turn.
    pub fn stops(&self) -> Vec<u32> {
        [Some(self.end_of_sentence), self.end_of_turn]
            .into_iter()
            .flatten()
            .collect()
    }
}

/// How a release's generation cue ends, past `<｜Assistant｜>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThinkCue {
    /// With nothing: the model opens a block of its own, or reasons in none
    /// (DeepSeek-V3, R1-0528).
    #[default]
    None,
    /// Inside an open `<think>\n`, whatever the request asks (DeepSeek-R1
    /// and its distills). After a tool result the release writes no cue.
    Open,
    /// `<think>` for a request that thinks, `</think>` for one that does not
    /// and on every past turn (DeepSeek-V3.1 and later). `default` is for a
    /// request that says neither.
    Switch { default: bool },
}

/// The syntax a release describes and calls tools in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToolSyntax {
    /// V3's and R1's: `function<｜tool▁sep｜>NAME` and the arguments in a
    /// JSON fence.
    #[default]
    V3,
    /// One this driver does not write (V3.1's `NAME<｜tool▁sep｜>ARGS`, the
    /// DSML of V3.2 and later): tools are refused, not written wrong.
    None,
}

/// How a user message that another follows, no answer between them, is
/// written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Unanswered {
    /// As a turn of its own.
    #[default]
    Turn,
    /// As a turn of its own, an empty cue that thinks in none after it
    /// (V3.2).
    Cued,
    /// In one turn with the next, a blank line between them (V4 and
    /// V4.1).
    Joined,
}

/// Where the DeepSeek releases differ, as a route's `args` state it:
/// `{ think_cue, think_default, tools }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Variant {
    pub think_cue: ThinkCue,
    pub tools: ToolSyntax,
    /// A system message opens on `<｜System｜>`, and so does a thinking
    /// request's conversation, on its reasoning effort (V4.1).
    pub system_turn: bool,
    pub unanswered: Unanswered,
    /// A thinking request at the most effort opens on [`MOST_EFFORT`] (V4).
    pub most_effort: bool,
    /// A blank line parts one system message from the next (R1-0528).
    pub systems_apart: bool,
    /// The model opens a thinking block itself, whatever a request asks
    /// (R1-0528's distill).
    pub always_opens: bool,
}

/// What a model's `format` names.
const FORMATS: &[(&str, Variant)] = &[
    ("v3", Variant::of(ThinkCue::None, ToolSyntax::V3)),
    ("r1", Variant::of(ThinkCue::Open, ToolSyntax::V3)),
    ("r1_distill", Variant::of(ThinkCue::Open, ToolSyntax::None)),
    // Its distill: the model opens the block itself.
    (
        "r1_0528",
        Variant {
            systems_apart: true,
            always_opens: true,
            ..Variant::of(ThinkCue::None, ToolSyntax::None)
        },
    ),
    (
        "v32",
        Variant {
            unanswered: Unanswered::Cued,
            ..Variant::of(ThinkCue::Switch { default: true }, ToolSyntax::None)
        },
    ),
    (
        "v4",
        Variant {
            unanswered: Unanswered::Joined,
            most_effort: true,
            ..Variant::of(ThinkCue::Switch { default: true }, ToolSyntax::None)
        },
    ),
    (
        "v41",
        Variant {
            system_turn: true,
            unanswered: Unanswered::Joined,
            ..Variant::of(ThinkCue::Switch { default: true }, ToolSyntax::None)
        },
    ),
];

impl Variant {
    const fn of(think_cue: ThinkCue, tools: ToolSyntax) -> Self {
        Self {
            think_cue,
            tools,
            system_turn: false,
            unanswered: Unanswered::Turn,
            most_effort: false,
            systems_apart: false,
            always_opens: false,
        }
    }

    /// The variant `args` states. What this driver does not read is
    /// refused by name: a key, a value, and a `think_default` missing under
    /// "switch" or stated where nothing reads it.
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let mut args = Args::of("DeepSeek", model, args)?;
        let mut variant = args.format(FORMATS)?;
        let default = match args.take("think_default") {
            None => None,
            Some(value) => Some(
                value
                    .as_bool()
                    .ok_or_else(|| format!("`args.think_default` is a boolean, not {value}"))?,
            ),
        };
        match args.text("think_cue")?.as_deref() {
            None => {}
            Some("none") => variant.think_cue = ThinkCue::None,
            Some("open") => variant.think_cue = ThinkCue::Open,
            Some("switch") if matches!(variant.think_cue, ThinkCue::Switch { .. }) => {}
            Some("switch") => {
                let default = default.ok_or(
                    "`args.think_cue` \"switch\" needs `think_default`: whether a request \
                     that says neither thinks",
                )?;
                variant.think_cue = ThinkCue::Switch { default };
            }
            Some(other) => {
                return Err(format!(
                    "`args.think_cue` is \"none\", \"open\" or \"switch\", not {other:?}"
                ));
            }
        }
        if let Some(stated) = default {
            let ThinkCue::Switch { default } = &mut variant.think_cue else {
                return Err("`args.think_default` is read where `think_cue` is \"switch\"".into());
            };
            *default = stated;
        }
        match args.text("tools")?.as_deref() {
            None => {}
            Some("v3") => variant.tools = ToolSyntax::V3,
            Some("none") => variant.tools = ToolSyntax::None,
            Some(other) => {
                return Err(format!("`args.tools` is \"v3\" or \"none\", not {other:?}"));
            }
        }
        args.finish()?;
        Ok(variant)
    }
}

/// The template over a tokenizer's `encode`.
pub struct Template {
    encode: fn(&str) -> Vec<u32>,
    pub specials: Specials,
    pub variant: Variant,
    /// The tokens that open a thinking block (`<think>` and a newline;
    /// `<think>` alone in a release that switches its cue by it) and
    /// the one that closes it, where the tokenizer has them.
    pub think: Option<(Vec<u32>, u32)>,
}

impl Template {
    /// Refused where `variant`'s cue writes think tokens the tokenizer lacks.
    pub fn new(
        encode: fn(&str) -> Vec<u32>,
        specials: Specials,
        variant: Variant,
    ) -> Result<Self, String> {
        if variant.think_cue != ThinkCue::None && specials.think.is_none() {
            return Err(format!(
                "this model's `think_cue` writes `{THINK_OPEN}`, and its tokenizer has none"
            ));
        }
        if variant.system_turn && specials.system.is_none() {
            return Err(format!(
                "this model's format writes `{SYSTEM}`, and its tokenizer has none"
            ));
        }
        let think = specials.think.map(|(open, close)| {
            let mut opens = vec![open];
            if !matches!(variant.think_cue, ThinkCue::Switch { .. }) {
                opens.extend(encode("\n"));
            }
            (opens, close)
        });
        Ok(Self {
            encode,
            specials,
            variant,
            think,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        (self.encode)(text)
    }

    /// What every sequence the model reads opens on.
    pub fn prefix(&self) -> Vec<u32> {
        vec![self.specials.bos]
    }

    pub fn system(&self, msg: &str) -> Vec<u32> {
        let mark = self.specials.system.filter(|_| self.variant.system_turn);
        mark.into_iter().chain(self.encode(msg)).collect()
    }

    /// The conversation's opening: BOS, [`MOST_EFFORT`] where the release
    /// writes it for `effort`, the system prompt, the tool instructions and
    /// any `further` system messages, their text encoded whole as a release
    /// encodes it; with none of them, nothing ([`Template::first_user`]
    /// opens it).
    pub fn open(
        &self,
        effort: Option<Effort>,
        system: Option<&str>,
        tools: &[String],
        further: &[&str],
    ) -> Vec<u32> {
        let most = self.variant.most_effort && effort == Some(Effort::Xhigh);
        if !most && system.is_none() && tools.is_empty() {
            return Vec::new();
        }
        let mut text = String::from(if most { MOST_EFFORT } else { "" });
        text.push_str(system.unwrap_or_default());
        if !tools.is_empty() && self.calls_tools() {
            text.push_str(&tools_prompt(tools));
        }
        let apart = if self.variant.systems_apart {
            "\n\n"
        } else {
            ""
        };
        text.extend(further.iter().flat_map(|more| [apart, more]));
        let mut tokens = self.prefix();
        tokens.extend(self.system(&text));
        tokens
    }

    /// [`Template::open`] where a system message is a turn: `effort` leads
    /// the first, which a thinking request has with or without a message.
    pub fn open_turns(&self, systems: &[&str], effort: Option<Effort>) -> Vec<u32> {
        let effort = effort.map(|effort| {
            let budget = match effort {
                Effort::Low => 50,
                Effort::Medium => 62,
                Effort::High => 75,
                Effort::Xhigh => 100,
            };
            format!(
                "Reasoning Effort: {budget} (range 1-100, the higher the value, the more \
                 thorough the reasoning)\n\n"
            )
        });
        let (first, further) = match (systems, &effort) {
            ([], None) => return Vec::new(),
            ([], Some(_)) => ("", systems),
            ([first, further @ ..], _) => (*first, further),
        };
        let mut tokens = self.prefix();
        tokens.extend(self.system(&(effort.unwrap_or_default() + first)));
        tokens.extend(further.iter().flat_map(|msg| self.system(msg)));
        tokens
    }

    pub fn first_user(&self, msg: &str) -> Vec<u32> {
        let mut tokens = self.prefix();
        tokens.extend(self.user(msg));
        tokens
    }

    pub fn user(&self, msg: &str) -> Vec<u32> {
        let mut tokens = vec![self.specials.user];
        tokens.extend(self.encode(msg));
        tokens
    }

    /// An assistant turn, its reasoning dropped.
    pub fn assistant(&self, msg: &str) -> Vec<u32> {
        let mut tokens = vec![self.specials.assistant];
        if let (ThinkCue::Switch { .. }, Some((_, close))) =
            (self.variant.think_cue, self.specials.think)
        {
            tokens.push(close);
        }
        // V3's template, whose model reasons in no block, keeps the text.
        let msg = match self.think {
            Some(_) => without_thinking(msg),
            None => msg,
        };
        tokens.extend(self.encode(msg));
        tokens.push(self.specials.end_of_sentence);
        tokens
    }

    /// An assistant turn and its calls, as the generic template writes them.
    pub fn assistant_calls(&self, msg: &str, calls: &[(String, String)]) -> Vec<u32> {
        let mut body = msg.to_string();
        for (name, arguments) in calls {
            if !body.is_empty() {
                body.push('\n');
            }
            body.push_str(&format!(
                "<tool_call>\n{{\"name\": {}, \"arguments\": {}}}\n</tool_call>",
                tojson(&Value::String(name.clone())),
                retojson(arguments)
            ));
        }
        self.assistant(&body)
    }

    /// Whether the model calls tools: in the syntax this driver writes, and
    /// its tokenizer holds the tool tokens.
    pub fn calls_tools(&self) -> bool {
        self.variant.tools == ToolSyntax::V3 && self.specials.tools.is_some()
    }

    /// Tool results, each in its own block; nothing where the model calls
    /// no tools.
    pub fn answers(&self, results: &[String]) -> Vec<u32> {
        let Some(s) = &self.specials.tools else {
            return Vec::new();
        };
        results
            .iter()
            .flat_map(|value| {
                let mut tokens = vec![s.outputs_begin, s.output_begin];
                tokens.extend(self.encode(value));
                tokens.push(s.output_end);
                tokens.push(s.outputs_end);
                tokens
            })
            .collect()
    }

    /// The generation cue, for a request that asks to think, asks not to or
    /// says neither (`asked`), and whether it ends inside an open thinking
    /// block. `answered`: the prompt ends in a tool's result.
    pub fn cue(&self, asked: Option<bool>, answered: bool) -> (Vec<u32>, bool) {
        let assistant = self.specials.assistant;
        match (self.variant.think_cue, &self.think) {
            (ThinkCue::Open, Some(_)) if answered => (Vec::new(), false),
            (ThinkCue::Open, Some((open, _))) => ([&[assistant], open.as_slice()].concat(), true),
            (ThinkCue::Switch { default }, Some((open, close))) => {
                if asked.unwrap_or(default) {
                    ([&[assistant], open.as_slice()].concat(), true)
                } else {
                    (vec![assistant, *close], false)
                }
            }
            _ => (vec![assistant], false),
        }
    }
}

/// An assistant message without its reasoning: what follows the last
/// `</think>`.
fn without_thinking(msg: &str) -> &str {
    match msg.rfind(THINK_CLOSE) {
        Some(at) => &msg[at + THINK_CLOSE.len()..],
        None => msg,
    }
}

fn tools_prompt(tools: &[String]) -> String {
    let mut prompt = String::from(TOOLS_HEAD);
    for tool in tools {
        prompt.push_str("\n```json\n");
        prompt.push_str(tool);
        prompt.push_str("\n```\n");
    }
    prompt
}

/// The tool names as grammar alternatives, `None` with none named.
fn tool_names(tools: &[String]) -> Option<String> {
    let names: Vec<String> = tools
        .iter()
        .filter_map(|tool| {
            let parsed: Value = serde_json::from_str(tool).ok()?;
            let name = parsed
                .get("function")
                .and_then(|function| function.get("name"))
                .or_else(|| parsed.get("name"))?
                .as_str()?;
            Some(format!("\"{name}\""))
        })
        .collect();
    (!names.is_empty()).then(|| names.join(" | "))
}

/// The grammar a forced call is held to: one or more calls to the tools.
pub fn tool_call_grammar(tools: &[String], one: bool) -> Option<String> {
    let alternatives = tool_names(tools)?;
    let more = if one { "" } else { "+" };
    Some(format!(
        r#"root ::= "<｜tool▁calls▁begin｜>" tool-call{more} "<｜tool▁calls▁end｜>"
tool-call ::= "<｜tool▁call▁begin｜>" "function" "<｜tool▁sep｜>" tool-name "\n```json\n" json-object "\n```" "<｜tool▁call▁end｜>"
tool-name ::= {alternatives}
{JSON_GRAMMAR}"#
    ))
}

/// A call's name and arguments from the text between its begin and end.
pub fn parse_call(span: &str) -> Option<(String, String)> {
    let open = span.find(JSON_OPEN)?;
    let header = &span[..open];
    let body = &span[open + JSON_OPEN.len()..];
    let close = body.find(JSON_CLOSE)?;
    let arguments = body[..close].to_string();
    let name = match header.rsplit_once(TOOL_SEP) {
        Some((_, name)) => name,
        None => header.rsplit_once('\n').map_or(header, |(_, name)| name),
    };
    Some((name.trim().to_string(), arguments))
}

/// JSON as the reference template writes it: Jinja's `tojson`, which is
/// Python's `json.dumps` with `", "` and `": "` between items, keys in the
/// order they came, and non-ASCII text as it is.
pub fn tojson(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push_str(": ");
                write_json(item, out);
            }
            out.push('}');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// A JSON document re-written as `tojson` writes it; text that is not JSON
/// stays as it is.
pub fn retojson(text: &str) -> String {
    serde_json::from_str::<Value>(text).map_or_else(|_| text.to_string(), |v| tojson(&v))
}
