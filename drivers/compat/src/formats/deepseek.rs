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

use crate::args::Args;
use serde_json::Value;

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
pub const TOOL_CALLS_END: &str = "<｜tool▁calls▁end｜>";
pub const TOOL_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
pub const TOOL_CALL_END: &str = "<｜tool▁call▁end｜>";
pub const TOOL_SEP: &str = "<｜tool▁sep｜>";
const JSON_OPEN: &str = "\n```json\n";
const JSON_CLOSE: &str = "\n```";

/// The reference template's tool instructions, word for word.
const TOOLS_HEAD: &str = "You are a helpful assistant with tool calling capabilities. When a tool call is needed, you MUST use the following format to issue the call:\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>FUNCTION_NAME\n```json\n{\"param1\": \"value1\", \"param2\": \"value2\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>\n\nMake sure the JSON is valid.\n\n## Tools\n\n### Function\n\nYou have the following functions available:\n\n";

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
    /// request that says neither. V3.2's and V4's prompts are checked on plain
    /// turns only; V4.1's are known to differ from its release's, whose
    /// system marker and reasoning-effort line this driver does not write.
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

/// Where the DeepSeek releases differ, as a model's `driver_args` state it:
/// `{ think_cue, think_default, tools }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Variant {
    pub think_cue: ThinkCue,
    pub tools: ToolSyntax,
}

/// What `driver_args.format` names.
const FORMATS: &[(&str, Variant)] = &[
    ("v3", Variant::of(ThinkCue::None, ToolSyntax::V3)),
    ("r1", Variant::of(ThinkCue::Open, ToolSyntax::V3)),
    ("r1_distill", Variant::of(ThinkCue::Open, ToolSyntax::None)),
    // V3.2, V4 and V4.1.
    (
        "v4",
        Variant::of(ThinkCue::Switch { default: true }, ToolSyntax::None),
    ),
];

impl Variant {
    const fn of(think_cue: ThinkCue, tools: ToolSyntax) -> Self {
        Self { think_cue, tools }
    }

    /// The variant `driver_args` states. What this driver does not read is
    /// refused by name: a key, a value, and a `think_default` missing under
    /// "switch" or stated where nothing reads it.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let mut args = Args::of("DeepSeek", args)?;
        let mut variant = args.format(FORMATS)?;
        let default =
            match args.take("think_default") {
                None => None,
                Some(value) => Some(value.as_bool().ok_or_else(|| {
                    format!("`driver_args.think_default` is a boolean, not {value}")
                })?),
            };
        match args.text("think_cue")?.as_deref() {
            None => {}
            Some("none") => variant.think_cue = ThinkCue::None,
            Some("open") => variant.think_cue = ThinkCue::Open,
            Some("switch") if matches!(variant.think_cue, ThinkCue::Switch { .. }) => {}
            Some("switch") => {
                let default = default.ok_or(
                    "`driver_args.think_cue` \"switch\" needs `think_default`: whether a request \
                     that says neither thinks",
                )?;
                variant.think_cue = ThinkCue::Switch { default };
            }
            Some(other) => {
                return Err(format!(
                    "`driver_args.think_cue` is \"none\", \"open\" or \"switch\", not {other:?}"
                ));
            }
        }
        if let Some(stated) = default {
            let ThinkCue::Switch { default } = &mut variant.think_cue else {
                return Err(
                    "`driver_args.think_default` is read where `think_cue` is \"switch\"".into(),
                );
            };
            *default = stated;
        }
        match args.text("tools")?.as_deref() {
            None => {}
            Some("v3") => variant.tools = ToolSyntax::V3,
            Some("none") => variant.tools = ToolSyntax::None,
            Some(other) => {
                return Err(format!(
                    "`driver_args.tools` is \"v3\" or \"none\", not {other:?}"
                ));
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
        self.encode(msg)
    }

    /// The conversation's opening: BOS, the system prompt, the tool
    /// instructions and any `further` system messages, their text encoded
    /// whole as a release encodes it; with none of them, nothing
    /// ([`Template::first_user`] opens it).
    pub fn open(&self, system: Option<&str>, tools: &[String], further: &[&str]) -> Vec<u32> {
        if system.is_none() && tools.is_empty() {
            return Vec::new();
        }
        let mut text = system.unwrap_or_default().to_string();
        if !tools.is_empty() && self.calls_tools() {
            text.push_str(&tools_prompt(tools));
        }
        text.extend(further.iter().copied());
        let mut tokens = self.prefix();
        tokens.extend(self.system(&text));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_reads_back_its_name_and_arguments() {
        let span = "function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Paris\"}\n```";
        assert_eq!(
            parse_call(span),
            Some(("get_weather".into(), r#"{"city": "Paris"}"#.into()))
        );
        assert_eq!(parse_call("function<｜tool▁sep｜>f"), None);
    }

    #[test]
    fn reasoning_is_dropped_from_a_past_turn() {
        assert_eq!(without_thinking("<think>\nhm\n</think>\n\n4."), "\n\n4.");
        assert_eq!(without_thinking("4."), "4.");
    }

    fn specials(with_tools: bool) -> Specials {
        let base = [
            "<｜begin▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜end▁of▁sentence｜>",
            "<|EOT|>",
            THINK_OPEN,
            THINK_CLOSE,
        ];
        Specials::find(|literal| {
            let at = base.iter().position(|b| *b == literal).or_else(|| {
                with_tools
                    .then(|| TOOL_TOKENS.iter().position(|b| *b == literal))
                    .flatten()
                    .map(|i| base.len() + i)
            })?;
            Some(1000 + at as u32)
        })
        .unwrap()
    }

    fn bytes(text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    #[test]
    fn a_tokenizer_without_the_tool_tokens_calls_no_tools() {
        let tools = [r#"{"name": "f"}"#.to_string()];
        let new = |tools| Template::new(bytes, specials(tools), Variant::default()).unwrap();
        let without = new(false);
        assert!(!without.calls_tools());
        assert_eq!(
            without.open(Some("x"), &tools, &[]),
            without.open(Some("x"), &[], &[])
        );
        assert_eq!(without.answers(&["x".into()]), Vec::<u32>::new());

        let with = new(true);
        assert!(with.calls_tools());
        assert_ne!(
            with.open(Some("x"), &tools, &[]),
            with.open(Some("x"), &[], &[])
        );
        assert_eq!(with.answers(&["x".into()]).len(), 5);
    }

    /// The tokens of DeepSeek-V3's tokenizer this driver asks for, which has
    /// no think tokens, less the tool ones.
    const V3: [&str; 5] = [
        "<｜begin▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<｜end▁of▁sentence｜>",
        "<|EOT|>",
    ];

    fn find(literals: &[&str]) -> Result<Specials, String> {
        Specials::find(|l| literals.iter().position(|x| *x == l).map(|i| i as u32))
    }

    #[test]
    fn a_tokenizer_without_the_think_tokens_is_served() {
        assert_eq!(find(&V3).unwrap().think, None);
        let t = Template::new(bytes, find(&V3).unwrap(), Variant::default()).unwrap();
        assert_eq!(t.think, None);
        // Its template strips no past turn.
        let past = t.assistant("a</think>b");
        assert!(
            past.windows(10).any(|w| w == bytes("a</think>b")),
            "{past:?}"
        );
        let both = [&V3[..], &[THINK_OPEN, THINK_CLOSE]].concat();
        assert_eq!(find(&both).unwrap().think, Some((5, 6)));
        // One of the two alone is a tokenizer this driver does not know.
        for (one, other) in [(THINK_OPEN, THINK_CLOSE), (THINK_CLOSE, THINK_OPEN)] {
            let why = find(&[&V3[..], &[one]].concat()).unwrap_err();
            assert!(why.contains(other), "{why}");
        }
    }

    #[test]
    fn a_tokenizer_without_the_turn_tokens_is_refused() {
        assert!(Specials::find(|_| None).is_err());
    }

    #[test]
    fn a_forced_call_names_the_tools() {
        let tools = [r#"{"type":"function","function":{"name":"f"}}"#.to_string()];
        let g = tool_call_grammar(&tools, false).unwrap();
        assert!(g.contains("tool-name ::= \"f\"\n"));
        assert!(g.contains(" tool-call+ "));
        assert!(
            !tool_call_grammar(&tools, true)
                .unwrap()
                .contains("tool-call+")
        );
        assert_eq!(tool_call_grammar(&["x".into()], false), None);
    }

    #[test]
    fn a_variant_is_read_from_driver_args_and_refused_by_name() {
        use serde_json::json;
        let of = |args: Value| Variant::of_args(&args);
        for (format, think_cue, tools) in [
            ("v3", ThinkCue::None, ToolSyntax::V3),
            ("r1", ThinkCue::Open, ToolSyntax::V3),
            ("r1_distill", ThinkCue::Open, ToolSyntax::None),
            ("v4", ThinkCue::Switch { default: true }, ToolSyntax::None),
        ] {
            assert_eq!(
                of(json!({ "format": format })),
                Ok(Variant { think_cue, tools })
            );
        }
        let quiet = of(json!({"format": "v4", "think_default": false})).unwrap();
        assert_eq!(quiet.think_cue, ThinkCue::Switch { default: false });
        for (args, named) in [
            (Value::Null, "needs `driver_args.format`"),
            (json!({"think_cue": "open"}), "needs `driver_args.format`"),
            (json!({"format": "v3", "think_cue": "shut"}), "shut"),
            (json!({"format": "v3", "think_cue": true}), "a string"),
            (
                json!({"format": "v3", "think_cue": "switch"}),
                "needs `think_default`",
            ),
            (json!({"format": "r1", "think_default": true}), "\"switch\""),
            (json!({"format": "v4", "think_default": 1}), "a boolean"),
            (json!({"format": "v3", "xml_tools": true}), "xml_tools"),
            (json!({"format": "v3", "tools": "dsml"}), "dsml"),
            (json!({"format": "v3", "tools": false}), "a string"),
            (json!([]), "a table"),
        ] {
            let why = of(args.clone()).unwrap_err();
            assert!(why.contains(named), "{args}: {why}");
        }
    }

    #[test]
    fn a_cue_that_writes_think_tokens_needs_them() {
        for think_cue in [ThinkCue::Open, ThinkCue::Switch { default: true }] {
            let variant = Variant {
                think_cue,
                ..Variant::default()
            };
            let why = Template::new(bytes, find(&V3).unwrap(), variant)
                .err()
                .unwrap();
            assert!(why.contains(THINK_OPEN), "{why}");
        }
    }

    #[test]
    fn a_tools_result_is_answered_past_no_cue_where_the_cue_opens_a_block() {
        let cue = |think_cue, answered| {
            let variant = Variant {
                think_cue,
                ..Variant::default()
            };
            let t = Template::new(bytes, specials(true), variant).unwrap();
            t.cue(None, answered)
        };
        let (assistant, open) = (1002, 1005);
        assert_eq!(
            cue(ThinkCue::Open, false),
            (vec![assistant, open, u32::from(b'\n')], true)
        );
        // R1's template writes none after a result; today's cue stays.
        assert_eq!(cue(ThinkCue::Open, true), (vec![], false));
        assert_eq!(cue(ThinkCue::None, true), (vec![assistant], false));
    }

    #[test]
    fn a_tokenizer_without_the_second_stop_stops_on_the_first() {
        let all = find(&V3).unwrap();
        let literals: Vec<&str> = V3.iter().copied().filter(|l| *l != "<|EOT|>").collect();
        let without = find(&literals).unwrap();
        assert_eq!(all.stops().len(), 2);
        assert_eq!(without.stops(), [without.end_of_sentence]);
    }
}
