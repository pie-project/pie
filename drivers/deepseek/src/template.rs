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
    pub end_of_turn: u32,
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
            end_of_turn: id("<|EOT|>")?,
            think,
            tools,
        })
    }

    pub fn of_model() -> Result<Self, String> {
        Self::find(inferlet::tokenizer::token_id)
    }

    /// The tokens that end the model's turn.
    pub fn stops(&self) -> [u32; 2] {
        [self.end_of_sentence, self.end_of_turn]
    }
}

/// The template over a tokenizer's `encode`.
pub struct Template {
    encode: fn(&str) -> Vec<u32>,
    pub specials: Specials,
    /// The tokens that open a thinking block (`<think>` and a newline) and
    /// the one that closes it, where the tokenizer has them.
    pub think: Option<(Vec<u32>, u32)>,
}

impl Template {
    pub fn new(encode: fn(&str) -> Vec<u32>, specials: Specials) -> Self {
        let think = specials.think.map(|(open, close)| {
            let mut opens = vec![open];
            opens.extend(encode("\n"));
            (opens, close)
        });
        Self {
            encode,
            specials,
            think,
        }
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

    /// The conversation's opening: BOS, the system prompt and the tool
    /// instructions; with neither, nothing ([`Template::first_user`] opens it).
    pub fn open(&self, system: Option<&str>, tools: &[String]) -> Vec<u32> {
        if system.is_none() && tools.is_empty() {
            return Vec::new();
        }
        let mut tokens = self.prefix();
        tokens.extend(system.map(|msg| self.system(msg)).unwrap_or_default());
        if !tools.is_empty() && self.calls_tools() {
            tokens.extend(self.system(&tools_prompt(tools)));
        }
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

    /// Whether the model calls tools: its tokenizer holds the tool tokens.
    pub fn calls_tools(&self) -> bool {
        self.specials.tools.is_some()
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

    /// The generation cue, thinking or not.
    pub fn cue(&self) -> Vec<u32> {
        vec![self.specials.assistant]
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
        let without = Template::new(bytes, specials(false));
        assert!(!without.calls_tools());
        assert_eq!(
            without.open(Some("x"), &tools),
            without.open(Some("x"), &[])
        );
        assert_eq!(without.answers(&["x".into()]), Vec::<u32>::new());

        let with = Template::new(bytes, specials(true));
        assert!(with.calls_tools());
        assert_ne!(with.open(Some("x"), &tools), with.open(Some("x"), &[]));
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
        let t = Template::new(bytes, find(&V3).unwrap());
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
}
