//! Llama's template as the releases write it: turns
//! `<|start_header_id|>{role}<|end_header_id|>\n\n{body}<|eot_id|>` after
//! one `<|begin_of_text|>`, a system turn with the model's dates, tools
//! described in the first user turn and called with a JSON object, results
//! in `ipython` turns. Llama 4 renames the markers, writes no dates,
//! describes tools in the system turn and calls them as Python
//! ([`Variant`], the deployment's `driver_args`, never the model).

pub use crate::tools::pythonic;

use crate::args::Args;
use crate::{ChatRequest, Message, Role};
use inferlet::date::ymd;
use inferlet::demux::{CallList, Opens, TurnCalls};
use inferlet::pieces::{Pieces, Span};
use serde_json::Value;

pub const BOS: &str = "<|begin_of_text|>";
const PYTHON_TAG: &str = "<|python_tag|>";
const PYTHON_START: &str = "<|python_start|>";
const PYTHON_END: &str = "<|python_end|>";

/// The release's words ahead of the tools, in the first user turn.
const JSON_TOOLS: &str = "Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\nRespond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n";

/// Llama 4's words between a system message and the tools.
const PYTHONIC_TOOLS: &str = "\nHere is a list of functions in JSON format that you can invoke. Use exact format: [func_name1(param1=value1, param2=value2), func_name2(...)]\n";

/// Llama 4's system message where tools come with none.
const PYTHONIC_DEFAULT: &str = "You are a helpful assistant and an expert in function composition. You can answer general questions using your internal knowledge OR invoke functions when necessary. Follow these strict guidelines:\n\n1. FUNCTION CALLS:\n- ONLY use functions that are EXPLICITLY listed in the function list below\n- If NO functions are listed (empty function list []), respond ONLY with internal knowledge or \"I don't have access to [Unavailable service] information\"\n- If a function is not in the list, respond ONLY with internal knowledge or \"I don't have access to [Unavailable service] information\"\n- If ALL required parameters are present AND the query EXACTLY matches a listed function's purpose: output ONLY the function call(s)\n- Use exact format: [func_name1(param1=value1, param2=value2), func_name2(...)]\nExamples:\nCORRECT: [get_weather(location=\"Vancouver\"), calculate_route(start=\"Boston\", end=\"New York\")] <- Only if get_weather and calculate_route are in function list\nINCORRECT: get_weather(location=\"New York\")\nINCORRECT: Let me check the weather: [get_weather(location=\"New York\")]\nINCORRECT: [get_events(location=\"Singapore\")] <- If function not in list\n\n2. RESPONSE RULES:\n- For pure function requests matching a listed function: ONLY output the function call(s)\n- For knowledge questions: ONLY output text\n- For missing parameters: ONLY request the specific missing parameters\n- For unavailable services (not in function list): output ONLY with internal knowledge or \"I don't have access to [Unavailable service] information\". Do NOT execute a function call.\n- If the query asks for information beyond what a listed function provides: output ONLY with internal knowledge about your limitations\n- NEVER combine text and function calls in the same response\n- NEVER suggest alternative functions when the requested service is unavailable\n- NEVER create or invent new functions not listed below\n\n3. STRICT BOUNDARIES:\n- ONLY use functions from the list below - no exceptions\n- NEVER use a function as an alternative to unavailable information\n- NEVER call functions not present in the function list\n- NEVER add explanatory text to function calls\n- NEVER respond with empty brackets\n- Use proper Python/JSON syntax for function calls\n- Check the function list carefully before responding\n\n4. TOOL RESPONSE HANDLING:\n- When receiving tool responses: provide concise, natural language responses\n- Don't repeat tool response verbatim\n- Don't add supplementary information\n\nHere is a list of functions in JSON format that you can invoke:\n";

/// A JSON value, as a grammar.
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

/// A Python literal, as a grammar.
const PYTHON_GRAMMAR: &str = r#"value ::= string | number | list | dict | "True" | "False" | "None"
string ::= "\"" char* "\""
char ::= [^"\\\x00-\x1f] | "\\" ["\\nrt]
number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
list ::= "[" (value (", " value)*)? "]"
dict ::= "{" (string ": " value (", " string ": " value)*)? "}"
"#;

/// The tokens that mark turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Markers {
    open: &'static str,
    close: &'static str,
    end: &'static str,
    /// What ends the model's turn.
    stops: &'static [&'static str],
    /// A message is written without the whitespace around it.
    trims: bool,
}

/// Llama 3.1 to 3.3.
const START_HEADER_ID: Markers = Markers {
    open: "<|start_header_id|>",
    close: "<|end_header_id|>",
    end: "<|eot_id|>",
    stops: &["<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"],
    trims: true,
};

/// Llama 4.
const HEADER_START: Markers = Markers {
    open: "<|header_start|>",
    close: "<|header_end|>",
    end: "<|eot|>",
    stops: &["<|eot|>", "<|eom|>", "<|end_of_text|>"],
    trims: false,
};

/// Where the releases differ, as `driver_args` state it:
/// `{ headers, date, pythonic_tools }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    /// `"start_header_id"` (Llama 3) or `"header_start"` (Llama 4): the
    /// markers, and with them whether messages are trimmed.
    pub markers: Markers,
    /// What the system turn gives as today's date: `"today"` for the
    /// request's (Llama 3.1, 3.2 and 3.3), a date as it is (`"26 Jul 2024"`,
    /// what 3.1's and 3.3's templates write given none), or `""` for no
    /// dates, and then no system turn but the request's own (Llama 4).
    pub date: String,
    /// Tools are described in the system turn and called as Python
    /// (Llama 4); otherwise in the first user turn, and called with JSON.
    pub pythonic_tools: bool,
}

/// A format's name, and what it reads as.
type Named = (&'static str, fn() -> Variant);

/// What `driver_args.format` names.
const FORMATS: &[Named] = &[
    // Llama 3.3's too. Its template writes 26 Jul 2024 given no date; the
    // request's is written, as 3.2's writes it.
    ("llama31", || Variant {
        markers: START_HEADER_ID,
        date: "today".into(),
        pythonic_tools: false,
    }),
    ("llama32", || Variant {
        markers: START_HEADER_ID,
        date: "today".into(),
        pythonic_tools: false,
    }),
    ("llama4", || Variant {
        markers: HEADER_START,
        date: String::new(),
        pythonic_tools: true,
    }),
];

impl Variant {
    /// The variant `driver_args` states; what this driver does not read is
    /// refused by name.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let mut args = Args::of("Llama", args)?;
        let mut variant = args.format(FORMATS)?();
        match args.text("headers")?.as_deref() {
            None => {}
            Some("start_header_id") => variant.markers = START_HEADER_ID,
            Some("header_start") => variant.markers = HEADER_START,
            Some(other) => {
                return Err(format!(
                    "`driver_args.headers` is \"start_header_id\" or \"header_start\", not \
                     {other:?}"
                ));
            }
        }
        if let Some(date) = args.text("date")? {
            variant.date = date;
        }
        args.flag("pythonic_tools", &mut variant.pythonic_tools)?;
        args.finish()?;
        Ok(variant)
    }

    /// The literals of the tokens that end the model's turn.
    pub fn stops(&self) -> &'static [&'static str] {
        self.markers.stops
    }

    /// The conversation and the cue, at `time` (unix seconds). `spans` are
    /// each message's pictures, as tokens, ahead of its text.
    pub fn write(
        &self,
        req: &ChatRequest,
        time: u64,
        spans: &[Vec<Span>],
    ) -> Result<Pieces, String> {
        let mut p = Pieces::new();
        p.control(BOS);
        let (system, rest) = match req.messages.split_first() {
            Some((first, rest)) if first.role == Role::System => (Some(first.content.trim()), rest),
            _ => (None, req.messages.as_slice()),
        };
        self.system(&mut p, system, &req.tools, time);
        // Llama 3 describes the tools in the first user turn.
        let mut tools = (!self.pythonic_tools && !req.tools.is_empty()).then_some(&req.tools);
        let skipped = req.messages.len() - rest.len();
        for (at, m) in rest.iter().enumerate() {
            match m.role {
                Role::Tool => {
                    self.header(&mut p, "ipython");
                    p.data(&tojson(&Value::String(m.content.clone())));
                }
                Role::Assistant if !m.tool_calls.is_empty() => {
                    self.header(&mut p, "assistant");
                    self.calls(&mut p, m)?;
                }
                role => {
                    let name = match role {
                        Role::User => "user",
                        Role::Assistant => "assistant",
                        _ => "system",
                    };
                    self.header(&mut p, name);
                    if role == Role::User
                        && let Some(tools) = tools.take()
                    {
                        p.control(JSON_TOOLS);
                        for tool in tools {
                            p.data(&indented(tool)).control("\n\n");
                        }
                    }
                    let pictures = spans.get(skipped + at).map_or(&[][..], Vec::as_slice);
                    for span in pictures {
                        p.span(span.clone());
                    }
                    // Text beside a picture is trimmed by either template.
                    let trims = self.markers.trims || !pictures.is_empty();
                    p.data(if trims { m.content.trim() } else { &m.content });
                }
            }
            p.control(self.markers.end).close();
        }
        if tools.is_some() {
            return Err(
                "`tools` are described in the first user message, and there is none".into(),
            );
        }
        self.header(&mut p, "assistant");
        Ok(p)
    }

    fn header(&self, p: &mut Pieces, role: &str) {
        p.control(self.markers.open)
            .control(role)
            .control(self.markers.close)
            .control("\n\n");
    }

    /// The opening system turn, where the template writes one.
    fn system(&self, p: &mut Pieces, message: Option<&str>, tools: &[String], time: u64) {
        let message = message.filter(|m| !m.is_empty());
        if message.is_none() && tools.is_empty() && self.date.is_empty() {
            return;
        }
        self.header(p, "system");
        if self.pythonic_tools {
            self.dates(p, time);
            p.data(message.unwrap_or_default());
            if !tools.is_empty() {
                p.control(if message.is_some() {
                    PYTHONIC_TOOLS
                } else {
                    PYTHONIC_DEFAULT
                });
                p.data(&indented(&format!("[{}]", tools.join(","))));
            }
        } else {
            if !tools.is_empty() {
                p.control("Environment: ipython\n");
            }
            self.dates(p, time);
            p.data(message.unwrap_or_default());
        }
        p.control(self.markers.end).close();
    }

    fn dates(&self, p: &mut Pieces, time: u64) {
        if self.date.is_empty() {
            return;
        }
        let today = if self.date == "today" {
            let (year, month, day) = ymd(time);
            let month = [
                "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
            ][month as usize - 1];
            format!("{day:02} {month} {year}")
        } else {
            self.date.clone()
        };
        p.control(&format!(
            "Cutting Knowledge Date: December 2023\nToday Date: {today}\n\n"
        ));
    }

    /// A past turn's calls. Llama 3's release refuses more than one in a
    /// turn; several are written as its models write them, after `; `.
    fn calls(&self, p: &mut Pieces, m: &Message) -> Result<(), String> {
        if !self.pythonic_tools {
            for (i, call) in m.tool_calls.iter().enumerate() {
                p.control(if i > 0 { "; " } else { "" })
                    .control("{\"name\": \"")
                    .data(&call.name)
                    .control("\", \"parameters\": ")
                    .data(&retojson(&call.arguments))
                    .control("}");
            }
            return Ok(());
        }
        p.data(&m.content).control("[");
        for (i, call) in m.tool_calls.iter().enumerate() {
            let Ok(Value::Object(arguments)) = serde_json::from_str(&call.arguments) else {
                return Err(format!(
                    "the arguments of the call to `{}` are not a JSON object",
                    call.name
                ));
            };
            p.control(if i > 0 { ", " } else { "" })
                .data(&call.name)
                .control("(");
            for (i, (key, value)) in arguments.iter().enumerate() {
                p.control(if i > 0 { ", " } else { "" })
                    .data(key)
                    .control("=\"")
                    .data(&pythonic::text(value))
                    .control("\"");
            }
            p.control(")");
        }
        p.control("]");
        Ok(())
    }

    /// How an answer's calls are read: they are the whole turn.
    pub fn turn_calls(&self) -> TurnCalls {
        if self.pythonic_tools {
            TurnCalls {
                opens: Opens::Start(|text| opens(text, PYTHON_START, '[')),
                parse: |text| {
                    let text = past_header(text).unwrap_or(text);
                    let text = text.trim().trim_start_matches(PYTHON_START);
                    pythonic::parse(text.trim_end_matches(PYTHON_END))
                },
            }
        } else {
            TurnCalls {
                opens: Opens::Start(|text| opens(text, PYTHON_TAG, '{')),
                parse: parse_json_calls,
            }
        }
    }

    /// The grammar a forced call is held to: calls to the tools named.
    pub fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String> {
        let names: Vec<String> = tools
            .iter()
            .filter_map(|tool| {
                let tool: Value = serde_json::from_str(tool).ok()?;
                let name = tool["function"]["name"]
                    .as_str()
                    .or_else(|| tool["name"].as_str())?;
                Some(format!("\"{name}\""))
            })
            .collect();
        if names.is_empty() {
            return None;
        }
        let names = names.join(" | ");
        let more = |separator: &str| {
            if one {
                String::new()
            } else {
                format!(" (\"{separator}\" call)*")
            }
        };
        Some(if self.pythonic_tools {
            format!(
                r#"root ::= "[" call{} "]"
call ::= tool-name "(" (argument (", " argument)*)? ")"
argument ::= [A-Za-z_] [A-Za-z0-9_]* "=" value
tool-name ::= {names}
{PYTHON_GRAMMAR}"#,
                more(", ")
            )
        } else {
            format!(
                r#"root ::= call{}
call ::= "{{\"name\": \"" tool-name "\", \"parameters\": " json-object "}}"
tool-name ::= {names}
{JSON_GRAMMAR}"#,
                more("; ")
            )
        })
    }
}

/// Whether a turn that starts with `text` is calls: it opens on `bracket`,
/// after `tag` where the model writes one.
fn opens(text: &str, tag: &str, bracket: char) -> Option<bool> {
    let text = past_header(text)?;
    if text.is_empty() || (tag.starts_with(text) && text != tag) {
        return None;
    }
    Some(text.starts_with(bracket) || text.starts_with(tag))
}

/// `text` past the header a model may write again ahead of its calls
/// (`<|start_header_id|>assistant<|end_header_id|>\n\n`); `None` while
/// that header is still being written.
fn past_header(text: &str) -> Option<&str> {
    for Markers { open, close, .. } in [START_HEADER_ID, HEADER_START] {
        if let Some(at) = text.rfind(close) {
            return Some(text[at + close.len()..].trim_start());
        }
        if text.starts_with(open) || (open.starts_with(text) && !text.is_empty()) {
            return None;
        }
    }
    Some(text)
}

/// `{"name": …, "parameters": {…}}` objects, `;` or space between them, and
/// nothing else.
fn parse_json_calls(text: &str) -> Option<CallList> {
    let text = past_header(text).unwrap_or(text);
    let mut rest = text.trim().trim_start_matches(PYTHON_TAG);
    let mut calls = Vec::new();
    loop {
        rest = rest.trim_start_matches(|c: char| c == ';' || c.is_whitespace());
        if rest.is_empty() {
            return (!calls.is_empty()).then_some(calls);
        }
        let mut objects = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        let call = objects.next()?.ok()?;
        rest = &rest[objects.byte_offset()..];
        let parameters = call.get("parameters").or_else(|| call.get("arguments"))?;
        calls.push((
            call["name"].as_str()?.to_string(),
            parameters.as_object().map(|_| parameters.to_string())?,
        ));
    }
}

/// JSON text as `tojson(indent=4)` writes it; text that is not JSON stays.
fn indented(text: &str) -> String {
    let Ok(value) = serde_json::from_str::<Value>(text) else {
        return text.to_string();
    };
    let Ok(pretty) = serde_json::to_string_pretty(&value) else {
        return text.to_string();
    };
    // serde indents by two, and writes no newline inside a string.
    let lines: Vec<String> = pretty
        .lines()
        .map(|line| {
            let body = line.trim_start_matches(' ');
            format!("{}{body}", " ".repeat(2 * (line.len() - body.len())))
        })
        .collect();
    lines.join("\n")
}

/// JSON as Jinja's `tojson` writes it: Python's `json.dumps`, with `", "`
/// and `": "` between items and non-ASCII text as it is.
fn tojson(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(tojson).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(map) => {
            let items: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), tojson(v)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
        scalar => scalar.to_string(),
    }
}

/// JSON text as `tojson` writes it; text that is not JSON stays.
fn retojson(text: &str) -> String {
    serde_json::from_str(text).map_or_else(|_| text.to_string(), |v| tojson(&v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn variant(format: &str) -> Variant {
        Variant::of_args(&json!({"format": format})).unwrap()
    }

    #[test]
    fn a_variant_is_read_from_driver_args_and_refused_by_name() {
        assert_eq!(variant("llama4").markers, HEADER_START);
        assert_eq!(variant("llama31"), variant("llama32"));
        let pinned = json!({"format": "llama31", "date": "26 Jul 2024"});
        assert_eq!(Variant::of_args(&pinned).unwrap().date, "26 Jul 2024");
        let refused = |args: Value| Variant::of_args(&args).unwrap_err();
        for none in [json!({}), Value::Null, json!({"date": "today"})] {
            assert!(refused(none).contains("needs `driver_args.format`"));
        }
        for (key, value) in [
            ("format", json!("llama5")),
            ("headers", json!("x")),
            ("date", json!(1)),
            ("pythonic_tools", json!("no")),
        ] {
            let mut args = json!({"format": "llama31"});
            args[key] = value;
            assert!(refused(args).contains(&format!("driver_args.{key}")));
        }
        assert!(refused(json!({"format": "llama31", "tools": true})).contains("`tools`"));
        assert!(refused(json!([1])).contains("table"));
    }

    #[test]
    fn json_calls_are_the_whole_turn() {
        let parse = variant("llama31").turn_calls().parse;
        let f = ("f".to_string(), r#"{"a":1}"#.to_string());
        for text in [
            r#"{"name": "f", "parameters": {"a": 1}}"#,
            r#"<|python_tag|>{"type": "function", "name": "f", "parameters": {"a": 1}}"#,
        ] {
            assert_eq!(parse(text), Some(vec![f.clone()]), "{text}");
        }
        let two = r#"{"name": "f", "parameters": {"a": 1}}; {"name": "f", "parameters": {"a": 1}}"#;
        assert_eq!(parse(two), Some(vec![f.clone(), f]));
        for text in [
            r#"{"answer": 4}"#,
            r#"{"name": "Paris"}"#,
            r#"{"name": "f", "parameters": {"a": 1}} is the call"#,
            r#"{"name": "f", "param"#,
        ] {
            assert_eq!(parse(text), None, "{text}");
        }
    }

    #[test]
    fn a_turn_opens_on_a_call_or_is_text() {
        let json = |text| opens(text, PYTHON_TAG, '{');
        assert_eq!(json(""), None);
        assert_eq!(json("<|py"), None);
        assert_eq!(json("<|python_tag|>"), Some(true));
        assert_eq!(json("{"), Some(true));
        assert_eq!(json("<b>"), Some(false));
        assert_eq!(json("Sure"), Some(false));
        assert_eq!(opens("[f", PYTHON_START, '['), Some(true));
    }

    /// A header the model writes again ahead of its call is passed over, as
    /// main's `chat-template` Llama decoder passes it.
    #[test]
    fn a_call_after_a_header_written_again_is_read() {
        let header = "<|start_header_id|>assistant<|end_header_id|>\n\n";
        let json = |text: &str| opens(text, PYTHON_TAG, '{');
        assert_eq!(json("<|start_header_id|>"), None);
        assert_eq!(json("<|start_header_id|>assistant"), None);
        assert_eq!(json(&format!("{header}{{")), Some(true));
        assert_eq!(json(&format!("{header}Sure")), Some(false));
        let call = format!(r#"{header}{{"name": "f", "parameters": {{"a": 1}}}}"#);
        let parse = variant("llama31").turn_calls().parse;
        assert_eq!(parse(&call), Some(vec![("f".into(), r#"{"a":1}"#.into())]));
    }

    #[test]
    fn pictures_stand_ahead_of_their_messages_text() {
        let req = ChatRequest::new(vec![
            Message::text(Role::System, "s"),
            Message::text(Role::User, " what? "),
        ]);
        let spans = [vec![], vec![Span::from(vec![901, 902])]];
        let encoded = variant("llama4")
            .write(&req, 0, &spans)
            .unwrap()
            .encode(|run| {
                run.iter()
                    .flat_map(|(_, text)| text.bytes().map(u32::from))
                    .collect()
            });
        let at = encoded.tokens.iter().position(|&t| t == 901).unwrap();
        assert_eq!(encoded.tokens[at + 1], 902);
        let text: Vec<u32> = "what?<|eot|>".bytes().map(u32::from).collect();
        assert_eq!(encoded.tokens[at + 2..][..text.len()], text);
        // After the system turn and the user's.
        assert_eq!(encoded.ends.len(), 2);
    }

    #[test]
    fn tools_with_no_user_turn_to_hold_them_are_refused() {
        let mut req = ChatRequest::new(vec![Message::text(Role::System, "s")]);
        req.tools = vec!["{}".into()];
        assert!(variant("llama31").write(&req, 0, &[]).is_err());
        assert!(variant("llama4").write(&req, 0, &[]).is_ok());
    }

    #[test]
    fn a_tool_named_is_called_once() {
        let tools = [r#"{"type":"function","function":{"name":"f"}}"#.to_string()];
        let root = |v: &Variant, one| {
            let grammar = v.tool_call_grammar(&tools, one).unwrap();
            grammar.lines().next().unwrap().to_string()
        };
        let llama3 = variant("llama31");
        assert_eq!(root(&llama3, true), "root ::= call");
        assert_eq!(root(&llama3, false), r#"root ::= call ("; " call)*"#);
        assert_eq!(root(&variant("llama4"), true), r#"root ::= "[" call "]""#);
        assert_eq!(
            root(&variant("llama4"), false),
            r#"root ::= "[" call (", " call)* "]""#
        );
        assert_eq!(llama3.tool_call_grammar(&[], true), None);
    }

    /// Whether the host's engine takes all of `text` under `grammar`, and
    /// may end there.
    fn admits(grammar: &str, text: &str) -> bool {
        use std::sync::Arc;
        let bytes = Arc::new(tokenizer::Tokenizer::from_vocab(&[]));
        let compiled = grammar::compiler::GrammarCompiler::new(bytes)
            .compile_ebnf(grammar, "root")
            .unwrap();
        let mut m = grammar::matcher::GrammarMatcher::with_compiled(compiled, vec![], 0);
        m.accept_string(text) && m.can_terminate()
    }

    #[test]
    fn a_forced_call_is_one_the_driver_reads() {
        let tools = ["f", "g"]
            .map(|name| json!({"type": "function", "function": {"name": name}}).to_string());
        let llama3 = variant("llama31");
        for (v, one, two, others) in [
            (
                &llama3,
                r#"{"name": "f", "parameters": {"a": [1, "x\"y"], "b": null}}"#,
                r#"{"name": "f", "parameters": {}}; {"name": "g", "parameters": {"a": 1}}"#,
                [r#"{"name": "h", "parameters": {}}"#, "Sure."],
            ),
            (
                &variant("llama4"),
                r#"[f(a="x \"y\"", b=[1, 2.5], c={"k": True})]"#,
                r#"[f(), g(a=None)]"#,
                ["[h()]", "[]"],
            ),
        ] {
            let grammar = |one| v.tool_call_grammar(&tools, one).unwrap();
            let parse = v.turn_calls().parse;
            assert!(admits(&grammar(true), one), "{one}");
            assert!(admits(&grammar(false), one), "{one}");
            assert_eq!(parse(one).unwrap().len(), 1, "{one}");
            assert!(!admits(&grammar(true), two), "{two}");
            assert!(admits(&grammar(false), two), "{two}");
            assert_eq!(parse(two).unwrap().len(), 2, "{two}");
            for other in others {
                assert!(!admits(&grammar(false), other), "{other}");
            }
        }
    }
}
