//! Llama's template as the releases write it: turns
//! `<|start_header_id|>{role}<|end_header_id|>\n\n{body}<|eot_id|>` after
//! one `<|begin_of_text|>`, a system turn with the model's dates, tools
//! described in the first user turn and called with a JSON object, results
//! in `ipython` turns. Llama 4 renames the markers, writes no dates,
//! describes tools in the system turn and calls them as Python
//! ([`Variant`], the route's `args`, never the model).

pub use crate::tools::pythonic;

use crate::args::Args;
use crate::vision::Vision;
use crate::{ChatRequest, Role, ToolCall};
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
const JSON_SYSTEM_TOOLS: &str = "You have access to the following functions. To call a function, please respond with JSON for a function call.Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n";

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

/// Where the releases differ, as `args` state it:
/// `{ headers, date, pythonic_tools, tools_in_user_message }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    /// `"start_header_id"` (Llama 3) or `"header_start"` (Llama 4): the
    /// markers, and with them whether messages are trimmed.
    pub markers: Markers,
    /// What the system turn gives as today's date: `"today"` for the
    /// request's (Llama 3.1, 3.2 and 3.3), a date as it is (`"26 Jul 2024"`,
    /// what 3.1's and 3.3's templates write given none), or `""` for no
    /// dates, and then no system turn but the request's own (Llama 3, Llama 4).
    pub date: String,
    /// Tools are described in the system turn and called as Python
    /// (Llama 4); otherwise called with JSON.
    pub pythonic_tools: bool,
    pub tools_in_user_message: bool,
    /// How the release reads a picture, where it reads any.
    pub vision: Option<Vision>,
}

/// A format's name, and what it reads as.
type Named = (&'static str, fn() -> Variant);

/// What a model's `format` names.
const FORMATS: &[Named] = &[
    // Llama 3: no dates, and a turn no tool's message ends.
    ("llama3", || Variant {
        markers: Markers {
            stops: &["<|eot_id|>", "<|end_of_text|>"],
            ..START_HEADER_ID
        },
        date: String::new(),
        pythonic_tools: false,
        tools_in_user_message: true,
        vision: None,
    }),
    // Llama 3.3's too. Its template writes 26 Jul 2024 given no date; the
    // request's is written, as 3.2's writes it.
    ("llama31", || Variant {
        markers: START_HEADER_ID,
        date: "today".into(),
        pythonic_tools: false,
        tools_in_user_message: true,
        vision: None,
    }),
    ("llama32", || Variant {
        markers: START_HEADER_ID,
        date: "today".into(),
        pythonic_tools: false,
        tools_in_user_message: true,
        vision: None,
    }),
    ("llama4", || Variant {
        markers: HEADER_START,
        date: String::new(),
        pythonic_tools: true,
        tools_in_user_message: true,
        vision: Some(Vision::llama4()),
    }),
];

impl Variant {
    /// The variant `args` states; what this driver does not read is
    /// refused by name.
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let mut args = Args::of("Llama", model, args)?;
        let mut variant = args.format(FORMATS)?();
        match args.text("headers")?.as_deref() {
            None => {}
            Some("start_header_id") => variant.markers = START_HEADER_ID,
            Some("header_start") => variant.markers = HEADER_START,
            Some(other) => {
                return Err(format!(
                    "`args.headers` is \"start_header_id\" or \"header_start\", not \
                     {other:?}"
                ));
            }
        }
        if let Some(date) = args.text("date")? {
            variant.date = date;
        }
        args.flag("pythonic_tools", &mut variant.pythonic_tools)?;
        args.flag("tools_in_user_message", &mut variant.tools_in_user_message)?;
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
        let (system, rest) = match req.messages.split_first() {
            Some((first, rest)) if first.role == Role::System => (Some(first.content.trim()), rest),
            _ => (None, req.messages.as_slice()),
        };
        self.open(&mut p, system, &req.tools, time)?;
        let mut tools =
            (!self.pythonic_tools && self.tools_in_user_message && !req.tools.is_empty())
                .then_some(req.tools.as_slice());
        let skipped = req.messages.len() - rest.len();
        for (at, m) in rest.iter().enumerate() {
            let pics = spans.get(skipped + at).map_or(&[][..], Vec::as_slice);
            match m.role {
                Role::Tool => self.results(&mut p, &[("", &m.content)]),
                Role::Assistant if pics.is_empty() || !m.tool_calls.is_empty() => {
                    self.assistant_parts(&mut p, &m.reasoning, &m.content, &m.tool_calls, false)?
                }
                Role::User => self.user(&mut p, &m.content, tools.take().unwrap_or_default(), pics),
                Role::System if pics.is_empty() => self.system(&mut p, &m.content),
                role => {
                    let name = match role {
                        Role::Assistant => "assistant",
                        _ => "system",
                    };
                    self.header(&mut p, name);
                    self.body(&mut p, &m.content, pics);
                }
            }
        }
        if tools.is_some() {
            return Err(
                "`tools` are described in the first user message, and there is none".into(),
            );
        }
        self.cue(&mut p, false);
        Ok(p)
    }

    fn header(&self, p: &mut Pieces, role: &str) {
        p.control(self.markers.open)
            .control(role)
            .control(self.markers.close)
            .control("\n\n");
    }

    /// The opening system turn, where the template writes one.
    pub fn open(
        &self,
        p: &mut Pieces,
        system: Option<&str>,
        tools: &[String],
        time: u64,
    ) -> Result<(), String> {
        p.control(BOS);
        let message = system.map(str::trim).filter(|m| !m.is_empty());
        if message.is_none() && tools.is_empty() && self.date.is_empty() {
            return Ok(());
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
            if !self.tools_in_user_message && !tools.is_empty() {
                Self::json_tools(p, tools, JSON_SYSTEM_TOOLS);
            }
            p.data(message.unwrap_or_default());
        }
        p.control(self.markers.end).close();
        Ok(())
    }

    pub fn system(&self, p: &mut Pieces, text: &str) {
        self.header(p, "system");
        self.body(p, text, &[]);
    }

    /// The first user turn takes the tools `open` had, unless `open` wrote them.
    pub fn user(&self, p: &mut Pieces, text: &str, tools: &[String], pictures: &[Span]) {
        self.header(p, "user");
        if !self.pythonic_tools && self.tools_in_user_message && !tools.is_empty() {
            Self::json_tools(p, tools, JSON_TOOLS);
        }
        self.body(p, text, pictures);
    }

    fn json_tools(p: &mut Pieces, tools: &[String], instruction: &str) {
        p.control(instruction);
        for tool in tools {
            p.data(&indented(tool)).control("\n\n");
        }
    }

    pub fn results(&self, p: &mut Pieces, results: &[(&str, &str)]) {
        for (_, text) in results {
            self.header(p, "ipython");
            p.data(&tojson(&Value::String((*text).into())));
            p.control(self.markers.end).close();
        }
    }

    pub fn cue(&self, p: &mut Pieces, _thinking: bool) {
        self.header(p, "assistant");
    }

    pub fn cue_opens(&self, _thinking: bool) -> bool {
        false
    }

    fn body(&self, p: &mut Pieces, text: &str, pictures: &[Span]) {
        for span in pictures {
            p.span(span.clone());
        }
        // Text beside a picture is trimmed by either template.
        let trims = self.markers.trims || !pictures.is_empty();
        p.data(if trims { text.trim() } else { text });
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

    pub fn assistant_parts(
        &self,
        p: &mut Pieces,
        _thought: &str,
        answer: &str,
        calls: &[ToolCall],
        _current: bool,
    ) -> Result<(), String> {
        self.header(p, "assistant");
        if calls.is_empty() {
            self.body(p, answer, &[]);
        } else {
            self.calls(p, answer, calls)?;
            p.control(self.markers.end).close();
        }
        Ok(())
    }

    /// A past turn's calls. Llama 3's release refuses more than one in a
    /// turn; several are written as its models write them, after `; `.
    fn calls(&self, p: &mut Pieces, answer: &str, calls: &[ToolCall]) -> Result<(), String> {
        if !self.pythonic_tools {
            for (i, call) in calls.iter().enumerate() {
                p.control(if i > 0 { "; " } else { "" })
                    .control("{\"name\": \"")
                    .data(&call.name)
                    .control("\", \"parameters\": ")
                    .data(&retojson(&call.arguments))
                    .control("}");
            }
            return Ok(());
        }
        p.data(answer).control("[");
        for (i, call) in calls.iter().enumerate() {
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
    use crate::Message;
    use serde_json::json;

    fn variant(format: &str) -> Variant {
        Variant::stated(&json!({ "format": format }), &json!({})).unwrap()
    }

    #[test]
    fn single_turns_match_the_request() {
        let v = variant("llama32");
        let time = 1798329600;
        let mut req = ChatRequest::new(vec![Message::text(Role::User, "Hello, world!")]);
        let mut p = Pieces::new();
        v.open(&mut p, None, &[], time).unwrap();
        v.user(&mut p, "Hello, world!", &[], &[]);
        v.cue(&mut p, false);
        let expected = concat!(
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n",
            "Cutting Knowledge Date: December 2023\nToday Date: 27 Dec 2026\n\n<|eot_id|>",
            "<|start_header_id|>user<|end_header_id|>\n\nHello, world!<|eot_id|>",
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        assert_eq!(p.text(), expected);
        let encode = |p: Pieces| p.try_encode(marked::encode).unwrap();
        assert_eq!(encode(p), encode(v.write(&req, time, &[]).unwrap()));
        let v = Variant::stated(
            &json!({"format": "llama32"}),
            &json!({"tools_in_user_message": false}),
        )
        .unwrap();
        req.tools.push("{}".into());
        let mut reply = Message::text(Role::Assistant, "Found it.");
        reply.reasoning = "Think first.".into();
        reply.tool_calls.push(ToolCall {
            id: "a".into(),
            name: "lookup".into(),
            arguments: "{}".into(),
        });
        req.messages.push(reply.clone());
        let mut p = Pieces::new();
        v.open(&mut p, None, &req.tools, time).unwrap();
        assert!(p.text().ends_with("You have access to the following functions. To call a function, please respond with JSON for a function call.Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n{}\n\n<|eot_id|>"));
        v.user(&mut p, "Hello, world!", &req.tools, &[]);
        let calls = &reply.tool_calls;
        v.assistant_parts(&mut p, "Think first.", "Found it.", calls, true)
            .unwrap();
        let results = [("lookup", "one"), ("lookup", "two")];
        req.messages
            .extend(results.map(|(_, text)| Message::text(Role::Tool, text)));
        v.results(&mut p, &results);
        v.cue(&mut p, true);
        assert_eq!(encode(p), encode(v.write(&req, time, &[]).unwrap()));
        assert!(!v.cue_opens(true));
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
