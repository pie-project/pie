//! OpenAI's harmony format as gpt-oss's own chat template writes it: a
//! system message that states the date, the effort and the channels; a
//! developer message that holds the request's instructions and its tools as
//! a TypeScript namespace; then the turns, each `<|start|>` who `<|message|>`
//! text `<|end|>`, an assistant's on the channel it was written to.


pub mod demux;
pub mod forced;

use inferlet::date::ymd;
use inferlet::pieces::Pieces;
use crate::{ChatRequest, Effort, Message, Role, ToolCall};
use serde_json::Value;

/// The tokens that end a turn, the one that calls a tool among them.
pub const STOPS: [&str; 3] = ["<|return|>", "<|call|>", "<|endoftext|>"];

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const END: &str = "<|end|>";
const CHANNEL: &str = "<|channel|>";

/// Where the request's tools live, and so how a call addresses one.
pub const NAMESPACE: &str = "functions.";

/// This driver serves one form: its `driver_args` are none.
pub fn read_args(args: &Value) -> Result<(), String> {
    match args {
        Value::Null => Ok(()),
        Value::Object(args) => match args.keys().next() {
            None => Ok(()),
            Some(key) => Err(format!("the harmony driver reads no `driver_args.{key}`")),
        },
        other => Err(format!(
            "the harmony driver's `driver_args` is a table, not {other}"
        )),
    }
}

/// The level written for what the request asks. The release has three; one
/// past `high` is `high`.
fn effort(req: &ChatRequest) -> &'static str {
    match req.effort {
        Some(Effort::Low) => "low",
        None | Some(Effort::Medium) => "medium",
        Some(Effort::High | Effort::Xhigh) => "high",
    }
}

/// The conversation and the cue, dated by `time` (Unix seconds).
pub fn write(req: &ChatRequest, time: u64) -> Result<Pieces, String> {
    if req.messages.iter().any(|m| !m.images.is_empty()) {
        return Err("this model takes no pictures".into());
    }
    let mut p = Pieces::new();
    let (year, month, day) = ymd(time);
    p.control(START)
        .control("system")
        .control(MESSAGE)
        .control(&format!(
            "You are ChatGPT, a large language model trained by OpenAI.\n\
             Knowledge cutoff: 2024-06\n\
             Current date: {year:04}-{month:02}-{day:02}\n\n\
             Reasoning: {}\n\n\
             # Valid channels: analysis, commentary, final. Channel must be included for every \
             message.",
            effort(req)
        ));
    if !req.tools.is_empty() {
        p.control("\nCalls to these tools must go to the commentary channel: 'functions'.");
    }
    p.control(END).close();

    let (developer, turns) = match req.messages.split_first() {
        Some((first, rest)) if first.role == Role::System => (first.content.as_str(), rest),
        _ => ("", req.messages.as_slice()),
    };
    if !developer.is_empty() || !req.tools.is_empty() {
        p.control(START).control("developer").control(MESSAGE);
        if !developer.is_empty() {
            p.control("# Instructions\n\n")
                .data(developer)
                .control("\n\n");
        }
        if !req.tools.is_empty() {
            p.control("# Tools\n\n").data(&namespace(&req.tools)?);
        }
        p.control(END).close();
    }

    // The calls the results answer: the latest message's, and how many
    // results have followed it.
    let mut calls: &[ToolCall] = &[];
    let mut results = 0;
    for (at, m) in turns.iter().enumerate() {
        match m.role {
            // The template writes the first system message alone.
            Role::System => continue,
            Role::User => {
                p.control(START).control("user").control(MESSAGE);
                p.data(&m.content).control(END);
            }
            Role::Tool => {
                let call = answered(calls, results, m).ok_or("a tool's result follows no call")?;
                results += 1;
                p.control(START).control(NAMESPACE).data(&call.name);
                p.control(" to=assistant<|channel|>commentary")
                    .control(MESSAGE)
                    .data(&Value::String(m.content.clone()).to_string())
                    .control(END);
            }
            Role::Assistant => {
                plain(&m.content)?;
                plain(&m.reasoning)?;
                (calls, results) = (m.tool_calls.as_slice(), 0);
                if calls.is_empty() {
                    on_channel(&mut p, "final", &m.content);
                } else {
                    // An answer since leaves the thinking behind its calls unsaid.
                    let answered = turns[at + 1..]
                        .iter()
                        .any(|m| m.role == Role::Assistant && m.tool_calls.is_empty());
                    if !answered {
                        thinking(&mut p, m);
                    }
                }
                // Every call, each as the template writes one: it writes the
                // first alone, which leaves the others' results without theirs.
                for call in calls {
                    p.control(START).control("assistant to=").control(NAMESPACE);
                    p.data(&call.name)
                        .control("<|channel|>commentary json")
                        .control(MESSAGE)
                        .data(&tojson(&arguments(&call.name, &call.arguments)?))
                        .control("<|call|>");
                }
            }
        }
        p.close();
    }
    p.control(START).control("assistant");
    Ok(p)
}

/// The call `result` answers: the one it names, else the next in order.
fn answered<'a>(calls: &'a [ToolCall], results: usize, result: &Message) -> Option<&'a ToolCall> {
    let named = result
        .tool_call_id
        .as_ref()
        .and_then(|id| calls.iter().find(|c| &c.id == id));
    named
        .or_else(|| calls.get(results))
        .or_else(|| calls.last())
}

/// What came before a call: its reasoning, or where it has none its text,
/// as analysis. The template refuses a message with both; a model that said
/// something ahead of its call said it on the commentary channel, so that is
/// where its text goes back.
fn thinking(p: &mut Pieces, m: &Message) {
    match (m.reasoning.is_empty(), m.content.is_empty()) {
        (true, true) => {}
        (true, false) => on_channel(p, "analysis", &m.content),
        (false, empty) => {
            on_channel(p, "analysis", &m.reasoning);
            if !empty {
                on_channel(p, "commentary", &m.content);
            }
        }
    }
}

fn on_channel(p: &mut Pieces, channel: &str, text: &str) {
    p.control(START).control("assistant").control(CHANNEL);
    p.control(channel).control(MESSAGE).data(text).control(END);
}

/// An assistant's text spells no channel of its own.
fn plain(text: &str) -> Result<(), String> {
    for channel in ["analysis", "final"] {
        let spelled = format!("{CHANNEL}{channel}{MESSAGE}");
        if text.contains(&spelled) {
            return Err(format!(
                "an assistant's message spells `{spelled}`: its reasoning goes in \
                 `reasoning_content` and its answer in `content`"
            ));
        }
    }
    Ok(())
}

/// A past call's arguments.
fn arguments(name: &str, arguments: &str) -> Result<Value, String> {
    if arguments.trim().is_empty() {
        return Ok(Value::Object(serde_json::Map::new()));
    }
    match serde_json::from_str(arguments) {
        Ok(Value::Object(map)) => Ok(Value::Object(map)),
        _ => Err(format!(
            "the arguments of the call to `{name}` are not a JSON object"
        )),
    }
}

/// Each tool's name and the schema of its arguments.
pub fn signatures(tools: &[String]) -> Vec<(String, Value)> {
    tools
        .iter()
        .filter_map(|tool| {
            let tool: Value = serde_json::from_str(tool).ok()?;
            let function = tool.get("function").unwrap_or(&tool);
            let name = function["name"].as_str()?.to_string();
            let schema = match &function["parameters"] {
                Value::Object(of) if !of.is_empty() => function["parameters"].clone(),
                _ => serde_json::json!({"type": "object"}),
            };
            Some((name, schema))
        })
        .collect()
}

/// The tools as the TypeScript the release describes them in.
fn namespace(tools: &[String]) -> Result<String, String> {
    let mut out = String::from("## functions\n\nnamespace functions {\n\n");
    for tool in tools {
        let tool: Value = serde_json::from_str(tool).map_err(|e| format!("a tool: {e}"))?;
        let function = tool.get("function").unwrap_or(&tool);
        // The template needs a description; a tool may come without one.
        if let Some(text) = function["description"].as_str() {
            out += &format!("// {text}\n");
        }
        out += &format!("type {} = ", plain_text(&function["name"]));
        let parameters = &function["parameters"];
        let Some(properties) = filled(&parameters["properties"]) else {
            out += "() => any;\n\n";
            continue;
        };
        out += "(_: {\n";
        for (name, spec) in properties {
            if truthy(&spec["description"]) {
                out += &format!("// {}\n", plain_text(&spec["description"]));
            }
            out += &format!("{name}{}: {}", optional(parameters, name), typescript(spec));
            if let Some(default) = spec.get("default") {
                out += &if truthy(&spec["enum"]) {
                    format!(", // default: {}", plain_text(default))
                } else if truthy(&spec["oneOf"]) {
                    format!("// default: {}", plain_text(default))
                } else {
                    format!(", // default: {}", tojson(default))
                };
            }
            out += ",\n";
        }
        out += "}) => any;\n\n";
    }
    out += "} // namespace functions";
    Ok(out)
}

fn optional(of: &Value, name: &str) -> &'static str {
    let required = of["required"].as_array();
    if required.is_some_and(|r| r.iter().any(|one| one == name)) {
        ""
    } else {
        "?"
    }
}

/// A schema as the template's TypeScript type, its line breaks and
/// indentation as the template leaves them.
fn typescript(spec: &Value) -> String {
    let nullable = if truthy(&spec["nullable"]) {
        " | null"
    } else {
        ""
    };
    match &spec["type"] {
        Value::String(kind) if kind == "array" => {
            let items = &spec["items"];
            if !truthy(items) {
                return format!("any[]{nullable}");
            }
            let inner = match items["type"].as_str() {
                Some("string") => "string".into(),
                Some("number" | "integer") => "number".into(),
                Some("boolean") => "boolean".into(),
                _ => typescript(items),
            };
            if inner == "object | object" || inner.chars().count() > 50 {
                return format!("any[]{nullable}");
            }
            return format!("{inner}[]{nullable}");
        }
        Value::Array(kinds) if !kinds.is_empty() => {
            let kinds: Vec<_> = kinds.iter().map(plain_text).collect();
            return kinds.join(" | ");
        }
        _ => {}
    }
    if let Some(variants) = spec["oneOf"].as_array().filter(|v| !v.is_empty()) {
        // The template means `any` for a union with an object in it, but sets
        // its flag inside a loop, where Jinja forgets it: it never writes one.
        let variants: Vec<_> = variants
            .iter()
            .map(|v| {
                let mut out = typescript(v);
                if truthy(&v["description"]) {
                    out += &format!("// {}", plain_text(&v["description"]));
                }
                if let Some(default) = v.get("default") {
                    out += &format!("{:20}// default: {}", "", tojson(default));
                }
                out
            })
            .collect();
        return variants.join(" | \n");
    }
    match spec["type"].as_str() {
        Some("string") => match spec["enum"].as_array().filter(|e| !e.is_empty()) {
            Some(values) => {
                let values: Vec<_> = values.iter().map(plain_text).collect();
                format!("\"{}\"", values.join("\" | \""))
            }
            None => format!("string{nullable}"),
        },
        Some("number" | "integer") => "number".into(),
        Some("boolean") => "boolean".into(),
        Some("object") => match filled(&spec["properties"]) {
            Some(properties) => {
                let fields: Vec<_> = properties
                    .iter()
                    .map(|(name, of)| {
                        let optional = optional(spec, name);
                        format!("{name}{optional}: \n{:16}{}", "", typescript(of))
                    })
                    .collect();
                format!("{{\n{}}}", fields.join(", "))
            }
            None => "object".into(),
        },
        _ => "any".into(),
    }
}

fn filled(value: &Value) -> Option<&serde_json::Map<String, Value>> {
    value.as_object().filter(|map| !map.is_empty())
}

/// What Jinja takes for true.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A string as it is, and any other value as JSON.
fn plain_text(value: &Value) -> String {
    value.as_str().map_or_else(|| tojson(value), str::to_string)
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn calling(reasoning: &str, content: &str, arguments: &str) -> Message {
        Message {
            reasoning: reasoning.into(),
            tool_calls: vec![ToolCall {
                id: "c".into(),
                name: "f".into(),
                arguments: arguments.into(),
            }],
            ..Message::text(Role::Assistant, content)
        }
    }

    #[test]
    fn driver_args_are_none_and_refused_by_name() {
        assert!(read_args(&Value::Null).is_ok());
        assert!(read_args(&json!({})).is_ok());
        assert!(
            read_args(&json!({"think": 1}))
                .unwrap_err()
                .contains("think")
        );
        assert!(read_args(&json!([1])).unwrap_err().contains("table"));
    }

    #[test]
    fn text_ahead_of_a_call_goes_back_on_the_channel_it_came_from() {
        let req = ChatRequest::new(vec![
            Message::text(Role::User, "go"),
            calling("why", "On it.", "{}"),
        ]);
        let text = write(&req, 0).unwrap().text();
        assert!(
            text.contains(
                "<|start|>assistant<|channel|>analysis<|message|>why<|end|>\
                 <|start|>assistant<|channel|>commentary<|message|>On it.<|end|>\
                 <|start|>assistant to=functions.f<|channel|>commentary json<|message|>{}<|call|>"
            ),
            "{text}"
        );
    }

    /// An earlier reply's calls are replayed in Harmony, which this
    /// driver's own reader takes back (main's `chat-template` fix, "Harmony
    /// replays its calls", in `harmony.rs`): its text ahead of them on the
    /// commentary channel, and each call a commentary message addressed to
    /// its function, ended by `<|call|>`. The release's template puts the
    /// recipient in the header's role, `assistant to=functions.NAME`; the
    /// `chat-template` crate puts it after the channel, as gpt-oss writes
    /// it; the reader takes both (`demux::tests`).
    #[test]
    fn a_replayed_call_reads_back_as_the_call_it_was() {
        use crate::formats::harmony::demux::tests::{MARKS, bytes, tokens};
        use crate::formats::harmony::demux::{Demux, Event};

        let mut second = calling("", "", r#"{"q":"x, }"}"#);
        second.tool_calls[0].name = "g".into();
        let req = ChatRequest::new(vec![
            Message::text(Role::User, "go"),
            calling("why", "On it.", r#"{"a":1}"#),
            Message {
                tool_call_id: Some("c".into()),
                ..Message::text(Role::Tool, "done")
            },
            second,
        ]);
        let text = write(&req, 0).unwrap().text();
        // Each generation as the model wrote it: past the cue, up to the
        // stop token it ended on. The reasoning and text ahead of the first
        // call were the same generation's.
        let (_, replayed) = text
            .split_once("<|start|>user<|message|>go<|end|>")
            .unwrap();
        let (first, rest) = replayed.split_once("<|call|>").unwrap();
        let (_, rest) = rest.split_once("<|end|>").unwrap();
        let (second, _) = rest.split_once("<|call|>").unwrap();
        let mut read = Vec::new();
        for reply in [first, second] {
            let reply = reply.strip_prefix("<|start|>assistant").unwrap();
            let mut d = Demux::new(bytes, MARKS, true, false);
            read.extend(tokens(reply).into_iter().flat_map(|t| d.feed(t)));
            read.extend(d.finish(true));
        }
        // Each kind's chunks joined.
        let read = read.into_iter().fold(Vec::new(), |mut out: Vec<Event>, e| {
            match (out.last_mut(), e) {
                (Some(Event::Text(a)), Event::Text(b))
                | (Some(Event::Reasoning(a)), Event::Reasoning(b)) => a.push_str(&b),
                (_, e) => out.push(e),
            }
            out
        });
        let call = |name: &str, arguments: &str| Event::ToolCall {
            name: name.into(),
            arguments: arguments.into(),
        };
        assert_eq!(
            read,
            [
                Event::Reasoning("why".into()),
                Event::ReasoningEnd,
                Event::Text("On it.".into()),
                call("f", r#"{"a": 1}"#),
                call("g", r#"{"q": "x, }"}"#),
            ],
            "{text}"
        );
    }

    #[test]
    fn a_tool_without_a_description_has_no_comment() {
        let tools = [json!({"type": "function", "function": {"name": "f"}}).to_string()];
        assert_eq!(
            namespace(&tools).unwrap(),
            "## functions\n\nnamespace functions {\n\ntype f = () => any;\n\n\
             } // namespace functions"
        );
        assert_eq!(
            signatures(&tools),
            [("f".to_string(), json!({"type": "object"}))]
        );
    }

    #[test]
    fn what_the_format_cannot_hold_is_refused() {
        let refused = |m: Message| write(&ChatRequest::new(vec![m]), 0).unwrap_err();
        assert!(refused(calling("", "", "[1]")).contains("`f`"));
        assert!(refused(Message::text(Role::Tool, "x")).contains("no call"));
        let mut seen = Message::text(Role::User, "what?");
        seen.images = vec![vec![0]];
        assert!(refused(seen).contains("no pictures"));
    }
}
