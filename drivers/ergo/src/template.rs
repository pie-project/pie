//! Ergo's chat template as the release writes it: turns
//! `{Label}<ctrl0>…<ctrl100>`, a line each, a system text of the release's
//! own where a conversation has none, the tools at the end of its first
//! system turn, each past assistant turn with a thinking block, a call as
//! JSON between two control tokens, and each result a turn of its own in the
//! order of the calls.

use inferlet::demux::{CallList, Opens, TurnCalls};
use inferlet::pieces::Pieces;
use inferlet_wire::{ChatRequest, Message, Role, Thinking};
use serde_json::{Map, Value, json};

/// The literals of the tokens that end the model's turn (the release's
/// `generation_config.json`).
pub const STOPS: [&str; 2] = [END, "<eos>"];

const BODY: &str = "<ctrl0>";
pub const THINK: &str = "<ctrl1>";
pub const THINK_END: &str = "<ctrl2>";
pub const CALL: &str = "<ctrl3>";
pub const CALL_END: &str = "<ctrl4>";
const END: &str = "<ctrl100>";

const DEFAULT_SYSTEM: &str = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.";

/// Refuses what a program states in `driver_args`: this driver reads
/// nothing there, its releases all writing one template.
pub fn check_args(args: &Value) -> Result<(), String> {
    match args {
        Value::Null => Ok(()),
        Value::Object(args) => match args.keys().next() {
            None => Ok(()),
            Some(key) => Err(format!(
                "the Ergo driver reads nothing from `driver_args`, not `{key}`"
            )),
        },
        other => Err(format!(
            "the Ergo driver's `driver_args` is a table, not {other}"
        )),
    }
}

/// Whether the cue leaves the generation inside a thinking block.
pub fn cue_opens(req: &ChatRequest) -> bool {
    req.thinking != Thinking::Disabled
}

/// The conversation and the cue.
pub fn write(req: &ChatRequest) -> Result<Pieces, String> {
    if req.messages.iter().any(|m| !m.images.is_empty()) {
        return Err("the Ergo driver serves the language model, which takes no pictures".into());
    }
    let mut p = Pieces::new();
    let mut tools = if req.tools.is_empty() {
        None
    } else {
        Some(declared(&req.tools)?)
    };
    let mut first = true;
    if req.messages.iter().all(|m| m.role != Role::System) {
        p.control("System").control(BODY).control(DEFAULT_SYSTEM);
        list(&mut p, tools.take());
        p.control(END).close();
        first = false;
    }
    let mut at = 0;
    while let Some(m) = req.messages.get(at) {
        at += 1;
        p.control(if first { "" } else { "\n" });
        first = false;
        match m.role {
            Role::System => {
                p.control("System").control(BODY).data(&m.content);
                list(&mut p, tools.take());
            }
            Role::User => {
                p.control("User").control(BODY).data(&m.content);
            }
            Role::Tool => result(&mut p, m),
            Role::Assistant => {
                assistant(&mut p, m)?;
                if m.tool_calls.is_empty() {
                    p.control(END).close();
                    continue;
                }
                let run = req.messages[at..]
                    .iter()
                    .take_while(|m| m.role == Role::Tool);
                let run: Vec<&Message> = run.collect();
                for m in in_call_order(m, &run) {
                    p.control(END).close().control("\n");
                    result(&mut p, m);
                }
                at += run.len();
            }
        }
        p.control(END).close();
    }
    p.control("\nAssistant").control(BODY).control(THINK);
    if req.thinking == Thinking::Disabled {
        p.control(THINK_END);
    }
    Ok(p)
}

fn result(p: &mut Pieces, m: &Message) {
    p.control("CodeExecutor").control(BODY).data(&m.content);
}

/// The results that follow the calls of `m`, in the calls' order, and then
/// those that answer none of them.
fn in_call_order<'a>(m: &Message, run: &[&'a Message]) -> Vec<&'a Message> {
    let mut ids: Vec<&str> = Vec::new();
    for call in &m.tool_calls {
        if !ids.contains(&call.id.as_str()) {
            ids.push(&call.id);
        }
    }
    let nth = |m: &Message| {
        let id = m.tool_call_id.as_deref();
        ids.iter()
            .position(|call| Some(*call) == id)
            .unwrap_or(ids.len())
    };
    let mut ordered = run.to_vec();
    ordered.sort_by_key(|m| nth(m));
    ordered
}

/// An assistant turn up to its end.
fn assistant(p: &mut Pieces, m: &Message) -> Result<(), String> {
    p.control("Assistant")
        .control(BODY)
        .control(THINK)
        .data(&m.reasoning)
        .control(THINK_END)
        .data(&m.content);
    for call in &m.tool_calls {
        let arguments = arguments(&call.name, &call.arguments)?;
        let body = json!({"name": call.name, "arguments": arguments});
        p.control(CALL).data(&body.to_string()).control(CALL_END);
    }
    Ok(())
}

fn list(p: &mut Pieces, tools: Option<String>) {
    if let Some(tools) = tools {
        p.control("\nThe tool definition is:\n\n```json\n")
            .data(&tools)
            .control("\n```");
    }
}

/// The tools as the template declares them: each one's name, description and
/// parameters, a schema that states no type or properties given them.
fn declared(tools: &[String]) -> Result<String, String> {
    let mut definitions = Vec::new();
    for tool in tools {
        let tool: Value =
            serde_json::from_str(tool).map_err(|e| format!("a tool is no JSON: {e}"))?;
        let function = tool.get("function").unwrap_or(&tool);
        let empty = Map::new();
        let parameters = match &function["parameters"] {
            Value::Null => &empty,
            Value::Object(parameters) => parameters,
            _ => {
                return Err(format!(
                    "the parameters of the tool {} are not a JSON object",
                    function["name"]
                ));
            }
        };
        let untold = !parameters.contains_key("properties");
        let mut schema = Map::new();
        if !parameters.contains_key("type") {
            schema.insert("type".into(), json!("object"));
            if untold {
                schema.insert("properties".into(), json!({}));
            }
        }
        for (key, value) in parameters {
            schema.insert(key.clone(), value.clone());
            if key == "type" && untold {
                schema.insert("properties".into(), json!({}));
            }
        }
        definitions.push(json!({"type": "function", "function": {
            "name": function["name"],
            "description": function["description"].as_str().unwrap_or_default(),
            "parameters": schema,
        }}));
    }
    Ok(Value::Array(definitions).to_string())
}

/// A past call's arguments, in order.
fn arguments(name: &str, arguments: &str) -> Result<Map<String, Value>, String> {
    if arguments.trim().is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str(arguments) {
        Ok(Value::Object(map)) => Ok(map),
        _ => Err(format!(
            "the arguments of the call to `{name}` are not a JSON object"
        )),
    }
}

/// How an answer's calls are read: the first of them ends its content.
pub fn turn_calls() -> TurnCalls {
    TurnCalls {
        opens: Opens::Marker(CALL.into()),
        parse,
    }
}

/// The calls from past the first one's opening to the turn's end. Each is
/// read as the JSON it is, so a text in it may spell a marker.
fn parse(text: &str) -> Option<CallList> {
    let mut calls = Vec::new();
    let mut rest = text;
    loop {
        let mut body = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        let call = body.next()?.ok()?;
        let name = call["name"].as_str()?.to_string();
        let arguments = call.get("arguments").filter(|a| a.is_object())?;
        calls.push((name, arguments.to_string()));
        let after = rest[body.byte_offset()..].trim_start();
        match after.strip_prefix(CALL_END)?.split_once(CALL) {
            Some((_, next)) => rest = next,
            None => return Some(calls),
        }
    }
}

/// Where forced calls stand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    /// Ahead of a call, or past the first.
    Between,
    /// Within one, which [`tool_call_grammar`] holds up to its close.
    Inside,
    /// At the turn's end.
    Ended,
}

/// Forced calls by the tokens around them: what may come next, and what did.
#[derive(Clone, Debug)]
pub struct Calls {
    pub open: u32,
    pub close: u32,
    pub stops: Vec<u32>,
    /// One call, or at least one.
    pub one: bool,
    pub at: At,
    called: bool,
}

impl Calls {
    pub fn new((open, close): (u32, u32), stops: Vec<u32>, one: bool) -> Self {
        Self {
            open,
            close,
            stops,
            one,
            at: At::Between,
            called: false,
        }
    }

    /// The tokens that may come next, less a call's own.
    pub fn allowed(&self) -> Vec<u32> {
        match self.at {
            At::Between if !self.called => vec![self.open],
            At::Between => {
                let mut allowed = self.stops.clone();
                allowed.extend((!self.one).then_some(self.open));
                allowed
            }
            At::Inside => vec![self.close],
            At::Ended => Vec::new(),
        }
    }

    /// Past one of the tokens [`Calls::allowed`] names.
    pub fn take(&mut self, token: u32) -> Result<(), String> {
        let allowed = self.allowed();
        if !allowed.contains(&token) {
            return Err(format!("token {token} is none of {allowed:?}"));
        }
        self.at = if token == self.open {
            At::Inside
        } else if token == self.close {
            self.called = true;
            At::Between
        } else {
            At::Ended
        };
        Ok(())
    }
}

/// The grammar of a forced call's body, between its tokens: a call to one of
/// `tools`.
pub fn tool_call_grammar(tools: &[String]) -> Option<String> {
    let names: Vec<String> = tools
        .iter()
        .filter_map(|tool| {
            let tool: Value = serde_json::from_str(tool).ok()?;
            let name = tool["function"]["name"]
                .as_str()
                .or_else(|| tool["name"].as_str())?;
            // As JSON, and that as a literal.
            let name = Value::String(name.into())
                .to_string()
                .replace('\\', "\\\\")
                .replace('"', "\\\"");
            Some(format!("\"{name}\""))
        })
        .collect();
    if names.is_empty() {
        return None;
    }
    let names = names.join(" | ");
    Some(format!(
        r#"root ::= "{{\"name\":" name ",\"arguments\":" object "}}"
name ::= {names}
object ::= "{{" ws (pair ("," ws pair)*)? "}}"
pair ::= string ws ":" ws value ws
value ::= string | number | object | array | "true" | "false" | "null"
string ::= "\"" char* "\""
char ::= [^"\\\x00-\x1f] | "\\" ["\\/bfnrt] | "\\u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
array ::= "[" ws (value ws ("," ws value ws)*)? "]"
ws ::= [ \t\n\r]{{0,20}}"#
    ))
}

#[cfg(test)]
mod tests {
    use inferlet::guide::{Guide, Hold, check_cuts};

    use super::*;

    /// The calls' frame by itself: within one, whatever it spells.
    struct Frame(Calls);

    impl Hold for Frame {
        fn mask(&self) -> Vec<u32> {
            self.0.allowed()
        }

        fn accept(&mut self, token: u32) -> Result<(), String> {
            if self.0.at == At::Inside && token != self.0.close {
                return Ok(());
            }
            self.0.take(token)
        }

        fn ended(&self) -> bool {
            self.0.at == At::Ended
        }
    }

    #[test]
    fn a_turn_cut_at_a_calls_token_or_within_it_goes_on_where_it_stood() {
        const CLOSE: u32 = 5;
        for (one, turn) in [
            (true, &[7, 1, CLOSE, 1, 8, 9, 2, 3][..]),
            (false, &[CLOSE, 1, 8, 2, 1, 9, 2, 3]),
        ] {
            let frame = || Frame(Calls::new((1, 2), vec![3], one));
            check_cuts(|| Guide::by(frame()).past(CLOSE), turn);
        }
    }

    #[test]
    fn driver_args_are_refused_by_name() {
        assert!(check_args(&Value::Null).is_ok() && check_args(&json!({})).is_ok());
        assert!(
            check_args(&json!({"think": 1}))
                .unwrap_err()
                .contains("`think`")
        );
        assert!(check_args(&json!([1])).unwrap_err().contains("table"));
    }

    #[test]
    fn calls_read_as_the_json_they_are() {
        let f = r#"{"name":"f","arguments":{"b":"<ctrl4><ctrl3>","a":[1]}}"#;
        let text = format!("{f}<ctrl4>\n<ctrl3> {{\"name\":\"g\",\"arguments\":{{}}}} <ctrl4>");
        assert_eq!(
            parse(&text).unwrap(),
            [
                (
                    "f".to_string(),
                    r#"{"b":"<ctrl4><ctrl3>","a":[1]}"#.to_string()
                ),
                ("g".to_string(), "{}".to_string())
            ]
        );
        for none in ["", " nothing", f, "{}<ctrl4>", &text[..text.len() - 12]] {
            assert_eq!(parse(none), None, "{none}");
        }
    }

    #[test]
    fn what_the_template_cannot_hold_is_refused() {
        let mut picture = Message::text(Role::User, "what?");
        picture.images = vec![vec![0]];
        let mut listed = Message::text(Role::Assistant, "");
        listed.tool_calls.push(inferlet_wire::ToolCall {
            id: String::new(),
            name: "f".into(),
            arguments: "[1]".into(),
        });
        for (m, why) in [(picture, "pictures"), (listed, "`f`")] {
            let refused = write(&ChatRequest::new(vec![m])).unwrap_err();
            assert!(refused.contains(why), "{refused}");
        }
        let mut req = ChatRequest::new(Vec::new());
        req.tools = vec![json!({"name": "f", "parameters": [1]}).to_string()];
        assert!(write(&req).unwrap_err().contains("\"f\""));
    }
}
