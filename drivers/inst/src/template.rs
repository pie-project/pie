//! The templates that put a user's message between `[INST]` and `[/INST]`,
//! as the releases write them. They are one lineage and differ in ways that
//! do not vary apart, so a deployment names the whole form ([`Format`]) in
//! its `driver_args`, never the model.

use inferlet::date::ymd;
use inferlet::demux::{CallList, Opens, TurnCalls};
use inferlet::pieces::Pieces;
use inferlet_wire::{ChatRequest, Message, Role, ToolCall, ToolChoice};
use serde_json::{Value, json};

use crate::ids::Ids;

pub const BOS: &str = "<s>";
const EOS: &str = "</s>";
const TOOL_CALLS: &str = "[TOOL_CALLS]";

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

/// Which of the templates a model's is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// `"sys"`, Llama 2's: each user turn opens on `<s>`, and the system
    /// message goes between `<<SYS>>` marks in the first.
    Sys,
    /// `"v1"`, Mistral 7B v0.1's and Mixtral 8x7B's: the system message
    /// opens the first user turn; no tools.
    V1,
    /// `"v3"`, Mistral 7B v0.3's and Mixtral 8x22B's: the system message
    /// opens the last user turn, and only where that ends the conversation;
    /// the tools come ahead of it.
    V3,
    /// `"v3_tight"`, Ministral's: v3 without the space after a marker.
    V3Tight,
    /// `"v7"`, Mistral Small 3.1's and Devstral's: a system turn between
    /// `[SYSTEM_PROMPT]` marks; results marked by their call's id.
    V7,
}

impl Format {
    fn calls_tools(self) -> bool {
        matches!(self, Self::V3 | Self::V3Tight | Self::V7)
    }

    /// What the template writes after a marker.
    fn gap(self) -> &'static str {
        if self == Self::V3 { " " } else { "" }
    }
}

/// The template as `driver_args` state it: `{ format, default_system, tools }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    pub format: Format,
    /// The system message of a conversation that gives none, its `{today}`
    /// and `{yesterday}` the request's dates; `""` writes none.
    pub default_system: String,
    /// The release's template describes tools. A format that has none
    /// cannot.
    pub tools: bool,
}

/// Messages of one role in a row, which the templates read as one.
struct Turn<'a> {
    role: Role,
    /// Text, each stretch after its pictures.
    parts: Vec<(&'a [Vec<u32>], String)>,
    calls: Vec<&'a ToolCall>,
    message: &'a Message,
}

impl Variant {
    /// `format` must be stated; a key this driver does not read, or a value
    /// it cannot, is refused by name.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let Some(args) = args.as_object() else {
            return Err(format!(
                "the `[INST]` driver's `driver_args` is a table that states `format`, not {args}"
            ));
        };
        let (mut format, mut default_system, mut tools) = (None, String::new(), None);
        for (key, value) in args {
            match key.as_str() {
                "format" => {
                    format = Some(match value.as_str() {
                        Some("sys") => Format::Sys,
                        Some("v1") => Format::V1,
                        Some("v3") => Format::V3,
                        Some("v3_tight") => Format::V3Tight,
                        Some("v7") => Format::V7,
                        _ => {
                            return Err(format!(
                                "`driver_args.format` is \"sys\", \"v1\", \"v3\", \"v3_tight\" or \
                                 \"v7\", not {value}"
                            ));
                        }
                    });
                }
                "default_system" => {
                    default_system = value
                        .as_str()
                        .ok_or_else(|| {
                            format!("`driver_args.default_system` is a string, not {value}")
                        })?
                        .into();
                }
                "tools" => {
                    tools =
                        Some(value.as_bool().ok_or_else(|| {
                            format!("`driver_args.tools` is a boolean, not {value}")
                        })?);
                }
                other => {
                    return Err(format!(
                        "the `[INST]` driver reads `format`, `default_system` and `tools` from \
                         `driver_args`, not `{other}`"
                    ));
                }
            }
        }
        let format = format.ok_or("the `[INST]` driver needs `driver_args.format`")?;
        if tools == Some(true) && !format.calls_tools() {
            return Err("`driver_args.tools`: this `format` writes no tools".into());
        }
        Ok(Self {
            format,
            default_system,
            tools: tools.unwrap_or(format.calls_tools()),
        })
    }

    /// The literals of the tokens that end the model's turn.
    pub fn stops(&self) -> &'static [&'static str] {
        &[EOS]
    }

    /// Why this template cannot hold `req`, where it cannot.
    fn refuses(&self, req: &ChatRequest) -> Option<&'static str> {
        let history = |m: &Message| m.role == Role::Tool || !m.tool_calls.is_empty();
        if !self.tools && !req.tools.is_empty() && req.tool_choice != ToolChoice::None {
            Some("`tools` are given, but this model's template describes none")
        } else if !self.tools && req.messages.iter().any(history) {
            Some("this model's template writes no tool calls or results")
        } else if self.format != Format::V7 && req.messages.iter().any(|m| !m.images.is_empty()) {
            Some("this model's template writes no pictures")
        } else {
            None
        }
    }

    /// The conversation, at `time` (unix seconds); its end is the cue.
    /// `spans` are each message's pictures, as tokens, ahead of its text.
    pub fn write(
        &self,
        req: &ChatRequest,
        time: u64,
        spans: &[Vec<Vec<u32>>],
    ) -> Result<Pieces, String> {
        if let Some(why) = self.refuses(req) {
            return Err(why.into());
        }
        let mut turns = turns(&req.messages, spans);
        let given = turns.first().is_some_and(|t| t.role == Role::System);
        let default = (!given && !self.default_system.is_empty()).then(|| self.default_text(time));
        let tools: &[String] = if self.tools { &req.tools } else { &[] };
        let mut p = Pieces::new();
        if self.format == Format::V7 {
            p.control(BOS);
            if let Some(text) = &default {
                p.control("[SYSTEM_PROMPT]")
                    .control(text)
                    .control("[/SYSTEM_PROMPT]")
                    .close();
            }
            self.v7(&mut p, &turns, tools)?;
            p.close();
            return Ok(p);
        }

        // One system message, from wherever v1 finds it; the others take it
        // ahead of the conversation alone.
        let lead = turns.iter().take_while(|t| t.role == Role::System).count();
        if self.format != Format::V1 && turns[lead..].iter().any(|t| t.role == Role::System) {
            return Err(
                "this model's template writes a system message only ahead of the conversation"
                    .into(),
            );
        }
        let systems: Vec<String> = turns
            .iter()
            .filter(|t| t.role == Role::System)
            .map(Turn::text)
            .collect();
        let system = if systems.is_empty() {
            default
        } else {
            Some(systems.join("\n\n"))
        };
        turns.retain(|t| t.role != Role::System);
        match self.format {
            Format::Sys => sys(&mut p, &turns, system.as_deref()),
            Format::V1 => v1(&mut p, &turns, system.as_deref()),
            _ => self.v3(&mut p, &turns, system.as_deref(), tools)?,
        }
        p.close();
        Ok(p)
    }

    fn default_text(&self, time: u64) -> String {
        let date = |time| {
            let (year, month, day) = ymd(time);
            format!("{year:04}-{month:02}-{day:02}")
        };
        self.default_system
            .replace("{today}", &date(time))
            .replace("{yesterday}", &date(time.saturating_sub(86_400)))
    }

    fn v3(
        &self,
        p: &mut Pieces,
        turns: &[Turn],
        system: Option<&str>,
        tools: &[String],
    ) -> Result<(), String> {
        let gap = self.format.gap();
        let mut ids = Ids::default();
        let last_user = turns.iter().rposition(|t| t.role == Role::User);
        p.control(BOS);
        for (at, turn) in turns.iter().enumerate() {
            match turn.role {
                Role::User => {
                    if last_user == Some(at) && !tools.is_empty() {
                        p.control("[AVAILABLE_TOOLS]").control(gap).control("[");
                        for (i, tool) in tools.iter().enumerate() {
                            p.control(if i > 0 { ", " } else { "" })
                                .control("{\"type\": \"function\", \"function\": {")
                                .data(&v3_function(tool))
                                .control("}}");
                        }
                        p.control("][/AVAILABLE_TOOLS]");
                    }
                    p.control("[INST]").control(gap);
                    if let Some(system) = system.filter(|_| at + 1 == turns.len()) {
                        p.data(system).control("\n\n");
                    }
                    p.data(&turn.text()).control("[/INST]");
                }
                Role::Assistant => {
                    if turn.calls.is_empty() {
                        let text = turn.text();
                        p.control(gap)
                            .data(if gap.is_empty() { &text } else { text.trim() });
                    } else {
                        p.control(TOOL_CALLS).control(gap);
                        calls(p, &turn.calls, &mut ids);
                    }
                    p.control(EOS).close();
                }
                _ => {
                    p.control("[TOOL_RESULTS]")
                        .control(gap)
                        .control("{\"content\": ")
                        .data(&turn.text())
                        .control(", \"call_id\": \"")
                        .control(&ids.answer(turn.message)?)
                        .control("\"}[/TOOL_RESULTS]");
                }
            }
        }
        Ok(())
    }

    fn v7(&self, p: &mut Pieces, turns: &[Turn], tools: &[String]) -> Result<(), String> {
        let mut ids = Ids::default();
        let last_user = turns.iter().rposition(|t| t.role == Role::User);
        for (at, turn) in turns.iter().enumerate() {
            match turn.role {
                Role::System => {
                    p.control("[SYSTEM_PROMPT]")
                        .data(&turn.text())
                        .control("[/SYSTEM_PROMPT]")
                        .close();
                }
                Role::User => {
                    if last_user == Some(at) && !tools.is_empty() {
                        let tools = tools.iter().map(|tool| v7_tool(tool)).collect();
                        p.control("[AVAILABLE_TOOLS]")
                            .data(&tojson(&Value::Array(tools)))
                            .control("[/AVAILABLE_TOOLS]");
                    }
                    p.control("[INST]");
                    for (pictures, text) in &turn.parts {
                        for span in *pictures {
                            p.tokens(span.clone());
                        }
                        p.data(text);
                    }
                    p.control("[/INST]");
                }
                Role::Assistant => {
                    p.data(&turn.text());
                    if !turn.calls.is_empty() {
                        p.control(TOOL_CALLS);
                        calls(p, &turn.calls, &mut ids);
                    }
                    p.control(EOS).close();
                }
                Role::Tool => {
                    p.control("[TOOL_RESULTS]")
                        .control(&ids.answer(turn.message)?)
                        .control("[TOOL_CONTENT]")
                        .data(&turn.text())
                        .control("[/TOOL_RESULTS]");
                }
            }
        }
        Ok(())
    }

    /// How an answer's calls are read: a list after `[TOOL_CALLS]`, to the
    /// end of the turn.
    pub fn turn_calls(&self) -> TurnCalls {
        TurnCalls {
            opens: Opens::Marker(TOOL_CALLS.into()),
            parse: parse_calls,
        }
    }

    /// The token an answer's calls open on, where the template has any.
    pub fn call_marker(&self) -> Option<&'static str> {
        self.tools.then_some(TOOL_CALLS)
    }

    /// The grammar a forced call is held to past [`Self::call_marker`]:
    /// calls to the tools named.
    pub fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String> {
        if !self.tools {
            return None;
        }
        let names: Vec<String> = tools
            .iter()
            .filter_map(|tool| {
                let tool: Value = serde_json::from_str(tool).ok()?;
                let name = function(&tool)["name"].as_str()?;
                Some(format!("\"{name}\""))
            })
            .collect();
        if names.is_empty() {
            return None;
        }
        let names = names.join(" | ");
        let gap = self.format.gap();
        let more = if one { "" } else { r#" (", " call)*"# };
        Some(format!(
            r#"root ::= "{gap}[" call{more} "]"
call ::= "{{\"name\": \"" tool-name "\", \"arguments\": " json-object "}}"
tool-name ::= {names}
{JSON_GRAMMAR}"#
        ))
    }
}

impl Turn<'_> {
    fn text(&self) -> String {
        self.parts.iter().map(|(_, text)| text.as_str()).collect()
    }
}

/// `messages` with each run of one role's as one turn, their texts a blank
/// line apart; system messages and results stay apart.
fn turns<'a>(messages: &'a [Message], spans: &'a [Vec<Vec<u32>>]) -> Vec<Turn<'a>> {
    let mut turns: Vec<Turn> = Vec::new();
    for (at, m) in messages.iter().enumerate() {
        let pictures = spans.get(at).map_or(&[][..], Vec::as_slice);
        let joins = matches!(m.role, Role::User | Role::Assistant);
        match turns.last_mut().filter(|t| joins && t.role == m.role) {
            Some(turn) => {
                turn.calls.extend(&m.tool_calls);
                match turn.parts.last_mut() {
                    Some((_, text)) if pictures.is_empty() => {
                        if !text.is_empty() && !m.content.is_empty() {
                            text.push_str("\n\n");
                        }
                        text.push_str(&m.content);
                    }
                    _ => turn.parts.push((pictures, m.content.clone())),
                }
            }
            None => turns.push(Turn {
                role: m.role,
                parts: vec![(pictures, m.content.clone())],
                calls: m.tool_calls.iter().collect(),
                message: m,
            }),
        }
    }
    turns
}

fn sys(p: &mut Pieces, turns: &[Turn], system: Option<&str>) {
    for (at, turn) in turns.iter().enumerate() {
        let text = turn.text();
        if turn.role == Role::User {
            p.control(BOS).control("[INST] ");
            match system.filter(|_| at == 0) {
                // The two are trimmed as one text.
                Some(system) => {
                    let text = text.trim_end();
                    p.control("<<SYS>>\n")
                        .data(system)
                        .control("\n<</SYS>>")
                        .control(if text.is_empty() { "" } else { "\n\n" })
                        .data(text);
                }
                None => _ = p.data(text.trim()),
            }
            p.control(" [/INST]");
        } else {
            p.control(" ")
                .data(text.trim())
                .control(" ")
                .control(EOS)
                .close();
        }
    }
}

/// The next user turn opens on plain text, so no message's end is marked.
fn v1(p: &mut Pieces, turns: &[Turn], system: Option<&str>) {
    p.control(BOS);
    let mut system = system.filter(|s| !s.is_empty());
    let mut user = |p: &mut Pieces, text: &str, answered: bool| {
        p.control(" [INST] ");
        if let Some(system) = system.take() {
            p.data(system).control("\n\n");
        }
        p.data(text).control(" [/INST]");
        if answered {
            p.control(" ");
        }
    };
    // A conversation opens on a user turn, an empty one if it must.
    if turns.first().is_none_or(|t| t.role != Role::User) {
        user(p, "", !turns.is_empty());
    }
    for (at, turn) in turns.iter().enumerate() {
        if turn.role == Role::User {
            let answered = turns.get(at + 1).is_some_and(|t| t.role == Role::Assistant);
            user(p, &turn.text(), answered);
        } else {
            p.data(&turn.text()).control(EOS);
        }
    }
}

/// A turn's calls, as the list that follows `[TOOL_CALLS]`.
fn calls(p: &mut Pieces, calls: &[&ToolCall], ids: &mut Ids) {
    p.control("[");
    for (i, call) in calls.iter().enumerate() {
        let arguments = if call.arguments.is_empty() {
            "{}".to_string()
        } else {
            retojson(&call.arguments)
        };
        p.control(if i > 0 { ", " } else { "" })
            .control("{\"name\": \"")
            .data(&call.name)
            .control("\", \"arguments\": ")
            .data(&arguments)
            .control(", \"id\": \"")
            .control(&ids.call(&call.id, &call.name))
            .control("\"}");
    }
    p.control("]");
}

/// A tool's `function`, or the tool itself where it is one.
fn function(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

/// The inside of a tool's `function` as v3's template writes it: its text
/// values between quotes as they are, unescaped, and no `return`.
fn v3_function(tool: &str) -> String {
    let tool: Value = serde_json::from_str(tool).unwrap_or_default();
    let items: Vec<String> = function(&tool)
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(key, _)| *key != "return")
        .map(|(key, value)| match value {
            Value::String(text) => format!("\"{key}\": \"{text}\""),
            other => format!("\"{key}\": {}", tojson(other)),
        })
        .collect();
    items.join(", ")
}

/// A tool as v7's template writes it: these keys, in this order.
fn v7_tool(tool: &str) -> Value {
    let tool: Value = serde_json::from_str(tool).unwrap_or_default();
    let function = function(&tool);
    let stated = |key: &str, default: Value| {
        function
            .get(key)
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or(default)
    };
    json!({
        "type": tool.get("type").cloned().unwrap_or(json!("function")),
        "function": {
            "name": function["name"],
            "description": stated("description", json!("")),
            "parameters": stated("parameters", json!({})),
        },
    })
}

/// `[{"name": …, "arguments": {…}}, …]` and nothing else.
fn parse_calls(text: &str) -> Option<CallList> {
    let Ok(Value::Array(calls)) = serde_json::from_str(text.trim()) else {
        return None;
    };
    if calls.is_empty() {
        return None;
    }
    calls
        .iter()
        .map(|call| {
            let arguments = match call.get("arguments")? {
                // Their JSON text, as the API carries them.
                Value::String(text) => serde_json::from_str(text).ok()?,
                other => other.clone(),
            };
            arguments.as_object()?;
            Some((call["name"].as_str()?.to_string(), arguments.to_string()))
        })
        .collect()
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

    fn variant(format: &str) -> Variant {
        Variant::of_args(&json!({"format": format})).unwrap()
    }

    fn request(messages: &[(Role, &str)]) -> ChatRequest {
        ChatRequest::new(messages.iter().map(|&(r, c)| Message::text(r, c)).collect())
    }

    fn written(v: &Variant, req: &ChatRequest) -> Result<String, String> {
        v.write(req, 1_797_292_800, &[]).map(|p| p.text())
    }

    #[test]
    fn a_variant_is_read_from_driver_args_and_refused_by_name() {
        assert!(variant("v3").tools);
        assert!(!variant("v1").tools);
        let refused = |args: Value| Variant::of_args(&args).unwrap_err();
        assert!(refused(json!({})).contains("driver_args.format"));
        assert!(refused(Value::Null).contains("`format`"));
        assert!(refused(json!({"format": "v2"})).contains("driver_args.format"));
        assert!(refused(json!({"format": "v1", "tools": true})).contains("driver_args.tools"));
        assert!(refused(json!({"format": "v7", "tools": 1})).contains("driver_args.tools"));
        assert!(refused(json!({"format": "v7", "default_system": 1})).contains("default_system"));
        assert!(refused(json!({"format": "v7", "bos": "x"})).contains("`bos`"));
    }

    #[test]
    fn a_default_system_message_is_dated_and_an_empty_one_is_none() {
        let args = |text: &str| json!({"format": "v7", "default_system": text});
        let v = |text| Variant::of_args(&args(text)).unwrap();
        let user = request(&[(Role::User, "hi")]);
        assert_eq!(
            written(&v("{today}, after {yesterday}."), &user).unwrap(),
            "<s>[SYSTEM_PROMPT]2026-12-15, after 2026-12-14.[/SYSTEM_PROMPT][INST]hi[/INST]"
        );
        assert_eq!(written(&v(""), &user).unwrap(), "<s>[INST]hi[/INST]");
        // The request's own takes its place, an empty one too.
        let own = request(&[(Role::System, ""), (Role::User, "hi")]);
        assert_eq!(
            written(&v("x"), &own).unwrap(),
            "<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][INST]hi[/INST]"
        );
    }

    #[test]
    fn what_a_template_cannot_hold_is_refused_by_name() {
        let mut req = request(&[(Role::User, "hi")]);
        req.tools = vec![r#"{"type":"function","function":{"name":"f"}}"#.into()];
        let devstral = Variant::of_args(&json!({"format": "v7", "tools": false})).unwrap();
        for v in [&variant("sys"), &variant("v1"), &devstral] {
            assert!(written(v, &req).unwrap_err().contains("`tools`"));
            assert_eq!(v.tool_call_grammar(&req.tools, true), None);
        }
        req.tool_choice = ToolChoice::None;
        assert_eq!(written(&devstral, &req).unwrap(), "<s>[INST]hi[/INST]");
        let result = request(&[(Role::User, "hi"), (Role::Tool, "7")]);
        assert!(written(&devstral, &result).unwrap_err().contains("results"));
        assert!(
            written(&variant("v7"), &result)
                .unwrap_err()
                .contains("answers no call")
        );
        let later = request(&[(Role::User, "a"), (Role::System, "s"), (Role::User, "b")]);
        for v in ["sys", "v3", "v3_tight"] {
            assert!(
                written(&variant(v), &later)
                    .unwrap_err()
                    .contains("ahead of")
            );
        }
        let mut picture = request(&[(Role::User, "hi")]);
        picture.messages[0].images.push(vec![0]);
        assert!(
            written(&variant("v3"), &picture)
                .unwrap_err()
                .contains("pictures")
        );
        assert!(written(&variant("v7"), &picture).is_ok());
    }

    #[test]
    fn pictures_stand_ahead_of_their_messages_text() {
        let req = request(&[(Role::User, "a"), (Role::User, "b"), (Role::User, "c")]);
        let spans = [vec![], vec![vec![901, 902]], vec![]];
        let encoded = variant("v7").write(&req, 0, &spans).unwrap().encode(|run| {
            run.iter()
                .flat_map(|(_, text)| text.bytes().map(u32::from))
                .collect()
        });
        let mut want: Vec<u32> = "<s>[INST]a".bytes().map(u32::from).collect();
        want.extend([901, 902]);
        want.extend("b\n\nc[/INST]".bytes().map(u32::from));
        assert_eq!(encoded.tokens, want);
    }

    #[test]
    fn calls_are_a_list_of_names_and_arguments() {
        let f = ("f".to_string(), r#"{"a":1}"#.to_string());
        assert_eq!(
            parse_calls(r#" [{"name": "f", "arguments": {"a": 1}, "id": "abcdefghi"}]"#),
            Some(vec![f.clone()])
        );
        assert_eq!(
            parse_calls(
                r#"[{"name": "f", "arguments": "{\"a\": 1}"}, {"name": "f", "arguments": {"a": 1}}]"#
            ),
            Some(vec![f.clone(), f])
        );
        for text in [
            "",
            "[]",
            "[1]",
            r#"[{"name": "f"}]"#,
            r#"[{"name": "f", "arg"#,
        ] {
            assert_eq!(parse_calls(text), None, "{text}");
        }
    }

    /// Whether the host's engine takes all of `text` under `grammar`, and
    /// may end there.
    fn admits(grammar: &str, text: &str) -> bool {
        let bytes = std::sync::Arc::new(tokenizer::Tokenizer::from_vocab(&[]));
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
        for (v, gap) in [("v3", " "), ("v3_tight", ""), ("v7", "")] {
            let v = variant(v);
            let one = r#"{"name": "f", "arguments": {"a": [1, "]"]}}"#;
            let two = format!(r#"{one}, {{"name": "g", "arguments": {{}}}}"#);
            let grammar = |one| v.tool_call_grammar(&tools, one).unwrap();
            let text = |calls: &str| format!("{gap}[{calls}]");
            assert!(admits(&grammar(true), &text(one)));
            assert!(!admits(&grammar(true), &text(&two)));
            assert!(admits(&grammar(false), &text(&two)));
            assert!(!admits(
                &grammar(false),
                &text(&one.replace("\"f\"", "\"h\""))
            ));
            assert_eq!(parse_calls(&text(&two)).unwrap().len(), 2);
        }
    }
}
