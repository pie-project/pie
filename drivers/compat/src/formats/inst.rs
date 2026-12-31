//! The templates that put a user's message between `[INST]` and `[/INST]`,
//! as the releases write them. They are one lineage and differ in ways that
//! do not vary apart, so a deployment names the whole form ([`Format`]) in
//! its `args`, never the model.

pub mod ids;
pub mod system;

use std::rc::Rc;

use crate::args::Args;
use crate::request::tool_name;
use crate::vision::Vision;
use crate::{ChatRequest, Effort, Message, ResponseFormat, Role, ToolCall, ToolChoice};
use inferlet::date::ymd;
use inferlet::demux::{CallList, Opens, TurnCalls};
use inferlet::pieces::{Pieces, Span};
use inferlet::stand_in::{CHARS, literal};
use serde_json::{Value, json};

use ids::Ids;

pub const BOS: &str = "<s>";
const EOS: &str = "</s>";
const TOOL_CALLS: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";
const THINK: &str = "[THINK]";
const END_THINK: &str = "[/THINK]";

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
    /// V7, Mistral Small 3.1's and Devstral's: a system turn between
    /// `[SYSTEM_PROMPT]` marks; results marked by their call's id.
    V7,
    /// V13, Devstral Small 2's and Ministral 3's: V15's turns, with no model
    /// settings and no reasoning.
    V13,
    /// `"ministral3_reasoning"`: V13, the answer's reasoning between `[THINK]`
    /// marks, which the model opens itself, and replayed.
    V13Think,
    /// `"v15"`, Mistral 5's (mistral-common's `InstructTokenizerV15`): V7's
    /// turns; the tools and the model settings (the reasoning effort, a JSON
    /// `response_format`'s schema) ahead of the first user turn; each call
    /// `[TOOL_CALLS]name[ARGS]{…}`, results without ids; the answer's
    /// reasoning between `[THINK]` marks, which the model opens itself.
    V15,
}

impl Format {
    fn calls_tools(self) -> bool {
        matches!(
            self,
            Self::V3 | Self::V3Tight | Self::V7 | Self::V13 | Self::V13Think | Self::V15
        )
    }

    /// What the template writes after a marker.
    fn gap(self) -> &'static str {
        if self == Self::V3 { " " } else { "" }
    }
}

/// The template as `args` state it: `{ format, default_system, tools }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    pub format: Format,
    /// The system message of a conversation that gives none, its `{today}`
    /// and `{yesterday}` the request's dates; `""` writes none.
    pub default_system: String,
    /// The release's template describes tools. A format that has none
    /// cannot.
    pub tools: bool,
    /// How the release reads a picture, where it reads any.
    pub vision: Option<Vision>,
}

/// Messages of one role in a row, which the templates read as one.
struct Turn<'a> {
    role: Role,
    /// Text, each stretch after its pictures.
    parts: Vec<(&'a [Span], String)>,
    calls: Vec<&'a ToolCall>,
    message: &'a Message,
}

/// A format's name, and what it reads as.
type Named = (&'static str, fn() -> Variant);

/// What a model's `format` names.
const FORMATS: &[Named] = &[
    ("sys", || Variant::of(Format::Sys)),
    ("v1", || Variant::of(Format::V1)),
    ("v3", || Variant::of(Format::V3)),
    ("v3_tight", || Variant::of(Format::V3Tight)),
    ("devstral", || Variant {
        default_system: system::DEVSTRAL.into(),
        tools: false,
        ..Variant::of(Format::V7)
    }),
    ("mistral_small_3p1", || Variant {
        default_system: system::MISTRAL_SMALL_3P1.into(),
        ..Variant::of(Format::V7)
    }),
    ("devstral2", || v13(system::DEVSTRAL2.into())),
    ("ministral3_3b", || ministral3("3B")),
    ("ministral3_8b", || ministral3("8B")),
    ("ministral3_14b", || ministral3("14B")),
    ("ministral3_reasoning", || Variant {
        format: Format::V13Think,
        ..v13(system::MINISTRAL3_REASONING.into())
    }),
    ("v15", || Variant::of(Format::V15)),
];

fn v13(default_system: String) -> Variant {
    Variant {
        default_system,
        ..Variant::of(Format::V13)
    }
}

fn ministral3(size: &str) -> Variant {
    v13(system::MINISTRAL3.replace("{size}", size))
}

/// The reasoning effort the V15 releases take where a request states none.
const V15_EFFORT: &str = "high";

impl Variant {
    fn of(format: Format) -> Self {
        Self {
            format,
            default_system: String::new(),
            tools: format.calls_tools(),
            vision: None,
        }
    }

    /// The variant `args` states; what this driver does not read is
    /// refused by name.
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let mut args = Args::of("`[INST]`", model, args)?;
        let mut variant = args.format(FORMATS)?();
        if let Some(text) = args.text("default_system")? {
            variant.default_system = text;
        }
        args.flag("tools", &mut variant.tools)?;
        variant.vision = args.vision()?;
        args.finish()?;
        if variant.tools && !variant.format.calls_tools() {
            return Err("`args.tools`: this `format` writes no tools".into());
        }
        Ok(variant)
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
        } else if !matches!(
            self.format,
            Format::V7 | Format::V13 | Format::V13Think | Format::V15
        ) && req.messages.iter().any(|m| !m.images.is_empty())
        {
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
        spans: &[Vec<Span>],
    ) -> Result<Pieces, String> {
        if let Some(why) = self.refuses(req) {
            return Err(why.into());
        }
        let mut turns = turns(&req.messages, spans);
        let given = turns.first().is_some_and(|t| t.role == Role::System);
        let default = (!given && !self.default_system.is_empty()).then(|| self.default_text(time));
        let tools: &[String] = if self.tools { &req.tools } else { &[] };
        let mut p = Pieces::new();
        if matches!(
            self.format,
            Format::V7 | Format::V13 | Format::V13Think | Format::V15
        ) {
            p.control(BOS);
            if let Some(text) = &default {
                p.control("[SYSTEM_PROMPT]")
                    .control(text)
                    .control("[/SYSTEM_PROMPT]")
                    .close();
            }
            match self.format {
                Format::V15 => v15(&mut p, &turns, tools, Some(&v15_settings(req)?), true),
                Format::V13 | Format::V13Think => {
                    v15(&mut p, &turns, tools, None, self.think().is_some());
                }
                _ => self.v7(&mut p, &turns, tools)?,
            }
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
                            p.span(span.clone());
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

    /// Whether each call has a `[TOOL_CALLS]` of its own.
    fn calls_apart(&self) -> bool {
        matches!(self.format, Format::V13 | Format::V13Think | Format::V15)
    }

    /// How an answer's calls are read: a list after `[TOOL_CALLS]`, or
    /// V13's and V15's calls each after its own, to the end of the turn.
    /// `tools` are those the request declares.
    pub fn turn_calls(&self, tools: &[String]) -> TurnCalls {
        TurnCalls {
            opens: Opens::Marker(TOOL_CALLS.into()),
            parse: if self.calls_apart() {
                let named: Vec<String> = tools.iter().filter_map(|t| tool_name(t)).collect();
                Rc::new(move |text| parse_v15_calls(text, &named))
            } else {
                Rc::new(parse_calls)
            },
        }
    }

    /// The tokens that open and close the answer's reasoning, where the
    /// template has any.
    pub fn think(&self) -> Option<(&'static str, &'static str)> {
        matches!(self.format, Format::V13Think | Format::V15).then_some((THINK, END_THINK))
    }

    /// The special tokens [`Self::tool_call_grammar`] writes by stand-ins
    /// ([`CHARS`], in order); none where it opens past [`Self::call_marker`].
    pub fn stood_in(&self) -> &'static [&'static str] {
        match self.format {
            Format::V13 => &[TOOL_CALLS, ARGS],
            Format::V13Think | Format::V15 => &[TOOL_CALLS, ARGS, THINK, END_THINK],
            _ => &[],
        }
    }

    /// The token an answer's calls open on, where the template has any.
    pub fn call_marker(&self) -> Option<&'static str> {
        self.tools.then_some(TOOL_CALLS)
    }

    /// The grammar a forced call is held to past [`Self::call_marker`]:
    /// calls to the tools named. V15's holds the whole answer, a reasoning
    /// block first if the model opens one, its markers by stand-ins
    /// ([`Self::stood_in`]).
    pub fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String> {
        if !self.tools {
            return None;
        }
        if self.calls_apart() {
            return v15_grammar(tools, one, self.think().is_some());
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
fn turns<'a>(messages: &'a [Message], spans: &'a [Vec<Span>]) -> Vec<Turn<'a>> {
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

/// V15's turns: V7's, with the tools and the `settings` ahead of the first
/// user turn, reasoning replayed, calls without ids and each run of results
/// in the order of the calls they answer. V13 has no `settings`: its texts and
/// results are written as they come, reasoning left out.
fn v15(p: &mut Pieces, turns: &[Turn], tools: &[String], settings: Option<&str>, thinks: bool) {
    let first_user = turns.iter().position(|t| t.role == Role::User);
    let mut called: Vec<&str> = Vec::new();
    let mut at = 0;
    while at < turns.len() {
        let turn = &turns[at];
        match turn.role {
            Role::System => {
                p.control("[SYSTEM_PROMPT]")
                    .data(&turn.text())
                    .control("[/SYSTEM_PROMPT]")
                    .close();
            }
            Role::User => {
                if first_user == Some(at) {
                    if !tools.is_empty() {
                        let tools = tools.iter().map(|tool| v7_tool(tool)).collect();
                        p.control("[AVAILABLE_TOOLS]")
                            .data(&tojson(&Value::Array(tools)))
                            .control("[/AVAILABLE_TOOLS]");
                    }
                    if let Some(settings) = settings {
                        p.control("[MODEL_SETTINGS]")
                            .data(settings)
                            .control("[/MODEL_SETTINGS]");
                    }
                }
                p.control("[INST]");
                for (pictures, text) in &turn.parts {
                    for span in *pictures {
                        p.span(span.clone());
                    }
                    p.data(text);
                }
                p.control("[/INST]");
            }
            Role::Assistant => {
                let reasoning = &turn.message.reasoning;
                let text = turn.text();
                if !thinks || reasoning.is_empty() {
                    // V15's text alone loses its trailing spaces.
                    p.data(settings.map_or(text.as_str(), |_| text.trim_end_matches(' ')));
                } else {
                    p.control(THINK)
                        .data(reasoning)
                        .control(END_THINK)
                        .data(&text);
                }
                for call in &turn.calls {
                    p.control(TOOL_CALLS)
                        .data(&call.name)
                        .control(ARGS)
                        .data(&v15_arguments(&call.arguments));
                }
                p.control(EOS).close();
                called = turn.calls.iter().map(|c| c.id.as_str()).collect();
            }
            Role::Tool => {
                let run = turns[at..].iter().take_while(|t| t.role == Role::Tool);
                let mut results: Vec<&Turn> = run.collect();
                let place = |t: &&Turn| {
                    let id = t.message.tool_call_id.as_deref();
                    id.and_then(|id| called.iter().position(|c| *c == id))
                        .unwrap_or(usize::MAX)
                };
                if settings.is_some() {
                    results.sort_by_key(place);
                }
                at += results.len();
                for result in results {
                    p.control("[TOOL_RESULTS]")
                        .data(&result.text())
                        .control("[/TOOL_RESULTS]");
                }
                continue;
            }
        }
        at += 1;
    }
}

/// The model settings V15 writes of `req`, top-level keys sorted: a JSON
/// `response_format`'s schema, and the reasoning effort, `low`, `high` (where
/// the request states none) or `max`; the release takes no other.
fn v15_settings(req: &ChatRequest) -> Result<String, String> {
    let effort = match req.effort {
        _ if req.effort_none => None,
        None | Some(Effort::High) => Some(V15_EFFORT),
        Some(Effort::Low) => Some("low"),
        Some(Effort::Xhigh) => Some("max"),
        Some(Effort::Medium) => None,
    };
    let effort = effort
        .ok_or("`reasoning_effort`: this model takes `low`, `high` or `max`, and no other")?;
    let mut settings = serde_json::Map::new();
    match &req.response_format {
        ResponseFormat::JsonObject => {
            let any = json!({"anyOf": [{"type": "object"}, {"type": "array"}]});
            settings.insert("json_schema".into(), any);
        }
        ResponseFormat::JsonSchema(schema) => {
            let schema =
                serde_json::from_str(schema).map_err(|e| format!("response_format schema: {e}"))?;
            settings.insert("json_schema".into(), schema);
        }
        _ => {}
    }
    settings.insert("reasoning_effort".into(), json!(effort));
    Ok(tojson(&Value::Object(settings)))
}

/// A call's arguments as V15 writes them: their JSON as `tojson` writes
/// it, `{}` for none, and text that is not JSON as a JSON string.
fn v15_arguments(text: &str) -> String {
    if text.is_empty() {
        return "{}".into();
    }
    let value = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.into()));
    tojson(&value)
}

/// The whole answer of a forced V13 or V15 call: a reasoning block if the model
/// opens one (`thinks`), then the calls to the tools named, each marker by its
/// stand-in.
fn v15_grammar(tools: &[String], one: bool, thinks: bool) -> Option<String> {
    let names: Vec<String> = tools
        .iter()
        .filter_map(|tool| {
            let tool: Value = serde_json::from_str(tool).ok()?;
            literal(function(&tool)["name"].as_str()?).ok()
        })
        .collect();
    if names.is_empty() {
        return None;
    }
    let names = names.join(" | ");
    // Each stand-in is a literal of its own: an escape takes every hex
    // digit behind it.
    let [calls, args, think, end_think] = CHARS.map(|c| format!("\\x{:02x}", c as u32));
    let more = if one { "" } else { " call*" };
    let (opens, block) = if thinks {
        let block = format!("think ::= \"{think}\" [^{calls}-{end_think}]* \"{end_think}\"\n");
        ("think? ", block)
    } else {
        ("", String::new())
    };
    Some(format!(
        r#"root ::= {opens}call{more}
{block}call ::= "{calls}" tool-name "{args}" json-object
tool-name ::= {names}
{JSON_GRAMMAR}"#
    ))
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

/// V15's `name[ARGS]{…}` calls, each after its own `[TOOL_CALLS]`, and
/// nothing else. A small release often leaves `[ARGS]` out: a call of a tool
/// `named` reads without it.
fn parse_v15_calls(text: &str, named: &[String]) -> Option<CallList> {
    text.split(TOOL_CALLS)
        .map(|call| {
            let (name, arguments) = call.split_at(call.find('{')?);
            let name = match name.split_once(ARGS) {
                Some((name, gap)) if gap.trim().is_empty() => name.trim(),
                None if named.iter().any(|tool| tool == name.trim()) => name.trim(),
                _ => return None,
            };
            let arguments: Value = serde_json::from_str(arguments.trim()).ok()?;
            (!name.is_empty()).then(|| (name.to_string(), arguments.to_string()))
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

    /// What Devstral Small 2's own template renders of a call and its result.
    #[test]
    fn v13_writes_what_its_template_renders() {
        let call = |id: &str, arguments: &str| ToolCall {
            id: id.into(),
            name: "f".into(),
            arguments: arguments.into(),
        };
        let asked = Message {
            reasoning: "left out".into(),
            tool_calls: vec![call("a", r#"{"a":1}"#), call("b", "")],
            ..Message::text(Role::Assistant, "On it. ")
        };
        let mut req = ChatRequest::new(vec![
            Message::text(Role::System, "S"),
            Message::text(Role::User, "one"),
            asked,
            Message::text(Role::Tool, "r1"),
            Message::text(Role::Tool, "r2"),
            Message::text(Role::User, "two"),
        ]);
        let tool = r#"{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}"#;
        req.tools = vec![tool.into()];
        let model = json!({"format": "devstral2"});
        let v13 = Variant::stated(&model, &Value::Null).unwrap();
        let wrote = |req: &ChatRequest| {
            let spans = vec![Vec::new(); req.messages.len()];
            v13.write(req, 0, &spans).unwrap().text()
        };
        assert_eq!(
            wrote(&req),
            r#"<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "", "parameters": {"type": "object"}}}][/AVAILABLE_TOOLS][INST]one[/INST]On it. [TOOL_CALLS]f[ARGS]{"a": 1}[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS][INST]two[/INST]"#
        );
        let grammar = v13.tool_call_grammar(&req.tools, false).unwrap();
        assert!(
            grammar.starts_with("root ::= call call*\ncall ::= "),
            "{grammar}"
        );
        // Its tokenizer has no `[THINK]`.
        assert_eq!(v13.think(), None);
        assert_eq!(v13.stood_in(), [TOOL_CALLS, ARGS]);
    }

    /// A call without `[ARGS]` is one where it names a tool the request
    /// declares, and text as it came where it does not or is no JSON object:
    /// nothing of either goes out before the turn ends.
    #[test]
    fn a_call_reads_without_its_args_mark() {
        let model = json!({"format": "devstral2"});
        let v13 = Variant::stated(&model, &Value::Null).unwrap();
        let tools = [r#"{"type":"function","function":{"name":"f"}}"#.to_string()];
        let read = |text: &str| (v13.turn_calls(&tools).parse)(text);
        let called = |arguments: &str| ("f".to_string(), arguments.to_string());
        assert_eq!(
            read(r#"f{"a": "[ARGS]{"}"#),
            Some(vec![called(r#"{"a":"[ARGS]{"}"#)])
        );
        assert_eq!(
            read(r#"f[ARGS]{"a": 1}[TOOL_CALLS]f{}"#),
            Some(vec![called(r#"{"a":1}"#), called("{}")])
        );
        for text in [r#"g{"a": 1}"#, r#"f({"a": 1})"#, r#"f{"a": 1} and"#, "f"] {
            assert_eq!(read(text), None, "{text}");
        }
    }

    /// What Ministral 3 Reasoning's own template renders of a thought and a
    /// call, and of an answer that had none.
    #[test]
    fn a_reasoning_release_replays_what_it_thought() {
        let asked = Message {
            reasoning: "why".into(),
            tool_calls: vec![ToolCall {
                id: "a".into(),
                name: "f".into(),
                arguments: r#"{"a":1}"#.into(),
            }],
            ..Message::text(Role::Assistant, "On it. ")
        };
        let req = ChatRequest::new(vec![
            Message::text(Role::System, "S"),
            Message::text(Role::User, "one"),
            asked,
            Message::text(Role::Tool, "r1"),
            Message::text(Role::Assistant, "Done. "),
            Message::text(Role::User, "two"),
        ]);
        let model = json!({"format": "ministral3_reasoning"});
        let thinks = Variant::stated(&model, &Value::Null).unwrap();
        let spans = vec![Vec::new(); req.messages.len()];
        assert_eq!(
            thinks.write(&req, 0, &spans).unwrap().text(),
            r#"<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][INST]one[/INST][THINK]why[/THINK]On it. [TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS]Done. </s>[INST]two[/INST]"#
        );
        assert_eq!(thinks.think(), Some((THINK, END_THINK)));
    }
}
