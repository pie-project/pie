//! Inkling's chat templates as the releases write them: every part of a turn
//! is a message of its own, `<|message_{role}|>{name}<|content_{kind}|>` and
//! its body up to `<|end_message|>`. The tools are one system message, the
//! thinking effort, a number, is another ahead of the first message that is
//! no system message, and the model's turn ends on
//! `<|content_model_end_sampling|>`. The releases are two forms
//! ([`Form`]), and a model's meta states where it differs from its form's:
//! `efforts`, the numbers of the efforts by name; `default_effort`, the one
//! of a request that states none; `identity`, a line that opens the first
//! system message, or is one where a conversation has none, and
//! `identity_word`, whose presence in that message leaves the line out; and
//! `opens_answer`, whether the prompt opens the answer where thinking is off;
//! and `vision`, whether it takes pictures, which its route may turn off.
//! A picture is a message of its own, a user's or a tool's.

pub mod demux;
pub mod frame;

use crate::args::Args;
use crate::vision::Vision;
use crate::{ChatRequest, Effort, Message, Part, Role, Thinking, ToolCall};
use inferlet::pieces::{Pieces, Span};
use serde_json::{Map, Value, json};

pub const MODEL: &str = "<|message_model|>";
const USER: &str = "<|message_user|>";
const SYSTEM: &str = "<|message_system|>";
const TOOL: &str = "<|message_tool|>";
pub const TEXT: &str = "<|content_text|>";
const IMAGE: &str = "<|content_image|>";
pub const THINKING: &str = "<|content_thinking|>";
pub const CALL: &str = "<|content_invoke_tool_json|>";
pub const END: &str = "<|end_message|>";
pub const END_SAMPLING: &str = "<|content_model_end_sampling|>";

/// The literals of the tokens that end the model's turn.
pub const STOPS: [&str; 2] = [END_SAMPLING, "<|endoftext|>"];

/// A release's form of the template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// Inkling and Inkling-Small: the prompt ends on the model's
    /// `<|message_model|>`, and a past call's arguments are sorted by key
    /// throughout.
    Inkling,
    /// Inkling 2: the prompt ends with the last message, the model opening
    /// its own, and a past call's arguments are sorted at the top alone.
    Inkling2,
}

/// What a model's `format` names.
const FORMATS: &[(&str, Form)] = &[("inkling", Form::Inkling), ("inkling2", Form::Inkling2)];

/// The efforts by name, and the number Inkling and Inkling 2 write for each.
const EFFORTS: [(&str, &str); 5] = [
    ("minimal", "0.1"),
    ("low", "0.2"),
    ("medium", "0.7"),
    ("high", "0.9"),
    ("xhigh", "0.99"),
];

/// Where among [`EFFORTS`] the one of `name` is.
fn place(name: &str) -> Result<usize, String> {
    let place = EFFORTS.iter().position(|(known, _)| *known == name);
    place.ok_or_else(|| {
        let known = crate::args::one_of(&EFFORTS);
        format!("the model states the effort {name:?}, and an effort is {known}")
    })
}

/// What of its own turn the prompt opens for the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cue {
    Nothing,
    /// Its `<|message_model|>`.
    Message,
    /// Its answer: a message of text.
    Answer,
}

/// The template as a model states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Format {
    form: Form,
    /// What each of [`EFFORTS`] is written as.
    levels: [String; 5],
    /// The effort of a request that states none, by its place.
    default_effort: usize,
    identity: Option<String>,
    identity_word: Option<String>,
    opens_answer: bool,
    /// How it reads a picture, where it takes any (Inkling 2).
    pub vision: Option<Vision>,
}

impl Format {
    /// The form the model's `format` names; what this driver does not read is
    /// refused by name.
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let mut args = Args::of("Inkling", model, args)?;
        let form = args.format(FORMATS)?;
        let released = form == Form::Inkling2;
        let sees = args.model_flag("vision")?.unwrap_or(released);
        if sees && !released {
            return Err("the model's meta states `vision`, and its format reads none".into());
        }
        let mut vision = sees;
        args.flag("vision", &mut vision)?;
        if vision && !sees {
            return Err(
                "`args.vision` may only turn off pictures the model takes, and this model takes \
                 none"
                    .into(),
            );
        }
        let mut format = Self {
            form,
            levels: EFFORTS.map(|(_, level)| level.into()),
            default_effort: place("high")?,
            identity: args.model_text("identity")?.map(String::from),
            identity_word: args.model_text("identity_word")?.map(str::to_lowercase),
            opens_answer: args.model_flag("opens_answer")?.unwrap_or(false),
            vision: vision.then(Vision::inkling2),
        };
        for (name, level) in args.model_table("efforts")?.into_iter().flatten() {
            if !level.as_f64().is_some_and(|n| (0.0..1.0).contains(&n)) {
                return Err(format!(
                    "the model's effort {name:?} is a number from 0 up to 1, not {level}"
                ));
            }
            format.levels[place(name)?] = level.to_string();
        }
        if let Some(name) = args.model_text("default_effort")? {
            format.default_effort = place(name)?;
        }
        args.finish()?;
        Ok(format)
    }

    /// What the prompt for `req` ends on. A forced call is none of an
    /// answer's text, so its messages are left to the model.
    pub fn request_cue(&self, req: &ChatRequest) -> Cue {
        self.cue_kind(req.thinking != Thinking::Disabled, answer_allowed(req))
    }

    fn cue_kind(&self, thinking: bool, answer_allowed: bool) -> Cue {
        if self.form == Form::Inkling {
            Cue::Message
        } else if self.opens_answer && !thinking && answer_allowed {
            Cue::Answer
        } else {
            Cue::Nothing
        }
    }

    pub fn cue_opens(&self, _thinking: bool) -> bool {
        false
    }

    pub fn cue(&self, p: &mut Pieces, thinking: bool, answer_allowed: bool) {
        match self.cue_kind(thinking, answer_allowed) {
            Cue::Nothing => {}
            Cue::Message => {
                p.control(MODEL);
            }
            Cue::Answer => {
                p.control(MODEL).control(TEXT);
            }
        }
    }

    pub fn open(
        &self,
        p: &mut Pieces,
        system: Option<&str>,
        tools: &[String],
        effort: Option<Effort>,
        thinking: bool,
    ) -> Result<(), String> {
        declare(p, tools);
        match (self.identity.as_deref(), system) {
            (Some(line), Some(text)) if !self.identified(text) => identity_system(p, line, text),
            (_, Some(text)) | (Some(text), None) => self.system(p, text),
            (None, None) => {}
        }
        self.effort(p, effort, false, thinking);
        Ok(())
    }

    pub fn system(&self, p: &mut Pieces, text: &str) {
        message(p, SYSTEM, "", TEXT, text);
    }

    pub fn user(&self, p: &mut Pieces, text: &str, spans: &[Span]) {
        if !text.is_empty() || spans.is_empty() {
            message(p, USER, "", TEXT, text);
        }
        for span in spans {
            picture(p, USER, "", span);
        }
    }

    pub fn results(&self, p: &mut Pieces, results: &[(&str, &str)]) {
        for &(name, text) in results {
            message(p, TOOL, name, TEXT, text);
        }
    }

    /// The conversation and the cue, `spans` each message's pictures.
    pub fn write(&self, req: &ChatRequest, spans: &[Vec<Span>]) -> Result<Pieces, String> {
        for m in req.messages.iter().filter(|m| !m.images.is_empty()) {
            if self.vision.is_none() {
                return Err("this model takes no pictures".into());
            }
            if !matches!(m.role, Role::User | Role::Tool) {
                return Err("this model takes pictures in a user's or a tool's message".into());
            }
        }
        let mut p = Pieces::new();
        declare(&mut p, &req.tools);
        let (effort, minimal) = (req.effort, req.effort_minimal);
        let thinking = req.thinking != Thinking::Disabled;
        let mut identity = self.identity.as_deref();
        if !req.messages.iter().any(|m| m.role == Role::System)
            && let Some(line) = identity.take()
        {
            message(&mut p, SYSTEM, "", TEXT, line);
        }
        let mut stated = false;
        for (at, m) in req.messages.iter().enumerate() {
            let seen = spans.get(at).map_or(&[][..], Vec::as_slice);
            if !stated && m.role != Role::System {
                self.effort(&mut p, effort, minimal, thinking);
                stated = true;
            }
            match m.role {
                // A list of no parts is no message.
                Role::System if m.listed && m.parts.is_empty() => {}
                Role::System => match identity.take().filter(|_| !self.identified(&m.content)) {
                    Some(line) if m.in_parts() => {
                        message(&mut p, SYSTEM, "", TEXT, line);
                        parts(&mut p, SYSTEM, "", m, &[]);
                    }
                    Some(line) => identity_system(&mut p, line, &m.content),
                    None => parts(&mut p, SYSTEM, "", m, &[]),
                },
                Role::User => parts(&mut p, USER, "", m, seen),
                Role::Tool => {
                    let name = m.tool_name.as_deref().unwrap_or_default();
                    match self.form {
                        Form::Inkling => message(&mut p, TOOL, name, TEXT, &m.content),
                        Form::Inkling2 => parts(&mut p, TOOL, name, m, seen),
                    }
                }
                Role::Assistant => self.assistant(&mut p, m)?,
            }
        }
        if !stated {
            self.effort(&mut p, effort, minimal, thinking);
        }
        self.cue(&mut p, thinking, answer_allowed(req));
        Ok(p)
    }

    /// Whether `system` says who the model is, by the word that tells.
    fn identified(&self, system: &str) -> bool {
        let word = self.identity_word.as_ref();
        word.is_some_and(|word| system.to_lowercase().contains(word))
    }

    /// An assistant turn: its reasoning, text and calls, each a message. A
    /// turn of reasoning or calls alone has no text message (the request
    /// does not tell a null text from an empty one).
    fn assistant(&self, p: &mut Pieces, m: &Message) -> Result<(), String> {
        if !m.in_parts() {
            return self.assistant_parts(p, &m.reasoning, &m.content, &m.tool_calls, true);
        }
        if !m.reasoning.is_empty() {
            message(p, MODEL, "", THINKING, &m.reasoning);
        }
        if !m.content.is_empty() || (m.reasoning.is_empty() && m.tool_calls.is_empty()) {
            parts(p, MODEL, "", m, &[]);
        }
        self.calls(p, &m.tool_calls)
    }

    pub fn assistant_parts(
        &self,
        p: &mut Pieces,
        thought: &str,
        answer: &str,
        calls: &[ToolCall],
        _current: bool,
    ) -> Result<(), String> {
        if !thought.is_empty() {
            message(p, MODEL, "", THINKING, thought);
        }
        if !answer.is_empty() || (thought.is_empty() && calls.is_empty()) {
            message(p, MODEL, "", TEXT, answer);
        }
        self.calls(p, calls)
    }

    fn calls(&self, p: &mut Pieces, calls: &[ToolCall]) -> Result<(), String> {
        for call in calls {
            let mut arguments = arguments(&call.name, &call.arguments)?;
            match self.form {
                Form::Inkling => arguments = sorted(arguments),
                Form::Inkling2 => {
                    if let Value::Object(map) = &mut arguments {
                        map.sort_keys();
                    }
                }
            }
            let name = Value::String(call.name.clone());
            let body = format!("{{\"name\":{name},\"args\":{arguments}}}");
            message(p, MODEL, &call.name, CALL, &body);
        }
        p.control(END_SAMPLING).close();
        Ok(())
    }

    /// The effort as the number its name stands for.
    fn effort(&self, p: &mut Pieces, effort: Option<Effort>, minimal: bool, thinking: bool) {
        let place = match effort {
            None => self.default_effort,
            Some(Effort::Low) if minimal => 0,
            Some(Effort::Low) => 1,
            Some(Effort::Medium) => 2,
            Some(Effort::High) => 3,
            Some(Effort::Xhigh) => 4,
        };
        let level = if thinking { &self.levels[place] } else { "0" };
        p.control(SYSTEM)
            .control(TEXT)
            .control("Thinking effort level: ")
            .control(level)
            .control(END)
            .close();
    }
}

fn answer_allowed(req: &ChatRequest) -> bool {
    req.messages.last().map(|m| m.role) != Some(Role::Assistant) && !req.forces_tool_call()
}

fn declare(p: &mut Pieces, tools: &[String]) {
    if !tools.is_empty() {
        p.control(SYSTEM)
            .control("tool_declare<|content_xml|>")
            .data(&declared(tools))
            .control(END)
            .close();
    }
}

fn identity_system(p: &mut Pieces, line: &str, text: &str) {
    if text.trim().is_empty() {
        message(p, SYSTEM, "", TEXT, line);
    } else {
        message(p, SYSTEM, "", TEXT, &format!("{line}\n\n{text}"));
    }
}

fn picture(p: &mut Pieces, role: &str, name: &str, span: &Span) {
    p.control(role).data(name).control(IMAGE);
    p.span(span.clone()).control(END).close();
}

/// The text of `m`, each part of a list a message of its own, a picture the
/// one of `spans` it is.
fn parts(p: &mut Pieces, role: &str, name: &str, m: &Message, spans: &[Span]) {
    if !m.in_parts() && m.images.is_empty() {
        return message(p, role, name, TEXT, &m.content);
    }
    for part in &m.parts {
        match part {
            Part::Text(text) => message(p, role, name, TEXT, text),
            Part::Image(i) => {
                if let Some(span) = spans.get(*i) {
                    picture(p, role, name, span);
                }
            }
            Part::Audio(_) => {}
        }
    }
}

fn message(p: &mut Pieces, role: &str, name: &str, kind: &str, body: &str) {
    p.control(role)
        .data(name)
        .control(kind)
        .data(body)
        .control(END)
        .close();
}

/// The tools as the template declares them: each one's description, name and
/// parameters, all keys sorted.
fn declared(tools: &[String]) -> String {
    let specs = tools
        .iter()
        .map(|tool| {
            let Ok(tool) = serde_json::from_str::<Value>(tool) else {
                return Value::String(tool.clone());
            };
            let function = tool.get("function").unwrap_or(&tool);
            let or = |value: &Value, default: Value| {
                let empty = match value {
                    Value::Null => true,
                    Value::String(s) => s.is_empty(),
                    Value::Object(map) => map.is_empty(),
                    _ => false,
                };
                if empty { default } else { value.clone() }
            };
            sorted(json!({
                "description": or(&function["description"], json!("")),
                "name": function["name"],
                "parameters": or(&function["parameters"], json!({})),
                "type": or(&tool["type"], json!("function")),
            }))
        })
        .collect();
    Value::Array(specs).to_string()
}

/// `value` with every object's keys in order.
fn sorted(mut value: Value) -> Value {
    value.sort_all_objects();
    value
}

/// A past call's arguments.
fn arguments(name: &str, arguments: &str) -> Result<Value, String> {
    if arguments.trim().is_empty() {
        return Ok(json!({}));
    }
    match serde_json::from_str(arguments) {
        Ok(Value::Object(map)) => Ok(Value::Object(map)),
        _ => Err(format!(
            "the arguments of the call to `{name}` are not a JSON object"
        )),
    }
}

/// A call's name and arguments from the body of its message: `args` as the
/// template writes them, or `arguments` where the model names them so; a
/// call that gives neither takes none.
pub fn parse_call(body: &str) -> Option<(String, String)> {
    let call: Value = serde_json::from_str(body).ok()?;
    let name = call["name"].as_str()?.to_string();
    let arguments = match call.get("args").or_else(|| call.get("arguments")) {
        Some(arguments) => arguments.as_object().cloned()?,
        None => Map::new(),
    };
    Some((name, Value::Object(arguments).to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ToolChoice;

    #[test]
    fn turns_match_the_request() {
        let f = Format::stated(&json!({"format": "inkling2"}), &json!({})).unwrap();
        let mut a = Message::text(Role::Assistant, "Answer </think>");
        a.reasoning = "Thought".into();
        a.tool_calls.push(ToolCall {
            id: "a".into(),
            name: "lookup".into(),
            arguments: r#"{"z":true,"a":{"z":false,"a":null}}"#.into(),
        });
        let mut r = Message::text(Role::Tool, "Result");
        r.tool_name = Some("lookup".into());
        for (thinking, tools) in [(true, false), (false, false), (true, true), (false, true)] {
            let mut req = ChatRequest::new(vec![Message::text(Role::User, "Hi")]);
            if !thinking {
                req.thinking = Thinking::Disabled;
            }
            if tools {
                req.tools.push(r#"{"function":{"name":"lookup"}}"#.into());
                req.messages.extend([a.clone(), r.clone(), r.clone()]);
            }
            let mut p = Pieces::new();
            f.open(&mut p, None, &req.tools, None, thinking).unwrap();
            f.user(&mut p, "Hi", &[]);
            if tools {
                f.assistant_parts(&mut p, "Thought", "Answer </think>", &a.tool_calls, true)
                    .unwrap();
                f.results(&mut p, &[("lookup", "Result"), ("lookup", "Result")]);
                assert!(
                    p.text()
                        .contains(r#""args":{"a":{"z":false,"a":null},"z":true}"#)
                );
            }
            f.cue(&mut p, thinking, true);
            assert!(!f.cue_opens(thinking));
            let encode = |run: &[(inferlet::pieces::Mark, &str)]| {
                run.iter()
                    .map(|(m, s)| {
                        2 * s.len() as u32 + u32::from(*m == inferlet::pieces::Mark::Control)
                    })
                    .collect()
            };
            let whole = f.write(&req, &[]).unwrap();
            assert_eq!(p.text(), whole.text());
            assert_eq!(p.encode(encode), whole.encode(encode));
        }
    }

    #[test]
    fn a_model_states_its_efforts_its_identity_and_how_an_answer_opens() {
        let plain = json!({"format": "inkling2"});
        let own = json!({
            "format": "inkling2",
            "efforts": {"medium": 0.45, "high": 0.8},
            "default_effort": "medium",
            "identity": "You are M.",
            "identity_word": "m.",
            "opens_answer": true,
        });
        let asked = |system: Option<&str>| {
            let mut req = ChatRequest::new(Vec::new());
            let system = system.map(|text| Message::text(Role::System, text));
            req.messages.extend(system);
            req.messages.push(Message::text(Role::User, "Hi"));
            req
        };
        let written = |model: &Value, req: &ChatRequest| {
            let format = Format::stated(model, &json!({})).unwrap();
            format.write(req, &[]).unwrap().text()
        };
        let prompt = |system: &str, level: &str| {
            let system = match system {
                "" => String::new(),
                system => format!("{SYSTEM}{TEXT}{system}{END}"),
            };
            format!("{system}{SYSTEM}{TEXT}Thinking effort level: {level}{END}{USER}{TEXT}Hi{END}")
        };
        assert_eq!(written(&plain, &asked(None)), prompt("", "0.9"));
        for (system, body) in [
            (None, "You are M."),
            (Some(" "), "You are M."),
            (Some("Be brief."), "You are M.\n\nBe brief."),
            (Some("I am M. now"), "I am M. now"),
        ] {
            assert_eq!(written(&own, &asked(system)), prompt(body, "0.45"));
        }

        // A list's parts follow the identity, one or more.
        for parts in [&["Be brief."][..], &["Be brief.", "Be kind."]] {
            let mut req = asked(Some(""));
            let mut system = Message::new(Role::System);
            system.listed = true;
            parts.iter().for_each(|part| system.push_text(*part));
            req.messages[0] = system;
            let body = parts.join(&format!("{END}{SYSTEM}{TEXT}"));
            let body = format!("You are M.{END}{SYSTEM}{TEXT}{body}");
            assert_eq!(written(&own, &req), prompt(&body, "0.45"));
        }

        let mut req = asked(None);
        req.effort = Some(Effort::High);
        assert_eq!(written(&own, &req), prompt("You are M.", "0.8"));
        req.effort = Some(Effort::Low);
        req.effort_minimal = true;
        assert_eq!(written(&own, &req), prompt("You are M.", "0.1"));

        req.thinking = Thinking::Disabled;
        let off = prompt("You are M.", "0");
        assert_eq!(written(&own, &req), format!("{off}{MODEL}{TEXT}"));
        assert_eq!(written(&plain, &req), prompt("", "0"));
        req.tool_choice = ToolChoice::Required;
        assert_eq!(written(&own, &req), off);

        for (key, value) in [
            ("efforts", json!({"hgih": 0.8})),
            ("efforts", json!({"high": "0.8"})),
            ("default_effort", json!("most")),
            ("identity", json!(1)),
        ] {
            let mut model = plain.clone();
            model[key] = value;
            assert!(Format::stated(&model, &json!({})).is_err(), "{key}");
        }
    }
}
