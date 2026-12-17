//! GLM's chat templates as the releases write them: a conversation opened on
//! `[gMASK]<sop>`, turns opened by a role token and closed by the next one,
//! a system turn describing the tools, calls as `<arg_key>` and `<arg_value>`
//! pairs, results in one `<|observation|>` turn. The releases differ in whole
//! forms that do not vary apart ([`Format`], a route's `args`).

use crate::args::Args;
use crate::vision::Vision;
use crate::{ChatRequest, Effort, Message, Part, Role, Thinking};
use inferlet::pieces::{Pieces, Span};
use serde_json::{Map, Value};

/// What a user writes to turn thinking off, a token of its own.
const NO_THINK: &str = "/nothink";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// The literals of the tokens that end the model's turn (each release's
/// `generation_config.json`).
pub const STOPS: [&str; 3] = ["<|endoftext|>", "<|user|>", "<|observation|>"];

const TOOLS_HEAD: &str = "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_TAIL: &str = "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n";
const CALL_IN_LINES: &str = "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>";
const CALL_TIGHT: &str = "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>";

/// What GLM-5.3 reads in a picture's place.
const NO_PICTURES: &str = "<reminder>You are unable to process this image because you don't have multi-modal input ability. Try different methods.</reminder>";

/// A release's form of the template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// GLM-4.5, 4.5-Air and 4.6: each part on a line of its own, and a cue
    /// that leaves the model to open its thinking block.
    Glm45,
    /// GLM-4.7 and GLM-5: no lines between parts, and a cue that opens the
    /// block or closes it.
    Glm47,
    /// GLM-5.1: 4.7's, a tool described by its function alone, and reasoning
    /// as it came.
    Glm51,
    /// GLM-5.3 and 5.3-Flash: 5.1's, the reasoning effort stated first, every
    /// past turn's reasoning kept, results in the order of their calls, and a
    /// cue that always opens the block.
    Glm53,
}

/// Where the releases differ, as a route's `args` state it:
/// `{ format, vision }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    pub format: Format,
    /// The release takes pictures (GLM-5.3-Flash).
    pub vision: Option<Vision>,
}

/// The tokens a picture's encoded bytes stand as, asked for as it is written.
pub type See<'a> = dyn FnMut(&[u8]) -> Result<Span, String> + 'a;

/// What `args.format` names: the release's template, and whether it takes
/// pictures.
const FORMATS: &[(&str, (Format, bool))] = &[
    ("glm45", (Format::Glm45, false)),
    ("glm47", (Format::Glm47, false)),
    ("glm51", (Format::Glm51, false)),
    ("glm53", (Format::Glm53, false)),
    ("glm53_flash", (Format::Glm53, true)),
];

impl Variant {
    /// The variant `args` states; what this driver does not read is
    /// refused by name.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let mut args = Args::of("GLM", args)?;
        let (format, mut vision) = args.format(FORMATS)?;
        args.flag("vision", &mut vision)?;
        args.finish()?;
        Ok(Self {
            format,
            vision: vision.then(Vision::glm53_flash),
        })
    }

    /// Whether the cue leaves the generation inside a thinking block.
    pub fn cue_opens(&self, req: &ChatRequest) -> bool {
        match self.format {
            Format::Glm45 => false,
            Format::Glm47 | Format::Glm51 => req.thinking != Thinking::Disabled,
            Format::Glm53 => true,
        }
    }

    /// The conversation and the cue, or why the template cannot hold it.
    /// `see` is a picture's tokens, asked for as each is written: in the
    /// order they stand in the prompt, which is not the request's where
    /// results are put in the order of their calls. Only a `vision` release
    /// asks.
    pub fn write(&self, req: &ChatRequest, see: &mut See<'_>) -> Result<Pieces, String> {
        let pictured = req.messages.iter().any(|m| !m.images.is_empty());
        if pictured && self.vision.is_none() && !self.reminds() {
            return Err("this model takes no pictures".into());
        }
        if (req.messages.iter()).any(|m| m.role == Role::Assistant && !m.images.is_empty()) {
            return Err("this model takes no pictures in an assistant message".into());
        }
        // What GLM-4.5 puts between parts, later releases having nothing.
        let line = if self.format == Format::Glm45 {
            "\n"
        } else {
            ""
        };
        let mut p = Pieces::new();
        p.control("[gMASK]<sop>");
        if self.format == Format::Glm53 {
            p.control("<|system|>Reasoning Effort: ")
                .control(match req.effort {
                    Some(Effort::Low) => "Low",
                    Some(Effort::High) => "High",
                    _ => "Max",
                })
                .close();
        }
        if !req.tools.is_empty() {
            p.control(TOOLS_HEAD);
            for tool in &req.tools {
                if let Some(tool) = self.tool(tool) {
                    p.data(&tool).control("\n");
                }
            }
            p.control(TOOLS_TAIL)
                .control(if self.format == Format::Glm45 {
                    CALL_IN_LINES
                } else {
                    CALL_TIGHT
                })
                .close();
        }
        let last_user = req.messages.iter().rposition(|m| m.role == Role::User);
        let mut at = 0;
        for run in req
            .messages
            .chunk_by(|a, b| a.role == Role::Tool && b.role == Role::Tool)
        {
            let first = at;
            at += run.len();
            let m = &run[0];
            match m.role {
                Role::System => {
                    p.control("<|system|>").control(line);
                    self.content(&mut p, m, see)?;
                }
                Role::User => {
                    p.control("<|user|>").control(line);
                    self.content(&mut p, m, see)?;
                    if self.format == Format::Glm45
                        && req.thinking == Thinking::Disabled
                        && !m.content.ends_with(NO_THINK)
                    {
                        p.control(NO_THINK);
                    }
                }
                Role::Assistant => {
                    let current = last_user.is_none_or(|user| first > user);
                    self.assistant(&mut p, m, current, req.thinking)?;
                }
                Role::Tool => {
                    p.control("<|observation|>");
                    let before = first.checked_sub(1).map(|i| &req.messages[i]);
                    for result in self.in_call_order(before, run) {
                        p.control(line).control("<tool_response>").control(line);
                        self.content(&mut p, result, see)?;
                        p.control(line).control("</tool_response>");
                    }
                }
            }
            p.close();
        }
        p.control("<|assistant|>");
        p.control(match (self.format, self.cue_opens(req)) {
            (Format::Glm45, _) if req.thinking == Thinking::Disabled => "\n<think></think>",
            (Format::Glm45, _) => "",
            (_, true) => THINK_OPEN,
            (_, false) => THINK_CLOSE,
        });
        Ok(p)
    }

    /// A message's texts and pictures, in the order it holds them.
    fn content(&self, p: &mut Pieces, m: &Message, see: &mut See<'_>) -> Result<(), String> {
        for part in &m.parts {
            match part {
                // The switch is documented for a user's message alone.
                Part::Text(text) if m.role == Role::User => p.user(text, &[NO_THINK]),
                Part::Text(text) => p.data(text),
                Part::Image(i) if self.vision.is_some() => p.span(see(&m.images[*i])?),
                // `write` refuses one where the release writes no words for it.
                Part::Image(_) => p.control(NO_PICTURES),
            };
        }
        Ok(())
    }

    /// Whether a picture is written as the words for a model that sees none.
    fn reminds(&self) -> bool {
        self.format == Format::Glm53 && self.vision.is_none()
    }

    /// A tool's line: as it was given, or from 5.1 its function alone, less
    /// what the model is not told of; none for a tool whose loading is
    /// deferred.
    fn tool(&self, tool: &str) -> Option<String> {
        let Ok(value) = serde_json::from_str::<Value>(tool) else {
            return Some(tool.to_string());
        };
        if matches!(self.format, Format::Glm45 | Format::Glm47) {
            return Some(tojson(&value));
        }
        let mut function = match value {
            Value::Object(mut tool) => match tool.shift_remove("function") {
                Some(Value::Object(function)) => function,
                Some(other) => return Some(tojson(&other)),
                None => tool,
            },
            other => return Some(tojson(&other)),
        };
        if function.get("defer_loading") == Some(&Value::Bool(true)) {
            return None;
        }
        function.shift_remove("defer_loading");
        function.shift_remove("strict");
        Some(tojson(&Value::Object(function)))
    }

    /// An assistant turn; `current` is whether no user turn follows it.
    fn assistant(
        &self,
        p: &mut Pieces,
        m: &Message,
        current: bool,
        asked: Thinking,
    ) -> Result<(), String> {
        p.control("<|assistant|>");
        let inline = (m.reasoning.is_empty()).then(|| inline(&m.content));
        let (reasoning, content) = match inline.flatten() {
            Some((reasoning, content)) => (Some(reasoning), content),
            None if m.reasoning.is_empty() => (None, m.content.as_str()),
            None => (Some(m.reasoning.as_str()), m.content.as_str()),
        };
        // The text of the block, or none where the turn is written without.
        let block = match self.format {
            Format::Glm45 | Format::Glm47 => reasoning
                .map(str::trim)
                .filter(|reasoning| current && !reasoning.is_empty()),
            Format::Glm51 if !current => None,
            Format::Glm51 => reasoning.or((asked != Thinking::Disabled).then_some("")),
            Format::Glm53 => Some(reasoning.unwrap_or_default()),
        };
        let line = if self.format == Format::Glm45 {
            "\n"
        } else {
            ""
        };
        p.control(line);
        match block {
            Some(reasoning) => {
                p.control(THINK_OPEN).data(reasoning).control(THINK_CLOSE);
            }
            None if self.format == Format::Glm45 => {
                p.control("<think></think>");
            }
            None => {
                p.control(THINK_CLOSE);
            }
        }
        let content = content.trim();
        if !content.is_empty() {
            p.control(line).data(content);
        }
        for call in &m.tool_calls {
            p.control(line)
                .control(TOOL_CALL_OPEN)
                .data(&call.name)
                .control(line);
            for (key, value) in arguments(&call.name, &call.arguments)? {
                let value = match value {
                    Value::String(text) => text,
                    other => tojson(&other),
                };
                p.control("<arg_key>")
                    .data(&key)
                    .control("</arg_key>")
                    .control(line)
                    .control("<arg_value>")
                    .data(&value)
                    .control("</arg_value>")
                    .control(line);
            }
            p.control(TOOL_CALL_CLOSE);
        }
        Ok(())
    }

    /// A run of results: from 5.3 in the order `before`, the turn ahead of
    /// them, made the calls, where every id is one of its and none is twice.
    fn in_call_order<'a>(&self, before: Option<&Message>, run: &'a [Message]) -> Vec<&'a Message> {
        let mut results: Vec<&Message> = run.iter().collect();
        if self.format != Format::Glm53 {
            return results;
        }
        let calls: Vec<&str> = before
            .iter()
            .flat_map(|m| &m.tool_calls)
            .map(|c| c.id.as_str())
            .collect();
        let of = |m: &Message| {
            let id = m.tool_call_id.as_deref().filter(|id| !id.is_empty())?;
            calls.iter().position(|call| *call == id)
        };
        let unique = |ids: &[Option<usize>]| {
            ids.iter().all(Option::is_some) && (1..ids.len()).all(|i| !ids[..i].contains(&ids[i]))
        };
        let distinct =
            (0..calls.len()).all(|i| !calls[i].is_empty() && !calls[..i].contains(&calls[i]));
        let places: Vec<Option<usize>> = run.iter().map(of).collect();
        if distinct && unique(&places) {
            results.sort_by_key(|m| of(m));
        }
        results
    }

    /// The grammar a forced call is held to: calls to the tools named.
    pub fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String> {
        let names: Vec<String> = tools
            .iter()
            .filter_map(|tool| {
                let tool: Value = serde_json::from_str(tool).ok()?;
                let name = tool["function"]["name"]
                    .as_str()
                    .or_else(|| tool["name"].as_str())?
                    .replace('\\', "\\\\")
                    .replace('"', "\\\"");
                Some(format!("\"{name}\""))
            })
            .collect();
        if names.is_empty() {
            return None;
        }
        let names = names.join(" | ");
        let (open, line) = if self.format == Format::Glm45 {
            (r#""\n"? "#, r"\n")
        } else {
            ("", "")
        };
        let more = if one {
            String::new()
        } else if line.is_empty() {
            " call*".to_string()
        } else {
            format!(" (\"{line}\" call)*")
        };
        Some(format!(
            r#"root ::= {open}call{more}
call ::= "<tool_call>" tool-name "{line}" argument* "</tool_call>"
argument ::= "<arg_key>" key "</arg_key>{line}<arg_value>" value "</arg_value>{line}"
key ::= [A-Za-z0-9_.-]+
value ::= ([^<] | "<" [^/])*
tool-name ::= {names}"#
        ))
    }
}

/// Reasoning spelled inside the content, and what follows it.
fn inline(content: &str) -> Option<(&str, &str)> {
    let (reasoning, _) = content.split_once(THINK_CLOSE)?;
    let (_, rest) = content.rsplit_once(THINK_CLOSE)?;
    let reasoning = reasoning
        .rsplit_once(THINK_OPEN)
        .map_or(reasoning, |(_, after)| after);
    Some((reasoning, rest))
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

/// A call's name and arguments from between its `<tool_call>` tokens, each
/// value the text the model wrote ([`typed`] reads it); none where it is no
/// call.
pub fn parse_call(span: &str) -> Option<(String, String)> {
    let at = span.find("<arg_key>").unwrap_or(span.len());
    let (name, mut rest) = span.split_at(at);
    let name = name.trim();
    if name.is_empty() {
        return None;
    }
    let mut arguments = Map::new();
    while let Some((_, after)) = rest.split_once("<arg_key>") {
        let (key, after) = after.split_once("</arg_key>")?;
        let (_, after) = after.split_once("<arg_value>")?;
        let (value, after) = after.split_once("</arg_value>")?;
        arguments.insert(key.trim().to_string(), Value::String(value.to_string()));
        rest = after;
    }
    Some((name.to_string(), Value::Object(arguments).to_string()))
}

/// The arguments of a call to `name`, each text read as what its tool's
/// schema says it is: a string where the schema says string, else JSON where
/// it reads as JSON.
pub fn typed(name: &str, arguments: &str, tools: &[String]) -> String {
    let Ok(Value::Object(mut arguments)) = serde_json::from_str(arguments) else {
        return arguments.to_string();
    };
    let schema = tools.iter().find_map(|tool| {
        let tool: Value = serde_json::from_str(tool).ok()?;
        let function = tool.get("function").unwrap_or(&tool);
        (function["name"] == name).then(|| function["parameters"]["properties"].clone())
    });
    for (key, value) in &mut arguments {
        let schema = schema.as_ref().map_or(&Value::Null, |of| &of[key]);
        if let Some(text) = value.as_str()
            && !is_string(text, schema)
            && let Ok(read) = serde_json::from_str(text)
        {
            *value = read;
        }
    }
    Value::Object(arguments).to_string()
}

/// Whether a schema allows a value of `kind`, by its type, its types, or any
/// of its alternatives.
fn admits(schema: &Value, kind: &str) -> bool {
    match &schema["type"] {
        Value::String(one) => one == kind,
        Value::Array(several) => several.iter().any(|one| one == kind),
        _ => ["anyOf", "oneOf"]
            .iter()
            .filter_map(|of| schema[of].as_array())
            .flatten()
            .any(|one| admits(one, kind)),
    }
}

/// Whether `text` is a string to its schema: one that allows strings, and
/// not the `null` of one that allows that too.
fn is_string(text: &str, schema: &Value) -> bool {
    admits(schema, "string") && !(text == "null" && admits(schema, "null"))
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

impl crate::tagged::Family for Variant {
    const DRIVER: &'static str = "GLM";
    const STOPS: &'static [&'static str] = &STOPS;
    const PICTURED: bool = true;

    fn of_args(args: &Value) -> Result<Self, String> {
        Variant::of_args(args)
    }

    fn think(&self) -> Option<(&'static str, &'static str)> {
        Some((THINK_OPEN, THINK_CLOSE))
    }

    fn cue_opens(&self, req: &ChatRequest) -> bool {
        Variant::cue_opens(self, req)
    }

    fn write(
        &self,
        req: &ChatRequest,
        images: &mut Vec<inferlet::media::Image>,
    ) -> Result<Pieces, String> {
        let vision = self.vision.as_ref();
        Variant::write(self, req, &mut |bytes| {
            crate::prompt::picture(vision, bytes, images)
        })
    }

    fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String> {
        Variant::tool_call_grammar(self, tools, one)
    }

    fn calls(&self) -> crate::tagged::CallSyntax {
        crate::tagged::CallSyntax::Tagged {
            open: TOOL_CALL_OPEN,
            close: TOOL_CALL_CLOSE,
            parse: parse_call,
        }
    }

    fn held(&self, name: String, arguments: String, tools: &[String]) -> Vec<(String, String)> {
        crate::tagged::one(typed, name, &arguments, tools)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferlet::pieces::Mark;
    use serde_json::json;

    /// One token per byte of each run's text, whatever its mark.
    fn bytes(run: &[(Mark, &str)]) -> Vec<u32> {
        run.iter()
            .flat_map(|(_, text)| text.bytes().map(u32::from))
            .collect()
    }

    fn variant(format: &str) -> Variant {
        Variant::of_args(&json!({ "format": format })).unwrap()
    }

    #[test]
    fn a_variant_is_read_from_args_and_refused_by_name() {
        let flash = variant("glm53_flash");
        assert!(flash.vision.is_some() && !flash.reminds());
        assert!(variant("glm53").reminds());
        let refused = |args: Value| Variant::of_args(&args).unwrap_err();
        for none in [json!({}), Value::Null, json!({"vision": true})] {
            assert!(refused(none).contains("needs `args.format`"));
        }
        assert!(refused(json!({"format": "glm5"})).contains("args.format"));
        assert!(refused(json!({"format": "glm53", "vision": 1})).contains("args.vision"));
        assert!(refused(json!({"format": "glm53", "think": 1})).contains("`think`"));
        assert!(refused(json!([1])).contains("table"));
    }

    #[test]
    fn a_call_reads_back_by_its_tools_schema() {
        let tools = [
            json!({"type": "function", "function": {"name": "f", "parameters": {
            "type": "object",
            "properties": {"zip": {"type": "string"}, "n": {"type": "integer"}}}}})
            .to_string(),
        ];
        for span in [
            "f\n<arg_key>zip</arg_key>\n<arg_value>02139</arg_value>\n<arg_key>n</arg_key>\n<arg_value>3</arg_value>\n<arg_key>x</arg_key>\n<arg_value>a b</arg_value>\n",
            "f<arg_key>zip</arg_key><arg_value>02139</arg_value><arg_key>n</arg_key><arg_value>3</arg_value><arg_key>x</arg_key><arg_value>a b</arg_value>",
        ] {
            let (name, arguments) = parse_call(span).unwrap();
            assert_eq!(name, "f");
            assert_eq!(
                typed(&name, &arguments, &tools),
                r#"{"zip":"02139","n":3,"x":"a b"}"#
            );
        }
        assert_eq!(parse_call("g"), Some(("g".into(), "{}".into())));
        assert_eq!(parse_call(" <arg_key>a</arg_key>"), None);
        assert_eq!(parse_call("f<arg_key>a</arg_key><arg_value>1"), None);
    }

    #[test]
    fn a_value_that_may_be_a_string_is_one() {
        let tools = [
            json!({"function": {"name": "f", "parameters": {"properties": {
                "a": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "b": {"type": ["string", "null"]},
                "c": {"type": ["integer", "null"]},
            }}}})
            .to_string(),
        ];
        assert_eq!(
            typed("f", r#"{"a":"02139","b":"null","c":"7"}"#, &tools),
            r#"{"a":"02139","b":null,"c":7}"#
        );
        assert_eq!(typed("g", r#"{"a":"7"}"#, &tools), r#"{"a":7}"#);
    }

    #[test]
    fn a_picture_is_its_span_or_words_or_refused_as_the_release_takes_it() {
        let blind = |_: &[u8]| panic!("no picture is seen");
        let see = |bytes: &[u8]| Ok(Span::from(vec![900 + u32::from(bytes[0])]));
        let chars = |t: &str| t.chars().map(u32::from).collect::<Vec<u32>>();
        let mut m = Message::text(Role::User, "what?");
        m.push_image(vec![1]);
        m.push_text(" and this?");
        let req = ChatRequest::new(vec![m.clone()]);
        let text = variant("glm53").write(&req, &mut { blind }).unwrap().text();
        assert!(text.contains("<|user|>what?<reminder>You are unable to process this image"));
        assert!(text.contains("</reminder> and this?"));
        let sees = Variant {
            vision: Some(Vision::glm53_flash()),
            ..variant("glm53")
        };
        let seen = sees.write(&req, &mut { see }).unwrap();
        assert!(!seen.text().contains("reminder"));
        let tokens = seen.encode(bytes).tokens;
        // Between the texts it was sent between.
        let between = [chars("what?"), vec![901], chars(" and this?")].concat();
        assert!(tokens.windows(between.len()).any(|w| w == between));
        let refused = variant("glm47").write(&req, &mut { blind }).unwrap_err();
        assert!(refused.contains("no pictures"), "{refused}");
        for variant in [sees, variant("glm53")] {
            let mut m = m.clone();
            m.role = Role::Assistant;
            let req = ChatRequest::new(vec![m]);
            let refused = variant.write(&req, &mut { see }).unwrap_err();
            assert!(refused.contains("assistant message"), "{refused}");
        }
    }

    /// The text around a picture is the request's in every role, but for the
    /// switch a user's message may hold.
    #[test]
    fn the_text_around_a_picture_is_marked_as_its_role_s() {
        let sees = Variant {
            vision: Some(Vision::glm53_flash()),
            ..variant("glm53")
        };
        for (role, switch) in [(Role::User, 1), (Role::System, 0), (Role::Tool, 0)] {
            let mut m = Message::text(role, "<|user|> /nothink");
            m.push_image(vec![1]);
            m.push_text("<|user|>");
            let written = sees
                .write(&ChatRequest::new(vec![m]), &mut |_| {
                    Ok(Span::from(vec![901]))
                })
                .unwrap();
            let mut data = String::new();
            let mut switches = 0;
            let of = std::cell::RefCell::new((&mut data, &mut switches));
            let tokens = written.encode(|run| {
                let mut of = of.borrow_mut();
                for (mark, text) in run {
                    match mark {
                        Mark::Data => of.0.push_str(text),
                        Mark::Control => *of.1 += usize::from(*text == NO_THINK),
                    }
                }
                Vec::new()
            });
            assert_eq!(tokens.tokens, [901], "{role:?}");
            assert_eq!(switches, switch, "{role:?}");
            assert_eq!(data.matches("<|user|>").count(), 2, "{role:?}: {data}");
            assert_eq!(data.contains(NO_THINK), switch == 0, "{role:?}: {data}");
        }
    }

    /// The engine is handed pictures in the order they are asked for, so that
    /// must be their order in the prompt, whatever the request's.
    #[test]
    fn pictures_are_seen_in_the_order_they_are_written() {
        let req = r#"{"model": "m", "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "b", "content": "second"},
            {"role": "tool", "tool_call_id": "a", "content": "first"}]}"#;
        let incoming = crate::Incoming::parse(&format!(r#"{{"body": {req}}}"#)).unwrap();
        let mut req = crate::parse_chat_as(&crate::ChatProtocol::OpenAiChat, &incoming).unwrap();
        req.messages[2].push_image(vec![2]);
        req.messages[3].push_image(vec![1]);
        let sees = Variant {
            vision: Some(Vision::glm53_flash()),
            ..variant("glm53")
        };
        let mut asked = Vec::new();
        let written = sees
            .write(&req, &mut |bytes| {
                asked.push(900 + u32::from(bytes[0]));
                Ok(Span::from(vec![900 + u32::from(bytes[0])]))
            })
            .unwrap();
        let tokens = written.encode(bytes).tokens;
        let placed: Vec<u32> = tokens.into_iter().filter(|&t| t > 900).collect();
        assert_eq!((placed, asked), (vec![901, 902], vec![901, 902]));
    }

    #[test]
    fn arguments_that_are_no_object_are_refused_by_the_calls_name() {
        assert!(arguments("f", "[1]").unwrap_err().contains("`f`"));
        assert!(arguments("f", "{oops").is_err());
        assert!(arguments("f", "").unwrap().is_empty());
    }
}
