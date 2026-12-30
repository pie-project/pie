//! Apertus' chat templates as its Instruct releases write them: a system
//! turn, a developer turn that says whether to deliberate and what the tools
//! are (as TypeScript), then the conversation, a call and its results inside
//! the assistant's turn. The first releases' (8B and 70B, 2509) and v1.1's
//! differ in the tokens' names and in little else ([`Variant`]).

use crate::args::Args;
use crate::tools::xml::tojson;
use crate::{ChatRequest, Message, Role, Thinking};
use inferlet::date::ymd;
use inferlet::demux::{CallList, Opens, TurnCalls};
use inferlet::pieces::Pieces;
use serde_json::{Map, Value};

/// The literals of the tokens a release frames its turns with.
#[derive(Debug, PartialEq, Eq)]
struct Marks {
    system: [&'static str; 2],
    developer: [&'static str; 2],
    user: [&'static str; 2],
    assistant: [&'static str; 2],
    /// Around what it deliberates.
    inner: [&'static str; 2],
    /// Around its calls.
    calls: [&'static str; 2],
    /// What ends its turn: calls do, their results being the client's.
    stops: [&'static str; 3],
}

/// A release's form of the template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    marks: &'static Marks,
    /// v1.1's: no system message is an empty one, results are parted from the
    /// answer behind them by a space, and each assistant's message is a turn.
    v1p1: bool,
}

/// What a model's `format` names.
const FORMATS: &[(&str, Variant)] = &[
    (
        "apertus",
        Variant {
            marks: &Marks {
                system: ["<|system_start|>", "<|system_end|>"],
                developer: ["<|developer_start|>", "<|developer_end|>"],
                user: ["<|user_start|>", "<|user_end|>"],
                assistant: ["<|assistant_start|>", "<|assistant_end|>"],
                inner: ["<|inner_prefix|>", "<|inner_suffix|>"],
                calls: ["<|tools_prefix|>", "<|tools_suffix|>"],
                stops: ["<|assistant_end|>", "<|tools_suffix|>", "</s>"],
            },
            v1p1: false,
        },
    ),
    (
        "apertus_v1p1",
        Variant {
            marks: &Marks {
                system: ["<SPECIAL_61>", "<SPECIAL_62>"],
                developer: ["<SPECIAL_63>", "<SPECIAL_64>"],
                user: ["<SPECIAL_65>", "<SPECIAL_66>"],
                assistant: ["<SPECIAL_67>", "<SPECIAL_68>"],
                inner: ["<SPECIAL_69>", "<SPECIAL_70>"],
                calls: ["<SPECIAL_71>", "<SPECIAL_72>"],
                stops: ["<SPECIAL_68>", "<SPECIAL_72>", "</s>"],
            },
            v1p1: true,
        },
    ),
];

const BOS: &str = "<s>";

/// Where the assistant's turn stands as its messages are written.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// In no turn of its.
    Out,
    /// Past text of its.
    Said,
    /// Past calls whose results are not written yet.
    Called,
    /// Among the results.
    Results,
}

impl Variant {
    /// The form the model's `format` names; what this driver does not read is
    /// refused by name.
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let args = Args::of("Apertus", model, args)?;
        let variant = args.format(FORMATS)?;
        args.finish()?;
        Ok(variant)
    }

    /// The literals of the tokens that end the model's turn.
    #[must_use]
    pub fn stop_literals(&self) -> &'static [&'static str] {
        &self.marks.stops
    }

    /// The conversation and the cue, dated by `time` (Unix seconds) where the
    /// release's own system message is written.
    pub fn write_at(&self, req: &ChatRequest, time: u64) -> Result<Pieces, String> {
        if req.messages.iter().any(|m| !m.images.is_empty()) {
            return Err("this model takes no pictures".into());
        }
        let marks = self.marks;
        let mut p = Pieces::new();
        p.control(BOS).control(marks.system[0]);
        let turns = match req.messages.split_first() {
            Some((first, rest)) if first.role == Role::System => {
                p.data(&first.content);
                rest
            }
            _ => {
                if !self.v1p1 {
                    let (year, month, day) = ymd(time);
                    p.control(&format!(
                        "You are Apertus, a helpful assistant created by the SwissAI initiative.\n\
                         Knowledge cutoff: 2024-04\nCurrent date: {year:04}-{month:02}-{day:02}"
                    ));
                }
                &req.messages[..]
            }
        };
        p.control(marks.system[1]).close();

        let deliberates = req.thinking == Thinking::Enabled;
        p.control(marks.developer[0]).control(if deliberates {
            "Deliberation: enabled\n"
        } else {
            "Deliberation: disabled\n"
        });
        if req.tools.is_empty() {
            p.control("Tool Capabilities: disabled");
        } else {
            p.control("Tool Capabilities:\n")
                .data(&typescript(&req.tools)?);
        }
        p.control(marks.developer[1]).close();

        let mut place = Place::Out;
        for m in turns {
            match m.role {
                Role::System => {
                    return Err("this model takes a system message only as the first".into());
                }
                Role::User => {
                    self.close(&mut p, place);
                    place = Place::Out;
                    p.control(marks.user[0]).data(&m.content);
                    p.control(marks.user[1]).close();
                }
                Role::Assistant => place = self.assistant(&mut p, m, place),
                Role::Tool => {
                    if place == Place::Out {
                        return Err("a tool's result answers no call here".into());
                    }
                    p.control(if place == Place::Results { ", " } else { "[" });
                    p.data(&m.content);
                    place = Place::Results;
                }
            }
        }
        self.close(&mut p, place);
        p.control(marks.assistant[0]);
        Ok(p)
    }

    /// An assistant's message in the turn that stands at `place`; where it
    /// stands after.
    fn assistant(&self, p: &mut Pieces, m: &Message, place: Place) -> Place {
        let marks = self.marks;
        let mut place = place;
        if self.v1p1 && !matches!(place, Place::Out | Place::Results) {
            self.close(p, place);
            place = Place::Out;
        }
        match place {
            Place::Out => {
                p.control(marks.assistant[0]);
            }
            Place::Results => {
                p.control(if self.v1p1 { "] " } else { "]" });
            }
            Place::Said | Place::Called => {}
        }
        p.data(&m.content);
        if m.tool_calls.is_empty() {
            return Place::Said;
        }
        p.control(marks.calls[0]).control("[");
        for (at, call) in m.tool_calls.iter().enumerate() {
            p.control(if at > 0 { ", {\"" } else { "{\"" });
            p.data(&call.name).control("\": ");
            p.data(&call.arguments).control("}");
        }
        p.control("]").control(marks.calls[1]);
        Place::Called
    }

    /// Ends the turn that stands at `place`. The first releases leave one
    /// open on calls that no result answers.
    fn close(&self, p: &mut Pieces, place: Place) {
        if place == Place::Results {
            p.control("]");
        }
        if place != Place::Out && (self.v1p1 || place != Place::Called) {
            p.control(self.marks.assistant[1]).close();
        }
    }

    /// The grammar a forced call is held to: calls to the tools named.
    pub fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String> {
        let names: Vec<String> = (tools.iter())
            .filter_map(|tool| {
                let tool: Value = serde_json::from_str(tool).ok()?;
                let name = tool.get("function").unwrap_or(&tool)["name"].as_str()?;
                Some(format!("{:?}", format!("{{\"{name}\": ")))
            })
            .collect();
        if names.is_empty() {
            return None;
        }
        let more = if one { "" } else { " (\", \" call)*" };
        Some(format!(
            "root ::= \"{}[\" call{more} \"]\"\ncall ::= ({}) json-object \"}}\"\n{}",
            self.marks.calls[0],
            names.join(" | "),
            super::kimi::JSON_GRAMMAR
        ))
    }
}

/// The calls from the text between their marks, `[{"name": {arguments}}, …]`;
/// none where it is no such list.
fn calls(text: &str) -> Option<CallList> {
    let calls: Vec<Map<String, Value>> = serde_json::from_str(text.trim()).ok()?;
    (calls.into_iter())
        .map(|call| {
            let mut call = call.into_iter();
            let (name, arguments) = call.next()?;
            (call.next().is_none() && arguments.is_object()).then(|| (name, arguments.to_string()))
        })
        .collect()
}

/// What Jinja takes for true, of a schema's fields.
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

/// A value as Python's `str` puts it into the template's text.
fn text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        other => tojson(other),
    }
}

/// The tools as the template declares them.
fn typescript(tools: &[String]) -> Result<String, String> {
    let mut told = Vec::new();
    for tool in tools {
        let tool: Value = serde_json::from_str(tool).map_err(|e| format!("a tool: {e}"))?;
        let tool = tool.get("function").unwrap_or(&tool);
        let mut out = format!(
            "// {}\ntype {} = ",
            tool["description"].as_str().unwrap_or_default(),
            tool["name"].as_str().unwrap_or_default()
        );
        let parameters = &tool["parameters"];
        match parameters["properties"].as_object() {
            Some(properties) if !properties.is_empty() => {
                let last = properties.len() - 1;
                out += "(_: {\n";
                for (at, (name, spec)) in properties.iter().enumerate() {
                    if truthy(&spec["description"]) {
                        out += &format!("// {}\n", text(&spec["description"]));
                    }
                    out += &format!("{}: {}", optional(name, parameters), kind(spec));
                    if let Some(default) = spec.get("default") {
                        out += &if truthy(&spec["enum"]) {
                            format!(", // default: {}", text(default))
                        } else if truthy(&spec["oneOf"]) {
                            format!("// default: {}", text(default))
                        } else {
                            format!(", // default: {}", tojson(default))
                        };
                    }
                    out += if at < last { ",\n" } else { "\n" };
                }
                out += "}) => any;";
            }
            _ => out += "() => any;",
        }
        told.push(out);
    }
    Ok(told.join("\n"))
}

/// A property's name, marked where the object's schema does not require it.
fn optional(name: &str, object: &Value) -> String {
    let required = object["required"]
        .as_array()
        .is_some_and(|names| names.iter().any(|of| of == name));
    format!("{name}{}", if required { "" } else { "?" })
}

/// A schema as the type the template writes, its line breaks and indents
/// where the template leaves them.
fn kind(spec: &Value) -> String {
    let nullable = if truthy(&spec["nullable"]) {
        " | null"
    } else {
        ""
    };
    match &spec["type"] {
        Value::String(named) if named == "array" => {
            let items = &spec["items"];
            let inner = if !truthy(items) {
                "any".into()
            } else {
                kind_of_items(items)
            };
            format!("{inner}[]{nullable}")
        }
        Value::Array(several) if !several.is_empty() => {
            let several: Vec<String> = several.iter().map(text).collect();
            several.join(" | ")
        }
        _ if truthy(&spec["oneOf"]) => {
            let variants = spec["oneOf"].as_array().map_or(&[][..], Vec::as_slice);
            let mut out = String::new();
            for (at, variant) in variants.iter().enumerate() {
                out += &kind(variant);
                if truthy(&variant["description"]) {
                    out += &format!("// {}", text(&variant["description"]));
                }
                if let Some(default) = variant.get("default") {
                    out += &format!("                    // default: {}", tojson(default));
                }
                if at + 1 < variants.len() {
                    out += " | \n";
                }
            }
            out
        }
        Value::String(named) => match named.as_str() {
            "string" if truthy(&spec["enum"]) => {
                let options = spec["enum"].as_array().map_or(&[][..], Vec::as_slice);
                let options: Vec<String> = options.iter().map(text).collect();
                format!("\"{}\"", options.join("\" | \""))
            }
            "string" => format!("string{nullable}"),
            "number" | "integer" => "number".into(),
            "boolean" => "boolean".into(),
            "object" => match spec["properties"].as_object() {
                Some(properties) if !properties.is_empty() => {
                    let properties: Vec<String> = (properties.iter())
                        .map(|(name, of)| {
                            format!("{}: \n                {}", optional(name, spec), kind(of))
                        })
                        .collect();
                    format!("{{\n{}}}", properties.join(", "))
                }
                _ => "object".into(),
            },
            _ => "any".into(),
        },
        _ => "any".into(),
    }
}

/// An array's items' type, `any` where it is long.
fn kind_of_items(items: &Value) -> String {
    match items["type"].as_str() {
        Some("string") => "string".into(),
        Some("number" | "integer") => "number".into(),
        Some("boolean") => "boolean".into(),
        _ => match kind(items) {
            long if long == "object | object" || long.chars().count() > 50 => "any".into(),
            inner => inner,
        },
    }
}

impl crate::tagged::Family for Variant {
    const DRIVER: &'static str = "Apertus";
    const STOPS: &'static [&'static str] = &[];
    const OPENS_ON_BOS: bool = true;

    fn stops(&self) -> &'static [&'static str] {
        self.stop_literals()
    }

    fn calls_end_thinking(&self) -> Option<&'static str> {
        Some(self.marks.calls[0])
    }

    fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        Variant::stated(model, args)
    }

    fn think(&self) -> Option<(&'static str, &'static str)> {
        Some((self.marks.inner[0], self.marks.inner[1]))
    }

    /// The model opens the block itself.
    fn cue_opens(&self, _req: &ChatRequest) -> bool {
        false
    }

    fn write(
        &self,
        req: &ChatRequest,
        _images: &mut Vec<inferlet::media::Picture>,
    ) -> Result<Pieces, String> {
        self.write_at(req, crate::incoming::now())
    }

    fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String> {
        Variant::tool_call_grammar(self, tools, one)
    }

    fn calls(&self) -> crate::tagged::CallSyntax {
        crate::tagged::CallSyntax::Turn(TurnCalls {
            opens: Opens::Marker(self.marks.calls[0].into()),
            parse: std::rc::Rc::new(calls),
        })
    }

    fn held(&self, name: String, arguments: String, _tools: &[String]) -> Vec<(String, String)> {
        vec![(name, arguments)]
    }
}

#[cfg(test)]
mod tests;
