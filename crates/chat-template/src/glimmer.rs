//! The Muse Glimmer 30B prompt and its recipient-addressed reply frames.

use std::{fmt::Write, sync::Arc};

use serde_json::Value;
use tokenizer::{Specials, Tokenizer, TokenizerDecoder};

use crate::{
    ChatDecoder, ChatEvent, Effort, Instruct, ReasoningDecoder, ReasoningEvent, ToolDecoder,
    ToolEvent,
    atem::{Atem, STOP_TOKENS},
    json::tojson,
    special, specials,
};

const CALL: &str = "<atem:function_calls>";
const CALL_END: &str = "</atem:function_calls>";
const INVOKE: &str = "<atem:invoke name=\"";
const PARAM: &str = "<atem:parameter name=\"";

const TOOL_INTRO: &str = "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n\
String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
Here are the functions available in JSONSchema format:\n// Tool metadata\n";

const TOOL_EXAMPLE: &str = "\n\nHere's an example of how to call a function in the tool set:\n\
(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n\
to=example_tool_name.example_function_name\n\n\
<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n\
<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls>";

pub struct Glimmer {
    tokenizer: Arc<Tokenizer>,
    atem: Atem,
}

impl Glimmer {
    pub fn try_new(tokenizer: Arc<Tokenizer>) -> Result<Self, String> {
        let atem = Atem::try_new(tokenizer.clone())?;
        Ok(Self { tokenizer, atem })
    }

    fn frame(&self, role: &str, body: &str, end: &str) -> Vec<u32> {
        let marker = |name| self.tokenizer.token_to_id(name).expect("Glimmer marker");
        let mut tokens = vec![marker("<|start|>")];
        tokens.extend(self.tokenizer.encode(role));
        tokens.push(marker("<|message|>"));
        tokens.extend(self.tokenizer.encode(body));
        tokens.push(marker(end));
        tokens
    }

    fn decoder(&self) -> Reply {
        Reply::new(self.tokenizer.clone()).expect("Glimmer's markers were checked")
    }
}

impl Instruct for Glimmer {
    fn prefix(&self) -> Vec<u32> {
        self.atem.prefix()
    }
    fn system(&self, msg: &str) -> Vec<u32> {
        self.open(Some(msg), &[], None)
    }
    fn system_thinking(&self, msg: Option<&str>, effort: Effort) -> Vec<u32> {
        self.open(msg, &[], Some(effort))
    }
    fn first_user(&self, msg: &str) -> Vec<u32> {
        [self.open(None, &[], None), self.user(msg)].concat()
    }
    fn user(&self, msg: &str) -> Vec<u32> {
        self.atem.user(msg)
    }
    fn assistant(&self, msg: &str) -> Vec<u32> {
        self.atem.assistant(msg)
    }
    fn cue(&self) -> Vec<u32> {
        self.atem.cue()
    }
    fn seal(&self) -> Vec<u32> {
        self.atem.seal()
    }
    fn answer(&self, name: &str, value: &str) -> Vec<u32> {
        self.atem.answer(name, value)
    }
    fn reasoning_decoder(&self) -> Box<dyn ReasoningDecoder> {
        Box::new(self.decoder())
    }
    fn chat_decoder(&self) -> Box<dyn ChatDecoder> {
        Box::new(self.decoder())
    }
    fn tool_decoder(&self) -> Box<dyn ToolDecoder> {
        Box::new(self.decoder())
    }

    fn open(&self, system: Option<&str>, tools: &[String], effort: Option<Effort>) -> Vec<u32> {
        let mut body = system.map_or_else(
            || {
                let (year, month, day) = crate::today();
                format!("You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\nCurrent date: {year:04}-{month:02}-{day:02}.")
            },
            |s| s.replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH"),
        );
        if !body.to_ascii_lowercase().contains("reasoning strength") {
            let strength = match effort {
                None => "high",
                Some(Effort::Xhigh) => "xhigh",
                Some(Effort::Medium) => "medium",
                Some(Effort::Low) => "low",
            };
            let _ = write!(body, "\n\nReasoning strength: {strength}.");
        }
        let tools: Vec<Value> = tools
            .iter()
            .filter_map(|s| {
                let mut tool: Value = serde_json::from_str(s).ok()?;
                tool.sort_all_objects();
                Some(tool)
            })
            .collect();
        let tools: Vec<_> = tools
            .iter()
            .map(|t| t.get("function").unwrap_or(t))
            .filter_map(|t| Some((t["name"].as_str()?, t)))
            .collect();
        let mut namespaces = Vec::new();
        if !tools.is_empty() {
            body += "\n\n";
            body += TOOL_INTRO;
            for (name, _) in &tools {
                let ns = name.split('.').next().unwrap_or(name);
                if !namespaces.contains(&ns) {
                    namespaces.push(ns);
                    let _ = writeln!(
                        body,
                        "{{&#34;name&#34;: {}, &#34;description&#34;: \"\"}}",
                        tojson(&Value::from(ns))
                    );
                }
            }
            body += "// Function schemas";
            for (_, tool) in tools {
                let _ = write!(
                    body,
                    "\n{{&#34;name&#34;: {}, &#34;description&#34;: {}, &#34;parameters&#34;: {}}}",
                    tojson(&tool["name"]),
                    tojson(&tool["description"]),
                    tojson(&tool["parameters"])
                );
            }
            body += TOOL_EXAMPLE;
        }
        body += "\n\n# Valid recipients: \"self\", ";
        for ns in namespaces {
            let _ = write!(body, "\"{ns}.*\", ");
        }
        body += "\"user\".";
        [self.prefix(), self.frame("system", &body, "<|eot|>")].concat()
    }

    fn assistant_calls(&self, msg: &str, calls: &[(String, String)], _current: bool) -> Vec<u32> {
        let (thought, text) = msg
            .strip_prefix("<think>")
            .and_then(|s| s.split_once("</think>"))
            .unwrap_or(("", msg));
        let mut out = Vec::new();
        if !thought.is_empty() {
            out.extend(self.frame("assistant to=self", thought, "<|eom|>"));
        }
        if calls.is_empty() {
            out.extend(self.assistant(text));
        }
        for (index, (name, args)) in calls.iter().enumerate() {
            let mut body = format!("{CALL}\n{INVOKE}{name}\">\n");
            if let Ok(Value::Object(args)) = serde_json::from_str(args) {
                for (key, mut value) in args {
                    value.sort_all_objects();
                    let value = value.as_str().map_or_else(|| tojson(&value), str::to_owned);
                    let _ = writeln!(body, "{PARAM}{key}\">{value}</atem:parameter>");
                }
            }
            let _ = write!(body, "</atem:invoke>\n{CALL_END}");
            let end = if index + 1 == calls.len() {
                "<|eot|>"
            } else {
                "<|eom|>"
            };
            out.extend(self.frame(&format!("assistant to={name}"), &body, end));
        }
        out
    }
}

fn tool_call(name: &str, body: &str) -> Option<(String, String)> {
    let body = body.trim().strip_prefix(CALL)?.strip_suffix(CALL_END)?;
    let (invoke, mut params) = body
        .trim()
        .strip_suffix("</atem:invoke>")?
        .strip_prefix(INVOKE)?
        .split_once("\">")?;
    if name != invoke {
        return None;
    }
    let mut args = serde_json::Map::new();
    while !params.trim().is_empty() {
        let (key, value) = params.trim_start().strip_prefix(PARAM)?.split_once("\">")?;
        let (value, rest) = value.split_once("</atem:parameter>")?;
        args.insert(key.into(), Value::from(value));
        params = rest;
    }
    Some((name.to_owned(), Value::Object(args).to_string()))
}

pub enum Event {
    ThinkingStart,
    Thinking(String),
    ThinkingEnd,
    Answer(String),
    ToolStart,
    Tool(String, String),
    Done,
}

enum Frame {
    Header(Vec<u32>),
    Thinking,
    Answer,
    Tool(String, String),
    Ignore,
}

pub struct Reply {
    tokenizer: Arc<Tokenizer>,
    text: TokenizerDecoder,
    start: u32,
    message: u32,
    eom: u32,
    stops: Vec<u32>,
    frame: Frame,
    output: String,
}

impl Reply {
    pub fn new(tokenizer: Arc<Tokenizer>) -> Result<Self, String> {
        Ok(Self {
            text: tokenizer.decoder(Specials::Keep),
            start: special(&tokenizer, "<|start|>")?,
            message: special(&tokenizer, "<|message|>")?,
            eom: special(&tokenizer, "<|eom|>")?,
            stops: specials(&tokenizer, STOP_TOKENS)?,
            tokenizer,
            frame: Frame::Header(Vec::new()),
            output: String::new(),
        })
    }

    pub fn feed(&mut self, tokens: &[u32]) -> Vec<Event> {
        let mut events = Vec::new();
        for &token in tokens {
            if token == self.start || token == self.eom || self.stops.contains(&token) {
                events.extend(self.end_frame());
                if self.stops.contains(&token) {
                    events.push(Event::Done);
                }
            } else if let Frame::Header(header) = &mut self.frame {
                if token != self.message {
                    header.push(token);
                    continue;
                }
                let header = self.tokenizer.decode(header, Specials::Keep);
                self.frame = match header
                    .trim()
                    .trim_start_matches("assistant ")
                    .strip_prefix("to=")
                {
                    Some("self") => {
                        events.push(Event::ThinkingStart);
                        Frame::Thinking
                    }
                    Some("user") => Frame::Answer,
                    Some(name) if !name.is_empty() && !name.contains(char::is_whitespace) => {
                        events.push(Event::ToolStart);
                        Frame::Tool(name.into(), String::new())
                    }
                    _ => Frame::Ignore,
                };
            } else {
                let text = self.text.feed(&[token]);
                self.write(text, &mut events);
            }
        }
        events
    }

    fn write(&mut self, text: String, events: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        match &mut self.frame {
            Frame::Thinking => events.push(Event::Thinking(text)),
            Frame::Answer => events.push(Event::Answer(text)),
            Frame::Tool(name, body) => {
                body.push_str(&text);
                if body.trim_end().ends_with(CALL_END)
                    && let Some((name, args)) = tool_call(name, body)
                {
                    events.push(Event::Tool(name, args));
                    self.frame = Frame::Ignore;
                }
            }
            _ => {}
        }
    }

    pub fn end_frame(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        let text = self.text.finish();
        self.write(text, &mut events);
        self.text.reset();
        if matches!(self.frame, Frame::Thinking) {
            events.push(Event::ThinkingEnd);
        }
        self.frame = Frame::Header(Vec::new());
        events
    }
}

impl ChatDecoder for Reply {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ChatEvent> {
        let mut events = Vec::new();
        for event in self.feed(tokens) {
            match event {
                Event::Answer(text) => {
                    self.output.push_str(&text);
                    events.push(ChatEvent::Delta(text));
                }
                Event::Done => events.push(ChatEvent::Done(std::mem::take(&mut self.output))),
                _ => {}
            }
        }
        events
    }

    fn reset(&mut self) {
        self.end_frame();
        self.output.clear();
    }
}

impl ReasoningDecoder for Reply {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ReasoningEvent> {
        self.feed(tokens)
            .into_iter()
            .filter_map(|event| match event {
                Event::ThinkingStart => Some(ReasoningEvent::Start),
                Event::Thinking(text) => {
                    self.output.push_str(&text);
                    Some(ReasoningEvent::Delta(text))
                }
                Event::ThinkingEnd => {
                    Some(ReasoningEvent::Complete(std::mem::take(&mut self.output)))
                }
                _ => None,
            })
            .collect()
    }

    fn reset(&mut self) {
        self.end_frame();
        self.output.clear();
    }
}

impl ToolDecoder for Reply {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ToolEvent> {
        self.feed(tokens)
            .into_iter()
            .filter_map(|event| match event {
                Event::ToolStart => Some(ToolEvent::Start),
                Event::Tool(name, args) => Some(ToolEvent::Call(name, args)),
                _ => None,
            })
            .collect()
    }

    fn reset(&mut self) {
        self.end_frame();
    }
}

#[cfg(test)]
fn test_tokenizer() -> Arc<Tokenizer> {
    let markers = [
        "<|start|>",
        "<|message|>",
        "<|eom|>",
        "<|eot|>",
        "<|end_of_text|>",
        "<|begin_of_text|>",
    ];
    Arc::new(Tokenizer::from_vocab(&markers.map(str::to_owned)))
}

#[test]
fn split_reply_returns_only_the_answer() {
    let tokens = test_tokenizer();
    let glimmer = Glimmer::try_new(tokens.clone()).unwrap();
    let reply = [
        tokens.encode(" to=self"),
        vec![1],
        tokens.encode("Think."),
        vec![2, 0],
        tokens.encode("assistant to=user"),
        vec![1],
        tokens.encode("Yellow"),
        vec![3],
    ]
    .concat();
    let mut chat = glimmer.chat_decoder();
    assert!(
        reply
            .iter()
            .flat_map(|t| chat.feed(&[*t]))
            .any(|event| { matches!(event, ChatEvent::Done(answer) if answer == "Yellow") })
    );
}

#[test]
fn renders_and_reads_a_tool_call() {
    let tokens = test_tokenizer();
    let glimmer = Glimmer::try_new(tokens.clone()).unwrap();
    let args = r#"{"path":"code.txt"}"#;
    let prompt = glimmer.assistant_calls(
        "<think>Read the file.</think>",
        &[("read".into(), args.into())],
        true,
    );
    let rendered = tokens.decode(&prompt, Specials::Keep);
    assert_eq!(
        rendered,
        concat!(
            "<|start|>assistant to=self<|message|>Read the file.<|eom|>",
            "<|start|>assistant to=read<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"read\">\n<atem:parameter name=\"path\">code.txt</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        )
    );
    let mut tool = glimmer.tool_decoder();
    assert!(
        matches!(tool.feed(&prompt).as_slice(), [ToolEvent::Start, ToolEvent::Call(name, json)] if name == "read" && json == args)
    );
}
