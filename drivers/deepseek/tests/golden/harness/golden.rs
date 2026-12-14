//! Records compat's DeepSeek prompts and demux events: `render.scenario.json`
//! and `parse.scenario.json` in `$GOLDEN_DIR` in, `*.expected.json` out.

use compat::Event;
use compat::dsh;
use serde_json::{Value, json};

fn read(dir: &str, name: &str) -> Vec<Value> {
    serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{name}")).expect(name)).expect(name)
}

fn write(dir: &str, name: &str, value: &Value) {
    std::fs::write(format!("{dir}/{name}"), serde_json::to_string_pretty(value).unwrap() + "\n").unwrap();
}

fn events(events: Vec<Event>) -> Vec<Value> {
    events
        .into_iter()
        .filter_map(|e| match e {
            Event::Reasoning(s) => Some(json!({"reasoning": s})),
            Event::ReasoningEnd => Some(json!("reasoning_end")),
            Event::Text(s) => Some(json!({"text": s})),
            Event::ToolCall(c) => Some(json!({"tool_call": {"id": c.id, "name": c.name, "arguments": c.arguments}})),
            _ => None,
        })
        .collect()
}

#[test]
fn golden() {
    let dir = std::env::var("GOLDEN_DIR").expect("GOLDEN_DIR");
    let mut rendered = Vec::new();
    for s in read(&dir, "render.scenario.json") {
        let (req, ..) = crate::chat_completions::parse(s["body"].clone()).map_err(|e| format!("{e:?}")).expect("parse");
        let prompt = compat::prompt::build(&req).expect("build");
        rendered.push(json!({
            "name": s["name"],
            "tokens": prompt.tokens,
            "text": dsh::decode(&prompt.tokens),
            "thinks": compat::prompt::thinks(&req),
            "stops": dsh::chat::stop_tokens(),
        }));
    }
    write(&dir, "render.expected.json", &Value::Array(rendered));

    let mut parsed = Vec::new();
    for s in read(&dir, "parse.scenario.json") {
        let cue = dsh::chat::cue_thinking(s["think"].as_bool().unwrap());
        let mut demux = compat::demux::Demux::new(&cue, 0, s["tools"].as_bool().unwrap());
        let tokens = dsh::encode(s["text"].as_str().unwrap());
        let per_token: Vec<Value> = tokens
            .iter()
            .map(|&t| {
                let bytes = dsh::tokenizer().id_to_token(t).unwrap_or_default();
                let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
                json!({"token": t, "bytes": hex, "events": events(demux.feed(t).expect("feed"))})
            })
            .collect();
        let finish = events(demux.finish());
        parsed.push(json!({
            "name": s["name"],
            "tokens": tokens,
            "per_token": per_token,
            "finish": finish,
            "reasoning_text": demux.reasoning_text,
            "tool_calls": demux.tool_calls.iter().map(|c| json!({"id": c.id, "name": c.name, "arguments": c.arguments})).collect::<Vec<_>>(),
        }));
    }
    write(&dir, "parse.expected.json", &Value::Array(parsed));
}
