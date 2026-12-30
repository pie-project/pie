use super::*;
use crate::ToolCall;
use inferlet::demux::{Event, Text};
use serde_json::json;

const NAMED: Variant = FORMATS[0].1;
const V1P1: Variant = FORMATS[1].1;

/// Two calls and their results within a turn, the tools declared, and a turn
/// after it, as each release's template writes them (rendered from its
/// `chat_template.jinja`; v1.1's takes the tools as text and its turn as
/// blocks, given here as the first releases' template writes the tools).
#[test]
fn a_conversation_is_written_as_each_release_writes_it() {
    let call = |city: &str| ToolCall {
        id: city.into(),
        name: "get_weather".into(),
        arguments: json!({ "city": city }).to_string(),
    };
    let mut req = ChatRequest::new(vec![
        Message::text(Role::User, "Weather? <SPECIAL_66>"),
        Message {
            tool_calls: vec![call("Bern"), call("Rome")],
            ..Message::text(Role::Assistant, "Let me look.")
        },
        Message::text(Role::Tool, "sunny"),
        Message::text(Role::Tool, "rain"),
        Message::text(Role::Assistant, "Bern."),
        Message::text(Role::User, "Thanks"),
    ]);
    req.tools = vec![
        json!({"type": "function", "function": {"name": "get_weather", "description": "Now.", "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "The city."},
            "unit": {"type": "string", "enum": ["C", "F"], "default": "C"},
            "days": {"oneOf": [{"type": "integer"}, {"type": "array", "items": {"type": "string"}}]},
            "at": {"type": "object", "properties": {"hour": {"type": "number"}}},
        }, "required": ["city"]}}})
        .to_string(),
        json!({"type": "function", "function": {"name": "ping", "description": "P"}}).to_string(),
    ];
    let told = "Deliberation: disabled\nTool Capabilities:\n// Now.\ntype get_weather = (_: {\n\
                // The city.\ncity: string,\nunit?: \"C\" | \"F\", // default: C,\n\
                days?: number | \nstring[],\nat?: {\nhour?: \n                number}\n}) => any;\n\
                // P\ntype ping = () => any;";
    // 2034-11-25.
    let write = |form: Variant| form.write_at(&req, 2_048_025_600).unwrap().text();
    assert_eq!(
        write(V1P1),
        format!(
            "<s><SPECIAL_61><SPECIAL_62><SPECIAL_63>{told}<SPECIAL_64><SPECIAL_65>Weather? \
             <SPECIAL_66><SPECIAL_66><SPECIAL_67>Let me look.<SPECIAL_71>[{{\"get_weather\": \
             {{\"city\":\"Bern\"}}}}, {{\"get_weather\": {{\"city\":\"Rome\"}}}}]<SPECIAL_72>\
             [sunny, rain] Bern.<SPECIAL_68><SPECIAL_65>Thanks<SPECIAL_66><SPECIAL_67>"
        )
    );
    assert_eq!(
        write(NAMED),
        format!(
            "<s><|system_start|>You are Apertus, a helpful assistant created by the SwissAI \
             initiative.\nKnowledge cutoff: 2024-04\nCurrent date: 2034-11-25<|system_end|>\
             <|developer_start|>{told}<|developer_end|><|user_start|>Weather? <SPECIAL_66>\
             <|user_end|><|assistant_start|>Let me look.<|tools_prefix|>[{{\"get_weather\": \
             {{\"city\":\"Bern\"}}}}, {{\"get_weather\": {{\"city\":\"Rome\"}}}}]\
             <|tools_suffix|>[sunny, rain]Bern.<|assistant_end|><|user_start|>Thanks<|user_end|>\
             <|assistant_start|>"
        )
    );
}

/// What it deliberates is apart from its answer, and a call made within ends
/// it.
#[test]
fn a_reply_is_read_as_thinking_text_and_calls() {
    let id = |literal: &str| {
        let marks = [V1P1.marks.inner, V1P1.marks.calls].concat();
        let at = marks.iter().position(|mark| *mark == literal);
        Some(at.map_or(300, |at| 256 + at as u32))
    };
    let meta = json!({ "format": "apertus_v1p1" });
    let model = crate::tagged::Model::<Variant>::find(&meta, &json!({}), id).unwrap();
    let read = |reply: &[&str]| {
        let text = || {
            Text::new(|token| match token.checked_sub(256) {
                Some(at) => format!("<SPECIAL_{}>", 69 + at).into_bytes(),
                None => vec![token as u8],
            })
        };
        let mut demux = model.demux(text, false, true);
        let mut events = Vec::new();
        for part in reply {
            if part.starts_with("<SPECIAL") {
                events.extend(demux.feed(id(part).unwrap()));
            } else {
                events.extend(part.bytes().flat_map(|byte| demux.feed(byte.into())));
            }
        }
        events.extend(demux.finish());
        let mut said = (String::new(), String::new(), Vec::new());
        for event in events {
            match event {
                Event::Reasoning(text) => said.0 += &text,
                Event::Text(text) => said.1 += &text,
                Event::ToolCall { name, arguments } => said.2.push((name, arguments)),
                Event::ReasoningEnd => {}
            }
        }
        said
    };
    let calls = r#"[{"now": {}}, {"at": {"city": "Bern"}}]"#;
    let made = vec![
        ("now".to_string(), "{}".to_string()),
        ("at".to_string(), r#"{"city":"Bern"}"#.to_string()),
    ];
    assert_eq!(
        read(&["<SPECIAL_69>", "Hm.", "<SPECIAL_70>", "Yes."]),
        ("Hm.".into(), "Yes.".into(), vec![])
    );
    assert_eq!(
        read(&["Look.", "<SPECIAL_71>", calls]),
        ("".into(), "Look.".into(), made.clone())
    );
    assert_eq!(
        read(&["<SPECIAL_69>", "Hm.", "<SPECIAL_71>", calls]),
        ("Hm.".into(), "".into(), made)
    );
}
