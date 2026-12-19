//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`), and V15's against
//! mistral-common's: the text of every prompt.

use compat::{ChatProtocol, ChatRequest, Incoming, parse_chat_as};
use serde_json::{Value, json};

use crate::template::Variant;

fn golden(name: &str) -> Vec<Value> {
    let path = format!("{}/tests/golden/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap()
}

fn named<'a>(rows: &'a [Value], name: &Value) -> &'a Value {
    rows.iter().find(|r| &r["name"] == name).unwrap()
}

/// One prompt of one release, and what its template makes of it.
struct Row {
    release: Value,
    req: ChatRequest,
    time: u64,
    want: Value,
}

fn rows() -> Vec<Row> {
    let (releases, scenarios) = (golden("releases.json"), golden("render.scenario.json"));
    let rows = golden("render.expected.json");
    assert!(rows.len() > 3 * releases.len());
    rows.into_iter()
        .map(|want| {
            let scenario = named(&scenarios, &want["name"]);
            let envelope = Incoming::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
            Row {
                release: named(&releases, &want["release"]).clone(),
                req: parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap(),
                time: scenario["time"].as_u64().unwrap(),
                want,
            }
        })
        .collect()
}

#[test]
fn a_prompt_is_the_text_the_releases_template_writes() {
    for Row {
        release,
        req,
        time,
        want,
    } in rows()
    {
        let variant = Variant::of_args(&release["driver_args"]).unwrap();
        let text = variant.write(&req, time, &[]).unwrap().text();
        assert_eq!(
            json!(text),
            want["text"],
            "{}/{}",
            want["release"],
            want["name"]
        );
    }
}

/// V15's prompt, as mistral-common 1.13.1's `InstructTokenizerV15` writes
/// it (the release's `model_settings_builder`): the tools and settings
/// ahead of the first user turn, reasoning replayed, a call without its id.
#[test]
fn a_v15_prompt_is_the_text_mistral_common_writes() {
    let body = json!({
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": null, "reasoning_content": "Need the tool.",
             "tool_calls": [{"id": "call00001", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "call00001", "content": "sunny"},
            {"role": "assistant", "content": "Sunny."},
            {"role": "user", "content": "Thanks"},
        ],
        "tools": [{"type": "function", "function": {"name": "get_weather",
            "description": "The weather in a city.",
            "parameters": {"type": "object",
                "properties": {"city": {"type": "string", "description": "Café's city"}},
                "required": ["city"]}}}],
        "reasoning_effort": "low",
    });
    let envelope = Incoming::parse(&json!({ "body": body }).to_string()).unwrap();
    let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap();
    let variant = Variant::of_args(&json!({"format": "v15"})).unwrap();
    let text = variant.write(&req, 0, &[]).unwrap().text();
    assert_eq!(
        text,
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"type\": \"function\", \
         \"function\": {\"name\": \"get_weather\", \"description\": \"The weather in a city.\", \
         \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \
         \"description\": \"Café's city\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS]\
         [MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Weather in Paris?\
         [/INST][THINK]Need the tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}\
         </s>[TOOL_RESULTS]sunny[/TOOL_RESULTS]Sunny.</s>[INST]Thanks[/INST]"
    );
}
