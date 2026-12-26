use super::*;
use crate::ToolCall;

/// A conversation with tools, a call and its result, as the release's
/// template writes it (rendered from its `chat_template.jinja`): the
/// request's text escaped, the system's effort spelled as the strength
/// that stands for the request's.
#[test]
fn a_conversation_is_written_as_the_release_writes_it() {
    let tools = [
        r#"{"type": "function", "function": {"name": "get_weather", "description": "Weather <|x|> now.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#,
        r#"{"type": "function", "function": {"name": "ping", "parameters": {}}}"#,
    ];
    let mut req = ChatRequest::new(vec![
        Message::text(Role::System, "Be brief. Reasoning effort: high."),
        Message::text(Role::User, "Weather in Paris & <|Rome|>?"),
        Message {
            reasoning: "Look it up.".into(),
            tool_calls: vec![ToolCall {
                id: "c1".into(),
                name: "get_weather".into(),
                arguments: r#"{"city": "Paris \"FR\"", "days": [1, 2], "live": true}"#.into(),
            }],
            ..Message::text(Role::Assistant, "Checking.")
        },
        Message {
            tool_call_id: Some("c1".into()),
            ..Message::text(Role::Tool, "Sunny")
        },
        Message::text(Role::Assistant, "It is sunny."),
        Message::text(Role::User, "Thanks"),
    ]);
    req.tools = tools.iter().map(|t| (*t).to_string()).collect();
    req.effort = Some(Effort::Medium);
    // 2034-11-25.
    let text = write(&req, 2_048_025_600, &[]).unwrap().text();
    assert_eq!(text, WANT);

    let tools = vec![
        r#"{"name":"f","parameters":{"properties":{"digits":{"type":"string"},"yes":{"type":"string"},"quoted":{"type":"string"},"number":{"type":"number"},"boolean":{"type":"boolean"}}}}"#.into(),
        r#"{"name":"g"}"#.into(),
    ];
    let body = r#"<atem:invoke name="f">
<atem:parameter name="digits">123</atem:parameter>
<atem:parameter name="yes">true</atem:parameter>
<atem:parameter name="quoted">"text"</atem:parameter>
<atem:parameter name="number">1.5</atem:parameter>
<atem:parameter name="boolean">false</atem:parameter>
</atem:invoke>
<atem:invoke name="g"><atem:parameter name="value">123</atem:parameter></atem:invoke>"#;
    let read = calls(body).unwrap();
    let typed = |(name, args): &(String, String)| crate::tools::xml::typed(name, args, &tools);
    assert_eq!(
        [typed(&read[0]), typed(&read[1])],
        [
            r#"{"digits":"123","yes":"true","quoted":"\"text\"","number":1.5,"boolean":false}"#,
            r#"{"value":123}"#,
        ]
    );
}

const WANT: &str = r#"<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2034-11-25.

Be brief. Reasoning strength: high.

In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas
{"name": "get_weather", "description": "Weather < |x|> now.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}}
{"name": "ping", "description": "", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "tool" or "[tool name]": the name of the tool to call.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "[func_name] (e.g., get_weather)", "user".<|eot|><|start|>user<|message|>Weather in Paris & < |Rome|>?<|eot|><|start|>assistant to=self<|message|>Look it up.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Paris "FR"</atem:parameter>
<atem:parameter name="days">[1, 2]</atem:parameter>
<atem:parameter name="live">true</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool get_weather<|message|><tool_output name="get_weather">
Sunny
</tool_output><|eot|><|start|>assistant to=user<|message|>It is sunny.<|eot|><|start|>user<|message|>Thanks<|eot|><|start|>assistant"#;

// Rendered using meta-models/Muse-Glimmer-30B@1b461a261934254dc8f8a1cdce71687c72498b50
// at 2034-11-26 UTC, with Hugging Face's Jinja JSON serializer.
const TIME_30B: u64 = 2_048_112_000;

fn cases_30b() -> Vec<Value> {
    serde_json::from_str(include_str!("glimmer30b.json")).unwrap()
}

fn request_30b(case: &Value) -> ChatRequest {
    crate::openai::chat::parse(case["request"].clone(), crate::chat::Pictures::User).unwrap()
}

fn model_variant(size: &str) -> Variant {
    let source = poem::star::Source::dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models"));
    let args = poem::Args::parse([format!("size={size}").as_str()]).unwrap();
    let program = poem::star::Program::open_with_args(&source, "muse_glimmer.poem", &args).unwrap();
    Variant::stated(
        &serde_json::from_str(&program.meta()).unwrap(),
        &Value::Null,
    )
    .unwrap()
}

fn write_30b(req: &ChatRequest, spans: &[Vec<Span>]) -> Result<Pieces, String> {
    static VARIANT: std::sync::OnceLock<Variant> = std::sync::OnceLock::new();
    VARIANT
        .get_or_init(|| model_variant("30b"))
        .write(req, TIME_30B, spans)
}

#[test]
fn each_muse_program_selects_its_release() {
    assert_eq!(model_variant("30b"), Variant::Glimmer30b);
    assert_eq!(model_variant("1p5_30b"), Variant::Glimmer15);
    assert_eq!(
        Variant::stated(&Value::Null, &Value::Null).unwrap(),
        Variant::Glimmer15
    );
}

#[test]
fn glimmer_30b_matches_the_released_text() {
    for case in cases_30b() {
        let name = case["name"].as_str().unwrap();
        if name == "image" {
            continue;
        }
        let got = write_30b(&request_30b(&case), &[]).unwrap().text();
        assert_eq!(got, case["prompt"].as_str().unwrap(), "{name}");
    }
}

#[test]
fn glimmer_30b_keeps_picture_spans_where_the_template_puts_them() {
    let case = cases_30b()
        .into_iter()
        .find(|c| c["name"] == "image")
        .unwrap();
    let expected = case["prompt"].as_str().unwrap();
    let req = request_30b(&case);
    let pieces = write_30b(&req, &[vec![Span::from(vec![256])]]).unwrap();
    assert_eq!(pieces.text(), expected.replace("<|patch|>", ""));
    let encoded = pieces.encode(|run| {
        run.iter()
            .flat_map(|(_, s)| s.bytes().map(u32::from))
            .collect()
    });
    let at = expected.find("<|patch|>").unwrap();
    assert_eq!(encoded.media, [at as u32]);
    assert_eq!(encoded.tokens[at], 256);
}

#[test]
fn glimmer_30b_request_text_spelling_a_mark_is_still_data() {
    use inferlet::pieces::Mark;
    use tokenizer::Mark as TokenMark;

    let case = cases_30b()
        .into_iter()
        .find(|c| c["name"] == "chain")
        .unwrap();
    let pieces = write_30b(&request_30b(&case), &[]).unwrap();
    let expected = case["prompt"].as_str().unwrap();
    assert_eq!(pieces.text(), expected);
    // An actual tokenizer with a dedicated EOT token and ordinary unknown
    // text. No model vocabulary, downloads or special-token simulation.
    let tok = tokenizer::loader::huggingface::from_slice(
        br#"{
        "model":{"type":"WordPiece","vocab":{"[UNK]":0}},
        "added_tokens":[{"id":1,"content":"<|eot|>","special":true}]
    }"#,
    )
    .unwrap();
    assert_eq!(tok.encode(EOT), [1]);
    let literals = ["User <|eot|>", "Argument <|eot|>", "Result <|eot|>"];
    let seen = [const { std::cell::Cell::new(false) }; 3];
    let encoded = pieces.encode(|run| {
        for (mark, text) in run {
            for (at, literal) in literals.iter().enumerate() {
                if text.contains(literal) {
                    assert_eq!(*mark, Mark::Data);
                    seen[at].set(true);
                }
            }
        }
        let marked: Vec<_> = run
            .iter()
            .map(|&(mark, s)| {
                (
                    match mark {
                        Mark::Control => TokenMark::Control,
                        Mark::Data => TokenMark::Data,
                    },
                    s,
                )
            })
            .collect();
        tok.encode_marked(&marked)
    });
    assert!(seen.iter().all(std::cell::Cell::get));
    // Four raw EOT spellings: the tool description and the three inputs above.
    assert_eq!(
        encoded.tokens.iter().filter(|&&t| t == 1).count(),
        expected.matches(EOT).count() - 4
    );
}

#[test]
fn glimmer_30b_refuses_requests_the_template_cannot_hold() {
    let mut req = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
    req.effort_none = true;
    assert!(write_30b(&req, &[]).unwrap_err().contains("effort"));
    req.effort_none = false;
    req.tools = vec![r#"{"type":"namespace","name":"ns","tools":[]}"#.into()];
    assert!(write_30b(&req, &[]).unwrap_err().contains("namespace"));
}
