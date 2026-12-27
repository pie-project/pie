use super::*;
use crate::ToolCall;

/// A conversation with tools, a call and its result, and one of no system
/// message, as the release's template writes them (rendered from its
/// `chat_template.jinja`).
#[test]
fn a_conversation_is_written_as_the_first_release_writes_it() {
    let mut req = ChatRequest::new(vec![
        Message::text(Role::System, "Be brief. Reasoning effort: high."),
        Message::text(Role::User, "Weather in Paris?"),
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
    req.tools = [
        r#"{"type": "function", "function": {"name": "get_weather", "description": "Weather now.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#,
        r#"{"type": "function", "function": {"name": "web.find", "description": "", "parameters": {}}}"#,
        r#"{"type": "function", "function": {"name": "web.open", "description": "Opens.", "parameters": {}}}"#,
    ]
    .map(String::from)
    .to_vec();
    assert_eq!(write(&req, 0, &[]).unwrap().text(), WANT);

    let marked = |p: &Pieces| p.encode(|run| format!("{run:?}").bytes().map(u32::from).collect());
    for two in [false, true] {
        let mut p = Pieces::new();
        open(
            &mut p,
            Some(&req.messages[0].content),
            &req.tools,
            0,
            req.effort,
        )
        .unwrap();
        user(&mut p, "Weather in Paris?", &[]);
        let calls = &req.messages[2].tool_calls;
        assistant_parts(&mut p, "Look it up.", "Checking.", calls, false, false).unwrap();
        let mut replies = vec![("get_weather", "Sunny")];
        if two {
            replies.push(("web.find", "More"));
        }
        results(&mut p, &replies);
        assistant_parts(&mut p, "", "It is sunny.", &[], false, false).unwrap();
        user(&mut p, "Thanks", &[]);
        cue(&mut p, true);
        assert!(!cue_opens(true));
        assert_eq!(marked(&p), marked(&write(&req, 0, &[]).unwrap()));
        if !two {
            req.messages[2].tool_calls.push(ToolCall {
                id: "c2".into(),
                name: "web.find".into(),
                arguments: "{}".into(),
            });
            req.messages.insert(
                4,
                Message {
                    tool_call_id: Some("c2".into()),
                    ..Message::text(Role::Tool, "More")
                },
            );
        }
    }
    let mut p = Pieces::new();
    open(&mut p, None, &[], 0, None).unwrap();
    user(&mut p, "Hi", &[]);
    cue(&mut p, false);
    let plain = ChatRequest::new(vec![Message::text(Role::User, "Hi")]);
    assert_eq!(marked(&p), marked(&write(&plain, 0, &[]).unwrap()));

    let mut req = ChatRequest::new(vec![Message::text(Role::User, "Hi")]);
    req.effort = Some(Effort::Medium);
    req.response_format = ResponseFormat::JsonSchema(r#"{"type": "object"}"#.into());
    // 2034-11-25.
    let text = write(&req, 2_048_025_600, &[]).unwrap().text();
    assert_eq!(text, WANT_PLAIN);
}

const WANT: &str = r#"<|begin_of_text|><|start|>system<|message|>Be brief. Reasoning strength: high.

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
{"name": "get_weather", "description": ""}
{"name": "web", "description": ""}
// Function schemas
{"name": "get_weather", "description": "Weather now.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
{"name": "web.find", "description": "", "parameters": {}}
{"name": "web.open", "description": "Opens.", "parameters": {}}

Here's an example of how to call a function in the tool set:
(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)

to=example_tool_name.example_function_name

<atem:function_calls>
<atem:invoke name="example_tool_name.example_function_name">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
</atem:invoke>
</atem:function_calls>

# Valid recipients: "self", "get_weather.*", "web.*", "user".<|eot|><|start|>user<|message|>Weather in Paris?<|eot|><|start|>assistant to=self<|message|>Look it up.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Paris "FR"</atem:parameter>
<atem:parameter name="days">[1, 2]</atem:parameter>
<atem:parameter name="live">true</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool get_weather<|message|><tool_output name="get_weather">
Sunny
</tool_output><|eot|><|start|>assistant to=user<|message|>It is sunny.<|eot|><|start|>user<|message|>Thanks<|eot|><|start|>assistant"#;

const WANT_PLAIN: &str = r#"<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.
Knowledge cutoff: 2026-01-04.
Current date: 2034-11-25.

Reasoning strength: medium.

In your final response to the user's latest message the output must adhere to the following json schema: {"type": "object"}

# Valid recipients: "self", "user".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant"#;

#[test]
fn system_text_keeps_literal_marks_in_the_first_release() {
    let req = ChatRequest::new(vec![
        Message::text(
            Role::System,
            "Explain the literal <|eot|> and <image> and <video>.",
        ),
        Message::text(Role::User, "Read the file."),
    ]);
    let want = r#"<|begin_of_text|><|start|>system<|message|>Explain the literal <|eot|> and <image> and <video>.

Reasoning strength: high.

# Valid recipients: "self", "user".<|eot|><|start|>user<|message|>Read the file.<|eot|><|start|>assistant"#;
    assert_eq!(write(&req, 0, &[]).unwrap().text(), want);
    let later = super::super::write(&req, 0, &[]).unwrap().text();
    assert!(later.contains("Explain the literal < |eot|> and < image> and < video>."));
}

#[test]
fn boolean_response_schemas_are_stated() {
    let mut req = ChatRequest::new(vec![Message::text(Role::User, "Hi")]);
    req.effort = Some(Effort::Medium);
    for schema in ["true", "false"] {
        req.response_format = ResponseFormat::JsonSchema(schema.into());
        let text = write(&req, 2_048_025_600, &[]).unwrap().text();
        assert_eq!(text, WANT_PLAIN.replace(r#"{"type": "object"}"#, schema));
    }
}
