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
