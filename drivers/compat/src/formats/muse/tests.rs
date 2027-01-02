use super::*;
use crate::ToolCall;
use inferlet::pieces::Mark;

/// A conversation with tools, a call and its result, as the release's
/// template writes it (rendered from its `chat_template.jinja`): the
/// request's text escaped, the system's effort spelled as the strength
/// that stands for the request's.
#[test]
fn a_conversation_is_written_as_the_release_writes_it() {
    // 2034-11-25.
    let text = write(&conversation(), 2_048_025_600, &Media::default())
        .unwrap()
        .text();
    assert_eq!(text, WANT);
}

/// Spark Open's template (the release's model page has it) writes the same
/// conversation so, a request's `<audio>` broken too.
#[test]
fn spark_writes_it_as_its_own_release_does() {
    let mut req = conversation();
    req.messages[1] = Message::text(Role::User, "Weather in Paris & <audio>?");
    let text = write_spark(&req, 2_048_025_600, &Media::default())
        .unwrap()
        .text();
    let (constraints, rest) = (
        WANT.find("\n\nTool Use").unwrap(),
        "\n\nUse the appropriate",
    );
    let want = [&WANT[..constraints], &WANT[WANT.find(rest).unwrap()..]].concat();
    let want = (want.replace(GLIMMER15.model, SPARK.model))
        .replace(GLIMMER15.cutoff, "2026-01-04")
        .replace(
            "like the following:",
            "like the following as part of your reply to the user:",
        )
        .replace("< |Rome|>", "< audio>");
    assert_eq!(text, want);
}

/// A picture and a clip stand in a message where they were sent.
#[test]
fn a_message_s_media_stand_in_its_order() {
    let mut m = Message::text(Role::User, "a");
    m.push_clip(crate::image::Picture::Bytes(vec![0]));
    m.push_image(vec![0]);
    let span = |tokens: &[u32]| {
        vec![vec![Span {
            tokens: tokens.to_vec(),
            run: 0,
        }]]
    };
    let media = Media {
        pictures: span(&[7, 7]),
        clips: span(&[9]),
    };
    let mut p = Pieces::new();
    content(&SPARK, &mut p, &m, &media, 0);
    let bytes = |run: &[(Mark, &str)]| -> Vec<u32> {
        (run.iter().flat_map(|(_, text)| text.bytes()).map(u32::from)).collect()
    };
    assert_eq!(p.encode(bytes).tokens, [97, 9, 7, 7]);
}

/// What Spark writes, read by whom each message names: no one is reasoning,
/// the `developer`'s is dropped, and one it leaves with no mark ends where
/// the next one's header begins.
#[test]
fn a_spark_reply_is_read_by_its_recipients() {
    use super::demux::{Demux, Event, Marks};
    const MARKS: [&str; 3] = ["<|start|>", "<|message|>", "<|eom|>"];
    let read = |reply: &str, spark: bool| {
        let bytes = |token: u32| match token.checked_sub(256) {
            Some(mark) => MARKS[mark as usize].as_bytes().to_vec(),
            None => vec![token as u8],
        };
        let marks = Marks {
            start: 256,
            message: 257,
            eom: 258,
        };
        let mut demux = Demux::new(bytes, marks, vec!["{}".into()], false).spark(spark);
        let (mut events, mut rest) = (Vec::new(), reply);
        while !rest.is_empty() {
            let mark = MARKS.iter().position(|mark| rest.starts_with(mark));
            let token = mark.map_or(u32::from(rest.as_bytes()[0]), |mark| 256 + mark as u32);
            rest = &rest[mark.map_or(1, |mark| MARKS[mark].len())..];
            events.extend(demux.feed(token));
        }
        events.extend(demux.finish(true));
        let (mut reasoning, mut text, mut calls) = (String::new(), String::new(), Vec::new());
        for event in events {
            match event {
                Event::Reasoning(said) => reasoning += &said,
                Event::Text(said) => text += &said,
                Event::ToolCall { name, arguments } => calls.push((name, arguments)),
                Event::ReasoningEnd => {}
            }
        }
        (reasoning, text, calls)
    };
    let said = |reasoning: &str, text: &str| (reasoning.to_string(), text.to_string(), vec![]);
    let call = "<|message|><atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n\
                </atem:function_calls>";
    for (reply, want) in [
        (
            " to=self<|message|>Not to=me.<|eom|><|start|>assistant to=user<|message|>At it".into(),
            said("Not to=me.", "At it"),
        ),
        (
            "<|message|>Hm.<|eom|><|start|>assistant to=developer<|message|>so<|eom|><|start|>\
             assistant to=commentary<|message|>Wait.<|eom|>"
                .into(),
            said("Hm.", "Wait."),
        ),
        (
            " to=self<|message|>Think. to=user<|message|>Done.".into(),
            said("Think. ", "Done."),
        ),
        (
            format!(" to=self<|message|>The time. to=now{call}"),
            (
                "The time. ".into(),
                String::new(),
                vec![("now".into(), "{}".into())],
            ),
        ),
    ] as [(String, _); 4]
    {
        assert_eq!(read(&reply, true), want, "{reply}");
    }
    let reasoning = format!("Example: `to=now{call}`.");
    let reply = format!(" to=self<|message|>{reasoning}<|eom|><|start|>assistant to=now{call}");
    assert_eq!(
        read(&reply, false),
        (reasoning, String::new(), vec![("now".into(), "{}".into())]),
        "{reply}"
    );
}

fn conversation() -> ChatRequest {
    let tools = [
        r#"{"type": "function", "function": {"name": "get_weather", "description": "Weather <|x|> now.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#,
        r#"{"type": "function", "function": {"name": "ping", "parameters": {}}}"#,
    ];
    let mut req = ChatRequest::new(vec![
        Message::text(Role::System, "Be brief. Reasoning effort: high."),
        Message::text(Role::User, "Weather in Paris & <|Rome|>?"),
        Message {
            reasoning: Some("Look it up.".into()),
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
    req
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
