use compat::formats::nemotron::Variant;
use compat::{ChatRequest, Message, Role, Thinking, ToolCall};
use inferlet::pieces::Pieces;

#[test]
fn separated_turns_match_the_whole_prompt() {
    let nano = Variant::default();
    let mut assistant = Message::text(Role::Assistant, "I will call the tool.");
    assistant.reasoning = "A thought".into();
    assistant.tool_calls.push(ToolCall {
        id: "1".into(),
        name: "ping".into(),
        arguments: "{}".into(),
    });
    let mut req = ChatRequest::new(vec![
        Message::text(Role::User, "Hello"),
        assistant.clone(),
        Message::text(Role::Tool, "one"),
        Message::text(Role::Tool, ""),
        Message::text(Role::User, "Again"),
    ]);
    req.tools.push(r#"{"name":"ping"}"#.into());
    req.thinking = Thinking::Disabled;
    let mut p = Pieces::new();
    nano.open(&mut p, None, &req.tools).unwrap();
    nano.user(&mut p, "Hello", None);
    nano.assistant_parts(
        &mut p,
        "A thought",
        "I will call the tool.",
        &assistant.tool_calls,
        false,
    )
    .unwrap();
    nano.results(&mut p, &[("ping", "one"), ("ping", "")]);
    nano.results(&mut p, &[]);
    nano.user(&mut p, "Again", None);
    nano.cue(&mut p, false);
    let tokens = p.try_encode(marked::encode).unwrap();
    let whole = nano.write(&req).unwrap();
    assert_eq!(tokens, whole.try_encode(marked::encode).unwrap());
    let mut quote = Pieces::new();
    nano.assistant_parts(&mut quote, "thought", "Quote </think> here.", &[], false)
        .unwrap();
    let shown = marked::shown(&quote.try_encode(marked::encode).unwrap().tokens);
    assert!(shown.contains("Quote </think> here."));
}
