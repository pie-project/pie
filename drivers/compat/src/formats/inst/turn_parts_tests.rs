use super::*;
use inferlet::pieces::Mark;

#[test]
fn v7_plain_turns_match_whole_prompt() {
    let variant = Variant::of(Format::V7);
    let mut reply = Message::text(Role::Assistant, "Literal </s> and </think>");
    reply.reasoning = "Ignored [TOOL_CALLS]".into();
    let req = ChatRequest::new(vec![
        Message::text(Role::System, "Literal [/SYSTEM_PROMPT]"),
        Message::text(Role::User, "Literal [INST]"),
        reply,
        Message::text(Role::User, "Literal [/INST]"),
    ]);
    let whole = variant.write(&req, 0, &[]).unwrap();
    let mut p = Pieces::new();
    variant
        .open(&mut p, Some("Literal [/SYSTEM_PROMPT]"), &[], 0)
        .unwrap();
    variant.user(&mut p, "Literal [INST]", &[]);
    variant
        .assistant_parts(&mut p, "Ignored", "Literal </s> and </think>", &[], false)
        .unwrap();
    variant.user(&mut p, "Literal [/INST]", &[]);
    variant.cue(&mut p, false);
    assert!(!variant.cue_opens(true));
    assert!(Variant::of(Format::V15).open(&mut p, None, &[], 0).is_err());
    assert!(variant.open(&mut p, None, &[String::new()], 0).is_err());
    let marked = |run: &[(Mark, &str)]| {
        run.iter()
            .flat_map(|(mark, text)| {
                text.bytes()
                    .map(|b| u32::from(b) + if *mark == Mark::Data { 256 } else { 0 })
            })
            .collect()
    };
    assert_eq!(p.encode(marked), whole.encode(marked));
    assert_eq!(
        p.text(),
        "<s>[SYSTEM_PROMPT]Literal [/SYSTEM_PROMPT][/SYSTEM_PROMPT][INST]Literal [INST][/INST]Literal </s> and </think></s>[INST]Literal [/INST][/INST]"
    );
}
