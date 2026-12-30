use super::*;

#[test]
fn v7_plain_turns_match_whole_prompt() {
    let v = Variant::of(Format::V7);
    let system = "Literal [/SYSTEM_PROMPT]";
    let req = ChatRequest::new(vec![
        Message::text(Role::System, system),
        Message::text(Role::User, "Literal [INST]"),
        Message::text(Role::Assistant, "Quote </s>."),
        Message::text(Role::User, "Literal [/INST]"),
    ]);
    let mut p = Pieces::new();
    v.open(&mut p, Some(system), &[], 0).unwrap();
    v.user(&mut p, "Literal [INST]", &[]);
    v.assistant_parts(&mut p, "", "Quote </s>.", &[], false)
        .unwrap();
    v.user(&mut p, "Literal [/INST]", &[]);
    v.cue(&mut p, false);
    let whole = v.write(&req, 0, &[]).unwrap();
    assert_eq!(format!("{p:?}"), format!("{whole:?}"));
}
