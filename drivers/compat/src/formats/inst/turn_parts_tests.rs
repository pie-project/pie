use super::*;
use inferlet::pieces::Mark;

#[test]
fn v7_plain_turns_match_whole_prompt() {
    let variant = Variant::of(Format::V7);
    let system = "Literal [/SYSTEM_PROMPT]";
    let mut reply = Message::text(Role::Assistant, "Literal </s> and </think>");
    reply.reasoning = "Ignored".into();
    let req = ChatRequest::new(vec![
        Message::text(Role::System, system),
        Message::text(Role::User, "Literal [INST]"),
        reply,
        Message::text(Role::User, "Literal [/INST]"),
    ]);
    let mut p = Pieces::new();
    variant.open(&mut p, Some(system), &[], 0).unwrap();
    variant.user(&mut p, "Literal [INST]", &[]);
    variant
        .assistant_parts(&mut p, "Ignored", "Literal </s> and </think>", &[], false)
        .unwrap();
    variant.user(&mut p, "Literal [/INST]", &[]);
    variant.cue(&mut p, false);
    assert!(Variant::of(Format::V15).open(&mut p, None, &[], 0).is_err());
    assert!(variant.open(&mut p, None, &[String::new()], 0).is_err());
    let marked = |run: &[(Mark, &str)]| {
        run.iter()
            .flat_map(|(mark, text)| {
                text.bytes()
                    .map(|b| u32::from(b) + 256 * (*mark == Mark::Data) as u32)
            })
            .collect()
    };
    let encoded = p.encode(marked);
    assert_eq!(encoded, variant.write(&req, 0, &[]).unwrap().encode(marked));
    let mut data = Vec::new();
    for token in encoded.tokens.into_iter().filter(|&t| t >= 256) {
        data.push((token - 256) as u8);
    }
    let want = b"Literal [/SYSTEM_PROMPT]Literal [INST]Literal </s> and </think>Literal [/INST]";
    assert_eq!(data, want);
}
