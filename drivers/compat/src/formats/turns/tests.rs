use super::*;
use crate::Message;
use inferlet::pieces::Mark;
use serde_json::json;

/// A model whose meta states no format.
fn plain() -> Value {
    json!({})
}

fn falcon() -> Value {
    json!({"system": "{}", "user": "\n\nUser: {}", "assistant": "\n\nAssistant: {}",
           "cue": "\n\nAssistant:", "stop": "<|endoftext|>", "strip": true, "squeeze": true})
}

fn request(messages: &[(Role, &str)]) -> ChatRequest {
    ChatRequest::new(messages.iter().map(|&(r, c)| Message::text(r, c)).collect())
}

/// Moondream 2's opening is handed to a picture written first, and to
/// no other: a prompt of no picture keeps it, and it is written once.
#[test]
fn a_first_picture_is_handed_the_opening() {
    let t = Template::stated(&json!({"format": "moondream2"}), &json!({})).unwrap();
    let chat = t.chat.unwrap();
    let written = |pictures: usize, took: bool| {
        let mut m = Message::text(Role::User, "q");
        m.images = vec![Vec::new(); pictures];
        let mut handed = Vec::new();
        let pieces = (chat.write(&ChatRequest::new(vec![m]), |_, _, opening| {
            handed.push(opening.is_some());
            if took {
                *opening = None;
            }
            Ok(())
        }))
        .unwrap();
        (pieces.text().matches("<|endoftext|>").count(), handed)
    };
    assert_eq!(written(0, false), (1, vec![]));
    assert_eq!(written(2, true), (0, vec![true, false]));
    assert_eq!(written(1, false), (1, vec![true]));
}

#[test]
fn each_message_is_written_by_its_roles_pattern() {
    let t = Template::stated(&plain(), &falcon()).unwrap();
    let req = request(&[
        (Role::System, " Be\n\nbrief. "),
        (Role::User, "a\n\nb\n\n\nc {} "),
        (Role::Assistant, "ok"),
        (Role::User, "d"),
    ]);
    assert_eq!(t.refuses(&req), None);
    assert_eq!(
        t.chat
            .unwrap()
            .write(&req, |_, _, _| Ok(()))
            .unwrap()
            .text(),
        "Be\n\nbrief.\n\nUser: a\nb\n\nc {}\n\nAssistant: ok\n\nUser: d\n\nAssistant:"
    );
}

/// Phi-4-mini-reasoning's template writes every system message, wherever
/// it stands, behind its own, in the one turn it opens on.
#[test]
fn a_system_message_is_written_inside_the_opening_that_takes_it() {
    let t = Template::stated(&json!({"format": "phi4_mini_reasoning"}), &json!({})).unwrap();
    let written = |messages: &[(Role, &str)]| {
        let req = request(messages);
        assert_eq!(t.refuses(&req), None);
        let chat = t.chat.as_ref().unwrap();
        chat.write(&req, |_, _, _| Ok(())).unwrap().text()
    };
    let own = "<|system|>Your name is Phi, an AI math expert developed by Microsoft.";
    assert_eq!(
        written(&[(Role::User, "a")]),
        format!("{own}<|end|><|user|>a<|end|><|assistant|>")
    );
    assert_eq!(
        written(&[
            (Role::System, "B."),
            (Role::User, "a"),
            (Role::System, "C.")
        ]),
        format!("{own} B. C.<|end|><|user|>a<|end|><|assistant|>")
    );
}

/// Granite-Docling's task prompt is its tokens, the user's text around
/// it the user's.
#[test]
fn a_release_s_task_prompt_is_its_tokens() {
    let t = Template::stated(&json!({"format": "granite_docling"}), &json!({})).unwrap();
    let pieces = (t.chat.unwrap())
        .write(&request(&[(Role::User, "<doclang> [<ocr>]")]), |_, _, _| {
            Ok(())
        })
        .unwrap();
    let seen = std::cell::RefCell::new(Vec::new());
    let _ = pieces.encode(|run| {
        let mut seen = seen.borrow_mut();
        seen.extend(
            run.iter()
                .filter(|(_, text)| !text.is_empty())
                .map(|(m, text)| ((*m == Mark::Control), text.to_string())),
        );
        Vec::new()
    });
    let seen = seen.into_inner();
    let at = seen
        .iter()
        .position(|(_, text)| text == "<doclang>")
        .unwrap();
    let said: Vec<(bool, &str)> = seen[at..at + 4]
        .iter()
        .map(|(c, text)| (*c, text.as_str()))
        .collect();
    assert_eq!(
        said,
        [
            (true, "<doclang>"),
            (false, " ["),
            (true, "<ocr>"),
            (false, "]")
        ]
    );
}

#[test]
fn a_model_with_no_patterns_serves_completions_alone() {
    let t = Template::stated(&plain(), &json!({"stop": "</s>"})).unwrap();
    assert_eq!(t.chat, None);
    let mut req = request(&[(Role::User, "hi")]);
    assert!(t.refuses(&req).unwrap().contains("no chat template"));
    req.messages.clear();
    req.raw_prompt = Some("hi".into());
    assert_eq!(t.refuses(&req), None);
}

#[test]
fn args_are_refused_by_name() {
    let refused = |args: Value| Template::stated(&plain(), &args).unwrap_err();
    assert!(refused(json!({"stop": "s", "bos": "x"})).contains("`bos`"));
    assert!(refused(json!({"stop": "s", "strip": "x"})).contains("args.strip"));
    assert!(refused(json!({"stop": "s", "strip": true})).contains("all three"));
    assert!(refused(json!({"stop": "s", "user": "{}"})).contains("all three"));
    assert!(refused(json!({"stop": "s", "user": "{} {}"})).contains("args.user"));
    assert!(refused(json!({"stop": "s", "user": "x"})).contains("args.user"));
    assert!(refused(json!({"stop": "s", "open": "x"})).contains("all three"));
    assert!(refused(json!({"stop": "s", "pictures": true})).contains("args.pictures"));
    assert!(refused(json!({"format": "falcon"})).contains("stated by its meta"));
    assert!(refused(json!([1])).contains("table"));
    let t = Template::stated(&plain(), &json!({"stop": "a", "end": "b"})).unwrap();
    assert_eq!(t.stop_ids(|s| (s == "a").then_some(1), || Ok(2)), {
        Err("this tokenizer has no `b`, which `args` names a stop".into())
    });
}

/// A base model's text ends on its tokenizer's `eos` where nothing
/// states a `stop`, and on the route's `stop` over it where one does;
/// a tokenizer that gives `eos` no token is refused by that role.
#[test]
fn an_unstated_stop_is_the_tokenizer_s_eos() {
    let ids = |s: &str| (s == "</s>").then_some(2);
    let t = Template::stated(&plain(), &json!({})).unwrap();
    assert_eq!(t.chat, None);
    assert_eq!(t.stop_ids(ids, || Ok(2)), Ok(vec![2]));
    let none = || Err("this model's tokenizer gives no token the role `eos`".to_string());
    let why = t.stop_ids(ids, none).unwrap_err();
    assert!(
        why.contains("role `eos`") && why.contains("args.stop"),
        "{why}"
    );
    let t = Template::stated(&plain(), &json!({"stop": "</s>"})).unwrap();
    assert_eq!(t.stop_ids(ids, || Ok(7)), Ok(vec![2]));
}

#[test]
fn phi_turns_are_written_from_separate_parts() {
    for format in ["phi4", "phi4_mini"] {
        let t = Template::stated(&json!({"format": format}), &json!({})).unwrap();
        let chat = t.chat.unwrap();
        let req = request(&[
            (Role::System, " Be brief. "),
            (Role::User, " Explain. "),
            (Role::Assistant, " A literal <|end|>. "),
            (Role::User, " Again. "),
        ]);
        let whole = chat.write(&req, |_, _, _| Ok(())).unwrap();
        let mut parts = Pieces::new();
        assert!(chat.open(&mut parts, None, &["{}".into()]).is_err());
        chat.open(&mut parts, Some(" Be brief. "), &[]).unwrap();
        chat.user(&mut parts, " Explain. ");
        chat.assistant_parts(&mut parts, "", " A literal <|end|>. ", &[], false);
        chat.user(&mut parts, " Again. ");
        chat.results(&mut parts, &[]);
        chat.cue(&mut parts, true);
        assert_eq!(parts.text(), whole.text());
        assert!(!chat.cue_opens(true));
    }
}
