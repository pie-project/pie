//! Golden conversations rendered by a checkpoint's own `chat_template`
//! (`testdata/*.json`), written back as Pie's callers write them.

use serde_json::Value;

use crate::{Instruct, SystemPlace};

/// `case`'s messages as compat writes a conversation: the leading system
/// message where [`Instruct::system_place`] puts it, each turn, then the cue
/// when the case asked for one.
pub(crate) fn render(instruct: &dyn Instruct, case: &Value) -> Vec<u32> {
    let messages = case["messages"].as_array().unwrap();
    let text = |m: &Value| m["content"].as_str().unwrap().to_string();
    let (system, rest) = match messages.first() {
        Some(first) if first["role"] == "system" => (Some(text(first)), &messages[1..]),
        _ => (None, &messages[..]),
    };
    let place = instruct.system_place();
    let fold_at = match place {
        SystemPlace::Turn => None,
        SystemPlace::FirstUser => rest.iter().position(|m| m["role"] == "user"),
        SystemPlace::LastUser => rest
            .last()
            .filter(|m| m["role"] == "user")
            .map(|_| rest.len() - 1),
    };
    let mut tokens = match place {
        SystemPlace::Turn => instruct.open(system.as_deref(), &[], None),
        _ => Vec::new(),
    };
    let mut seen = !tokens.is_empty();
    for (at, message) in rest.iter().enumerate() {
        match (message["role"].as_str().unwrap(), &system) {
            ("user", Some(system)) if fold_at == Some(at) => {
                if !seen {
                    tokens.extend(instruct.prefix());
                }
                tokens.extend(instruct.user_with_system(system, &text(message)));
            }
            ("user", _) if !seen => tokens.extend(instruct.first_user(&text(message))),
            ("user", _) => tokens.extend(instruct.user(&text(message))),
            ("assistant", _) => tokens.extend(instruct.assistant(&text(message))),
            (other, _) => panic!("no role `{other}`"),
        }
        seen = true;
    }
    if case["cue"].as_bool().unwrap() {
        tokens.extend(instruct.cue());
    }
    tokens
}

/// A vocabulary of `markers` and the non-ASCII characters of `golden` over
/// raw bytes: what a turn says decodes back to the text it was written from.
pub(crate) fn vocabulary(markers: &[&str], golden: &str) -> Vec<String> {
    let mut vocab: Vec<String> = markers.iter().map(|m| (*m).to_string()).collect();
    for c in golden.chars().filter(|c| !c.is_ascii()) {
        if !vocab.contains(&c.to_string()) {
            vocab.push(c.to_string());
        }
    }
    vocab
}
