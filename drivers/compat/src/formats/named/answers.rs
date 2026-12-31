//! An answer that quotes the mark a thinking block closes on, replayed: what
//! each release's own chat template writes of the turn, the template the
//! measure of when its text is cut there.

use super::table::runs;
use super::{Format, json};
use crate::formats::mimo;
use crate::{ChatRequest, Message, Role};

/// A turn's three requests: its reasoning stated, stated empty, and not.
type Turns = [&'static str; 3];

/// Each format, how its assistant turn opens, and the turn as its template
/// writes it: the conversation's last, and one a user's turn follows.
#[rustfmt::skip]
const TURNS: &[(&str, &str, Option<Turns>, Turns)] = &[
    ("lfm/lfm25", IM,
        Some(["<think>r</think>a</think>b", "a</think>b", "a</think>b"]),
        ["b", "b", "b"]),
    ("lfm/lfm3", IM,
        Some(["<think>r</think>a</think>b", "<think></think>a</think>b", "a</think>b"]),
        ["<think></think>b", "<think></think>b", "<think></think>b"]),
    ("nemotron/nano", IM,
        Some(["<think>\nr\n</think>\na</think>b", "a</think>b", "a</think>b"]),
        ["<think></think>b", "a</think>b", "a</think>b"]),
    ("glm/glm45", "<|assistant|>\n",
        Some(["<think>r</think>\na</think>b", "<think></think>\na</think>b", "<think>a</think>\nb"]),
        ["<think></think>\na</think>b", "<think></think>\na</think>b", "<think></think>\nb"]),
    ("glm/glm47", "<|assistant|>",
        Some(["<think>r</think>a</think>b", "</think>a</think>b", "<think>a</think>b"]),
        ["</think>a</think>b", "</think>a</think>b", "</think>b"]),
    ("glm/glm53", "<|assistant|>",
        Some(["<think>r</think>a</think>b", "<think></think>a</think>b", "<think>a</think>b"]),
        ["<think>r</think>a</think>b", "<think></think>a</think>b", "<think>a</think>b"]),
    ("minimax/m2", "]~b]ai\n",
        Some(["<think>\nr\n</think>\n\na</think>b", "a</think>b", "<think>\na\n</think>\n\nb"]),
        ["a</think>b", "a</think>b", "b"]),
    ("minimax/m3", "]~b]ai\n",
        Some(["<mm:think>r</mm:think>a</mm:think>b", "</mm:think>a</mm:think>b", "<mm:think>a</mm:think>b"]),
        ["<mm:think>r</mm:think>a</mm:think>b", "</mm:think>a</mm:think>b", "<mm:think>a</mm:think>b"]),
    ("mimo/mimo_v2", IM,
        Some(["<think>r</think>a</think>b", "<think></think>a</think>b", "<think>a</think>b"]),
        ["<think></think>a</think>b", "<think></think>a</think>b", "<think></think>b"]),
    ("invoke/dots", "<|assistant|>",
        Some(["<think>\nr\n</think>\n\na</think>b", "a</think>b", "<think>\na\n</think>\n\nb"]),
        ["<think>\nr\n</think>\n\na</think>b", "a</think>b", "<think>\na\n</think>\n\nb"]),
    ("invoke/gigachat", "assistant<|role_sep|>\n",
        Some(["<think>r</think>\n\na</think>b", "<think></think>\n\na</think>b", "<think></think>\n\na</think>b"]),
        ["<think>r</think>\n\na</think>b", "<think></think>\n\na</think>b", "<think></think>\n\na</think>b"]),
    ("invoke/minicpm", IM,
        Some(["<think>\nr\n</think>\n\na</think>b", "a</think>b", "<think>\na\n</think>\n\nb"]),
        ["<think>\nr\n</think>\n\na</think>b", "a</think>b", "<think>\na\n</think>\n\nb"]),
    ("chatml/qwen3", IM, Some(BLOCK), ["a</think>b", "a</think>b", "b"]),
    ("chatml/qwen35", IM, Some(BLOCK), ["a</think>b", "a</think>b", "b"]),
    ("chatml/ornith15", IM, Some(BLOCK), BLOCK),
    ("chatml/qwen38", IM, Some(WHOLE), WHOLE),
    ("chatml/qwq", IM, Some(["a</think>b", "a</think>b", "a</think>b"]), ["b", "b", "b"]),
    ("deepseek/r1", "<｜Assistant｜>", Some(["b", "b", "b"]), ["b", "b", "b"]),
    // A last turn's reasoning, which its template replays, this one drops.
    ("deepseek/v41", "<｜Assistant｜></think>", None, ["a</think>b", "a</think>b", "a</think>b"]),
];

const IM: &str = "<|im_start|>assistant\n";
const BLOCK: Turns = [
    "<think>\nr\n</think>\n\na</think>b",
    "<think>\n\n</think>\n\na</think>b",
    "<think>\na\n</think>\n\nb",
];
const WHOLE: Turns = [BLOCK[0], BLOCK[1], BLOCK[1]];

fn written(format: &str, req: &ChatRequest) -> String {
    if format == "mimo/mimo_v2" {
        let model = json!({"format": "mimo_v2"});
        let variant = mimo::Variant::stated(&model, &json!({})).unwrap();
        return variant.write(req).unwrap().text();
    }
    let runs = runs(&Format::named(format).unwrap(), req, 0).unwrap();
    runs.into_iter().flatten().map(|(_, text)| text).collect()
}

#[test]
fn a_quoted_close_of_thinking_is_cut_where_the_template_cuts_it() {
    let mut wrong = Vec::new();
    for (format, opens, last, past) in TURNS {
        let close = if *format == "minimax/m3" {
            "</mm:think>"
        } else {
            "</think>"
        };
        for (turns, followed) in [(last.as_ref(), false), (Some(past), true)] {
            for (reasoning, want) in [Some("r"), Some(""), None]
                .into_iter()
                .zip(turns.into_iter().flatten())
            {
                let mut turn = Message::text(Role::Assistant, format!("a{close}b"));
                turn.reasoning = reasoning.map(Into::into);
                let user = |text| Message::text(Role::User, text);
                let mut messages = vec![user("one"), turn];
                messages.extend(followed.then(|| user("two")));
                let got = written(format, &ChatRequest::new(messages));
                let (_, got) = got.split_once(opens).unwrap();
                let ends = ["<|", "<｜", "[e~["].iter().filter_map(|end| got.find(end));
                let got = &got[..ends.min().unwrap()];
                if got != *want {
                    wrong.push(format!(
                        "{format}, reasoning {reasoning:?}, followed {followed}:\n  {got:?}\n  not {want:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
