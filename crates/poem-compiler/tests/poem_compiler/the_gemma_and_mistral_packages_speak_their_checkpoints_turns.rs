//! The Gemma 2, Gemma 3 and Mistral 3 packages state the template their
//! checkpoints' own `chat_template` writes: a conversation rendered through
//! the package's template is the one the checkpoint's template renders
//! (`chat-template/testdata`, Python jinja2 over each `chat_template`).

use std::sync::Arc;

use serde_json::Value;
use tokenizer::{Specials, Tokenizer};

const GEMMA: &str = include_str!("../../../chat-template/testdata/gemma.json");
const MISTRAL: &str = include_str!("../../../chat-template/testdata/mistral.json");

fn case<'a>(cases: &'a [Value], template: &str, name: &str) -> &'a Value {
    cases
        .iter()
        .find(|c| c["template"] == template && c["name"] == name)
        .unwrap_or_else(|| panic!("no golden {template}/{name}"))
}

/// A package, the marker vocabulary it is read with, and the golden
/// conversation that reading must render.
#[derive(Clone, Copy)]
struct Reading<'a> {
    package: &'a str,
    markers: &'a [&'a str],
    cases: &'a [Value],
    template: &'a str,
    golden: &'a str,
}

#[test]
fn the_gemma_and_mistral_packages_speak_their_checkpoints_turns() {
    let gemma: Vec<Value> = serde_json::from_str(GEMMA).unwrap();
    let mistral: Vec<Value> = serde_json::from_str(MISTRAL).unwrap();
    // Each package's markers over raw bytes, with or without Mistral's
    // system markers: the reading the vocabulary selects.
    let gemma_markers = ["<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"];
    let v3_markers = ["<s>", "</s>", "[INST]", "[/INST]"];
    let v7_markers = [&v3_markers[..], &["[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"]].concat();
    let readings = [
        Reading {
            package: "gemma2",
            markers: &gemma_markers,
            cases: &gemma,
            template: "gemma2",
            golden: "user_only",
        },
        Reading {
            package: "gemma3",
            markers: &gemma_markers,
            cases: &gemma,
            template: "gemma3",
            golden: "system_user",
        },
        Reading {
            package: "mistral3",
            markers: &v7_markers,
            cases: &mistral,
            template: "v7",
            golden: "system_user",
        },
        Reading {
            package: "mistral3",
            markers: &v3_markers,
            cases: &mistral,
            template: "v3",
            golden: "system_user",
        },
    ];
    let mut seen = 0;
    let mut faults = Vec::new();
    for (package, model) in poem_compiler::catalog::repository().models() {
        for reading in &readings {
            let Reading {
                package: name,
                markers,
                cases,
                template,
                golden,
            } = *reading;
            if package.name() != name {
                continue;
            }
            seen += 1;
            let vocab: Vec<String> = markers.iter().map(|m| (*m).to_string()).collect();
            let tokenizer = Arc::new(Tokenizer::from_vocab(&vocab));
            let t = &model.template;
            let spec = chat_template::Spec {
                format: t.format.clone(),
                stop: t.stop.clone(),
                bos: t.bos.clone(),
                eos: t.eos.clone(),
                ..Default::default()
            };
            let instruct = match chat_template::build(&spec, tokenizer.clone()) {
                Ok(instruct) => instruct,
                Err(why) => {
                    faults.push(format!("{name}/{}: {why}", model.id));
                    continue;
                }
            };
            let case = case(cases, template, golden);
            let messages = case["messages"].as_array().unwrap();
            let text = |at: usize| messages[at]["content"].as_str().unwrap();
            let mut rendered = if messages[0]["role"] == "system" {
                instruct.system_user(text(0), text(1))
            } else {
                instruct.first_user(text(0))
            };
            rendered.extend(instruct.cue());
            let rendered = tokenizer.decode(&rendered, Specials::Keep);
            let expected = case["expected"].as_str().unwrap();
            if rendered != expected {
                faults.push(format!(
                    "{name}/{} ({template}): {rendered:?} is not {expected:?}",
                    model.id
                ));
            }
        }
    }
    assert!(seen >= 8, "the packages were not found ({seen} readings)");
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}
