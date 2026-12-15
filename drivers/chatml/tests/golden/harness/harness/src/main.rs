//! Records what compat's prompt (its prompt.rs, compiled as it is) built
//! over the host's ChatML for each variant lib/qwen35.poem states.
use std::sync::Arc;

use serde_json::{Value, json};

mod request {
    pub use inferlet_wire::{ChatRequest as Request, Effort, Message, Role, Thinking};
}
#[path = "../../../../../../../crates/builtins/inferlets/compat/src/prompt.rs"]
#[allow(dead_code)]
mod prompt;

/// lib/qwen35.poem's four ChatML templates, and the driver_args that name each.
fn variants() -> Vec<(&'static str, chat_template::chatml::ChatML, Value)> {
    let stop = vec!["<|im_end|>".to_string(), "<|endoftext|>".to_string()];
    let chatml = |preserve: bool, effort: bool, xml: bool, suffix: &str| chat_template::chatml::ChatML {
        thinking: true,
        preserve_thinking: preserve,
        reasoning_effort: effort,
        tools: true,
        xml_tools: xml,
        generation_suffix: suffix.to_string(),
        stop_tokens: stop.clone(),
    };
    vec![
        ("chatml", chatml(false, false, true, "<think>\n"), json!({})),
        ("interleaved", chatml(true, false, false, "<think>\n"), json!({"preserve_thinking": true, "xml_tools": false})),
        ("qwen38", chatml(true, true, true, "<think>\n"), json!({"preserve_thinking": true, "reasoning_effort": true})),
        ("next", chatml(false, false, false, ""), json!({"xml_tools": false, "think_cue": false})),
    ]
}

/// One entry a line, so a re-recording diffs by entry.
fn lines(entries: &[Value]) -> String {
    let rows: Vec<String> = entries.iter().map(Value::to_string).collect();
    format!("[\n{}\n]\n", rows.join(",\n"))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (tok_path, dir) = (&args[1], &args[2]);
    let tok = Arc::new(tokenizer::Tokenizer::from_file(std::path::Path::new(tok_path)).expect("tokenizer"));
    let scenarios: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/render.scenario.json")).unwrap()).unwrap();
    let mut out = Vec::new();
    for (variant, config, driver_args) in variants() {
        let instruct: Arc<dyn chat_template::Instruct> =
            Arc::new(chat_template::chatml::ChatMLInstruct::try_new(tok.clone(), config).expect("template"));
        inferlet::serve(instruct.clone(), tok.clone());
        for s in &scenarios {
            let name = s["name"].as_str().unwrap();
            let env = inferlet_wire::Envelope::parse(&json!({"body": s["body"]}).to_string()).unwrap();
            let req = inferlet_wire::parse_chat_as(&inferlet_wire::ChatProtocol::OpenAiChat, &env)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let p = prompt::build(&req).unwrap();
            let thinks = prompt::thinks(&req);
            let cue = inferlet::chat::cue_thinking(thinks);
            let inside = instruct.reasoning_decoder_for_cue(&cue).starts_inside();
            out.push(json!({
                "variant": variant,
                "driver_args": driver_args,
                "name": name,
                "tokens": p.tokens,
                "text": tok.decode(&p.tokens, tokenizer::Specials::Keep),
                "thinks": thinks,
                "starts_inside": inside,
                "stops": instruct.seal(),
            }));
        }
    }
    std::fs::write(format!("{dir}/render.expected.json"), lines(&out)).unwrap();
    println!("{} prompts", out.len());

    // What the host's decoders read from each output: the reasoning the
    // block held and the calls after it, the cue having opened the block
    // (Qwen 3.5's) or not (Qwen3-Next's).
    let outputs: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/parse.scenario.json")).unwrap()).unwrap();
    let mut parsed = Vec::new();
    for (variant, config, _) in variants() {
        let instruct = chat_template::chatml::ChatMLInstruct::try_new(tok.clone(), config.clone()).unwrap();
        use chat_template::Instruct;
        for o in outputs.iter().filter(|o| o["xml"].as_bool() == Some(config.xml_tools)) {
            let cue = instruct.cue();
            let inside = instruct.reasoning_decoder_for_cue(&cue).starts_inside();
            let mut text = o["text"].as_str().unwrap().to_string();
            // A cue that opened the block: the output starts inside it.
            if inside {
                text = text.strip_prefix("<think>\n").unwrap_or(&text).to_string();
            }
            let tokens = tok.encode(&text);
            let mut reasoning = instruct.reasoning_decoder_for_cue(&cue);
            let mut tools = instruct.tool_decoder();
            let (mut thought, mut calls) = (String::new(), Vec::new());
            let mut done = false;
            for &t in &tokens {
                if !done {
                    for e in reasoning.feed(&[t]) {
                        match e {
                            chat_template::ReasoningEvent::Complete(r) => {
                                thought = r;
                                done = true;
                            }
                            // A block the output never closes: all of it reasoning.
                            chat_template::ReasoningEvent::Delta(d) if inside => thought.push_str(&d),
                            _ => {}
                        }
                    }
                    continue;
                }
                for e in tools.feed(&[t]) {
                    if let chat_template::ToolEvent::Call(name, arguments) = e {
                        calls.push(json!({"name": name, "arguments": arguments}));
                    }
                }
            }
            parsed.push(json!({
                "variant": variant,
                "name": o["name"],
                "tokens": tokens,
                "starts_inside": inside,
                "reasoning": thought,
                "calls": calls,
            }));
        }
    }
    std::fs::write(format!("{dir}/parse.expected.json"), lines(&parsed)).unwrap();
    println!("{} outputs", parsed.len());
}
