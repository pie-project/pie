//! Golden replies: what the compat inferlets answered, byte for byte.
//!
//! Each `golden/<name>.scenario.json` is a request envelope and a scripted
//! generation: per choice, the events a generation produced and how it
//! ended, beside the host's values (short id, model name, each token's
//! text). Its `golden/<name>.expected.json` was written by running the
//! compat inferlets' own `main` on the scenario natively, with only their
//! host boundary stubbed: the generation replays the script, and every
//! frame `session.send` would have sent is recorded. This replays the same
//! script through this crate, the way a driver would, and expects the same
//! frames, the same body or error, and the same parsed request per choice:
//! to the byte, but for how an `f32` is spelled ([`respelled`]).

use std::path::{Path, PathBuf};

use compat::{
    ApiError, ChatProtocol, ChatRequest, ChatStream, Effort, Finish, Finished, Host, Incoming,
    Logprob, ResponseFormat, Role, SseEvent, Thinking, Token, ToolCall, ToolChoice, emit_json,
    parse_chat, sse_content, sse_done, sse_finish, sse_logprobs, sse_prompt_logprobs,
    sse_prompt_tokens, sse_reasoning, sse_reasoning_end, sse_start, sse_tokens, sse_tool_call,
};
use serde_json::{Value, json};

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

struct Scenario {
    raw: Value,
}

impl Scenario {
    fn token(&self, id: u32) -> Token {
        let text = self.raw["decode"]
            .get(id.to_string())
            .and_then(Value::as_str)
            .unwrap_or("");
        Token::new(id, text, text.as_bytes().to_vec())
    }

    fn logprob(&self, v: &Value) -> Logprob {
        Logprob {
            logprob: v["logprob"].as_f64().unwrap() as f32,
            rank: v["rank"].as_u64().map(|r| r as u32),
            top: v["top"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|p| {
                    (
                        self.token(p[0].as_u64().unwrap() as u32),
                        p[1].as_f64().unwrap() as f32,
                    )
                })
                .collect(),
        }
    }

    fn sampled(&self, v: &Value) -> Vec<(Token, Logprob)> {
        v.as_array()
            .into_iter()
            .flatten()
            .map(|lp| {
                (
                    self.token(lp["token"].as_u64().unwrap() as u32),
                    self.logprob(lp),
                )
            })
            .collect()
    }

    fn prompt_scored(&self, v: &Value) -> Vec<(Token, Option<Logprob>)> {
        v.as_array()
            .into_iter()
            .flatten()
            .map(|p| {
                let token = self.token(p[0].as_u64().unwrap() as u32);
                let lp = (!p[1].is_null()).then(|| self.logprob(&p[1]));
                (token, lp)
            })
            .collect()
    }

    fn outcome(&self, v: &Value) -> Finished {
        let finish = match v["finish"].as_str().unwrap() {
            "stop" => Finish::Stop,
            "stop_sequence" => Finish::StopSequence,
            "length" => Finish::Length,
            "tool_calls" => Finish::ToolCalls,
            "abort" => Finish::Abort,
            other => panic!("finish {other}"),
        };
        let mut o = Finished::new(finish, v["content"].as_str().unwrap_or(""));
        o.stop_sequence = v["stop_sequence"].as_str().map(str::to_string);
        o.stop_reason = v["stop_reason"].as_str().map(str::to_string);
        o.stop_token = v["stop_token"].as_u64().map(|t| t as u32);
        o.prompt_tokens = v["prompt_tokens"].as_u64().unwrap_or(0) as usize;
        o.cached_tokens = v["cached_tokens"].as_u64().unwrap_or(0) as usize;
        o.completion_tokens = v["completion_tokens"].as_u64().unwrap_or(0) as usize;
        o.reasoning = v["reasoning"].as_str().unwrap_or("").to_string();
        o.tool_calls = v["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
            .map(call)
            .collect();
        o.logprobs = self.sampled(&v["logprobs"]);
        o.prompt_logprobs = self.prompt_scored(&v["prompt_logprobs"]);
        o.prompt_token_ids = ids(&v["prompt_token_ids"]);
        o.token_ids = ids(&v["token_ids"]);
        o
    }

    fn choice(&self, index: u32) -> &Value {
        let choices = self.raw["choices"].as_array().unwrap();
        &choices[(index as usize).min(choices.len() - 1)]
    }
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect()
}

fn call(v: &Value) -> ToolCall {
    ToolCall {
        id: v["id"].as_str().unwrap().to_string(),
        name: v["name"].as_str().unwrap().to_string(),
        arguments: v["arguments"].as_str().unwrap().to_string(),
    }
}

/// The request as plain JSON, in the shape the golden harness wrote the
/// compat request in. A seed only where the request named one.
fn canonical(req: &ChatRequest, seeded: bool) -> Value {
    let role = |r: Role| match r {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let messages: Vec<Value> = req
        .messages
        .iter()
        .map(|m| {
            json!({
                "role": role(m.role), "content": m.content, "reasoning": m.reasoning,
                "images": m.images,
                "tool_calls": m.tool_calls.iter().map(|c| json!({"id": c.id, "name": c.name, "arguments": c.arguments})).collect::<Vec<_>>(),
                "tool_name": m.tool_name,
            })
        })
        .collect();
    let tool_choice = match &req.tool_choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Named(n) => json!({"named": n}),
    };
    let response_format = match &req.response_format {
        ResponseFormat::Text => json!("text"),
        ResponseFormat::JsonObject => json!("json_object"),
        ResponseFormat::JsonSchema(s) => json!({"json_schema": s}),
        ResponseFormat::StructuralTag(t) => json!({"structural_tag": {
            "structures": t.structures.iter().map(|s| json!({"begin": s.begin, "schema": s.schema, "end": s.end})).collect::<Vec<_>>(),
            "triggers": t.triggers,
        }}),
    };
    let s = &req.sampling;
    json!({
        "messages": messages,
        "raw_prompt": req.raw_prompt,
        "prompt_tokens": req.prompt_tokens,
        "tools": req.tools,
        "tool_choice": tool_choice,
        "response_format": response_format,
        "sampling": {
            "speculative": s.speculative, "speculative_sampled": s.speculative_sampled,
            "temperature": s.temperature, "top_p": s.top_p, "top_k": s.top_k,
            "seed": if seeded { json!(s.seed) } else { Value::Null },
            "presence_penalty": s.presence_penalty, "frequency_penalty": s.frequency_penalty,
            "repetition_penalty": s.repetition_penalty, "min_p": s.min_p,
            "logprobs": s.logprobs, "logprobs_mode": format!("{:?}", s.logprobs_mode),
            "prompt_logprobs": s.prompt_logprobs,
        },
        "max_tokens": req.max_tokens,
        "min_tokens": req.min_tokens,
        "ignore_eos": req.ignore_eos,
        "stop": req.stop,
        "stop_token_ids": req.stop_token_ids,
        "include_stop_str_in_output": req.include_stop_str_in_output,
        "thinking": match req.thinking { Thinking::ModelDefault => "model_default", Thinking::Enabled => "enabled", Thinking::Disabled => "disabled" },
        // The compat inferlet read `high`, and no effort at all, as `xhigh`.
        "effort": match req.effort { None | Some(Effort::Xhigh | Effort::High) => "xhigh", Some(Effort::Medium) => "medium", Some(Effort::Low) => "low" },
        "stream": req.stream,
        "return_token_ids": req.return_token_ids,
        "choice": req.choice,
    })
}

/// The scenario served the way a driver serves it: parse, then per choice
/// the stream fed with the scripted events, then the end of the reply.
fn serve(scenario: &Scenario) -> Value {
    let raw = &scenario.raw;
    let input = raw["input"].to_string();
    let seeded = raw["seeded"].as_bool().unwrap_or(false);
    let shape = |message: String| -> ApiError {
        match raw["adapter"].as_str().unwrap() {
            "openai" => ApiError::openai(message, None),
            "anthropic" => ApiError::anthropic(message),
            _ => ApiError::gemini(400, "INVALID_ARGUMENT", message),
        }
    };
    let refused = |error: ApiError| {
        let err = json!({"status": error.status, "body": error.body}).to_string();
        json!({"frames": [], "result": {"err": err}, "requests": []})
    };
    let envelope = match Incoming::parse(&input) {
        Ok(envelope) => envelope,
        Err(why) => return refused(shape(why)),
    };
    let (protocol, req) = match parse_chat(&envelope) {
        Ok(parsed) => parsed,
        Err(error) => return refused(error),
    };
    let host = Host {
        short_id: raw["short_id"].as_str().unwrap().to_string(),
        created: envelope.time,
        model: raw["model"].as_str().unwrap().to_string(),
        prefix_tokens: raw["prefix_tokens"].as_u64().unwrap() as usize,
    };
    let streams = protocol.streams(&req);
    let mut frames: Vec<SseEvent> = Vec::new();
    let mut requests = Vec::new();
    let mut outcomes = Vec::new();
    for index in 0..req.options.n {
        let req = req.choice_request(index);
        requests.push(canonical(&req, seeded));
        let script = scenario.choice(index);
        let mut stream = ChatStream::new(&protocol, &req, &host);
        if streams {
            let prompt_tokens = raw["prompt_tokens"].as_u64().unwrap() as usize;
            frames.extend(sse_start(&mut stream, prompt_tokens));
            for event in script["events"].as_array().into_iter().flatten() {
                let (kind, v) = event.as_object().unwrap().iter().next().unwrap();
                let s = &mut stream;
                frames.extend(match kind.as_str() {
                    "text" => sse_content(s, v.as_str().unwrap()),
                    "reasoning" => sse_reasoning(s, v.as_str().unwrap()),
                    "reasoning_end" => sse_reasoning_end(s),
                    "tool_call" => sse_tool_call(s, &call(v)),
                    "logprobs" => {
                        sse_logprobs(s, &scenario.sampled(v));
                        Vec::new()
                    }
                    "prompt_logprobs" => sse_prompt_logprobs(s, &scenario.prompt_scored(v)),
                    "prompt_tokens" => {
                        sse_prompt_tokens(s, &ids(v));
                        Vec::new()
                    }
                    "tokens" => {
                        sse_tokens(s, &ids(v));
                        Vec::new()
                    }
                    other => panic!("event {other}"),
                });
            }
        }
        let outcome = scenario.outcome(&script["outcome"]);
        if streams {
            frames.extend(sse_finish(&mut stream, &outcome));
        }
        outcomes.push(outcome);
    }
    if streams {
        frames.extend(sse_done(&protocol, &req, &host, &outcomes));
    }
    let body = emit_json(&protocol, &req, &host, &outcomes);
    // The bodies' protocol came from the path; a scenario names the
    // adapter that answered it, which must be the same API.
    let adapter = match protocol {
        ChatProtocol::Anthropic => "anthropic",
        ChatProtocol::Gemini { .. } => "gemini",
        _ => "openai",
    };
    assert_eq!(adapter, raw["adapter"], "routed to another API");
    json!({
        "frames": frames.iter().map(SseEvent::to_string).collect::<Vec<_>>(),
        "result": {"ok": body},
        "requests": requests,
    })
}

/// Whether the number at `path` (the keys down to it, `[]` for an array) is
/// an `f32` in the wire types: a request's sampling knobs and a logprob, in
/// each shape a reply lists them.
fn is_f32(path: &[String]) -> bool {
    let path: Vec<&str> = path.iter().map(String::as_str).collect();
    match path.as_slice() {
        [
            ..,
            "sampling",
            "temperature" | "top_p" | "min_p" | "presence_penalty" | "frequency_penalty"
            | "repetition_penalty",
        ] => true,
        [.., "logprob"] | [.., "token_logprobs", "[]"] => true,
        // The legacy completions' maps from a token to its logprob.
        [.., "top_logprobs", "[]", _] => true,
        _ => false,
    }
}

/// JSON `text` with its `f32`s respelled and every other byte kept. An `f32`
/// in a `Value` is written widened to an `f64` (`0.8999999761581421`), or as
/// itself (`0.9`) where another crate of the build turns on serde_json's
/// `arbitrary_precision`.
fn respelled(text: &str) -> String {
    let mut out = String::new();
    let mut path: Vec<String> = Vec::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let len = match c {
            '"' => {
                let mut escaped = false;
                let close = rest[1..].find(|c| {
                    let closes = c == '"' && !escaped;
                    escaped = c == '\\' && !escaped;
                    closes
                });
                close.map_or(rest.len(), |at| at + 2)
            }
            '-' | '0'..='9' => rest
                .find(|c: char| !matches!(c, '-' | '+' | '.' | 'e' | 'E' | '0'..='9'))
                .unwrap_or(rest.len()),
            _ => c.len_utf8(),
        };
        let (token, after) = rest.split_at(len);
        rest = after;
        match c {
            '{' => path.push(String::new()),
            '[' => path.push("[]".into()),
            '}' | ']' => {
                path.pop();
            }
            '"' if rest.starts_with(':') => {
                if let Some(key) = path.last_mut() {
                    *key = token.trim_matches('"').to_string();
                }
            }
            '-' | '0'..='9' if is_f32(&path) => {
                out.push_str(&format!("{:?}", token.parse::<f32>().unwrap()));
                continue;
            }
            _ => {}
        }
        out.push_str(token);
    }
    out
}

/// What is compared of a scenario's `key`: its text (each frame's, the
/// body's, the requests'), [`respelled`].
fn comparable(key: &str, v: &Value) -> Value {
    let text = |v: &Value| match v {
        Value::String(s) => json!(respelled(s)),
        other => other.clone(),
    };
    match (key, v) {
        ("requests", v) => json!(respelled(&v.to_string())),
        (_, Value::Array(frames)) => frames.iter().map(text).collect(),
        (_, Value::Object(result)) => {
            Value::Object(result.iter().map(|(k, v)| (k.clone(), text(v))).collect())
        }
        (_, other) => other.clone(),
    }
}

#[test]
fn only_an_f32_may_be_spelled_two_ways() {
    let same = |a: &str, b: &str| respelled(a) == respelled(b);
    for (a, b) in [
        (
            r#"[{"sampling":{"top_p":0.8999999761581421,"top_k":4}}]"#,
            r#"[{"sampling":{"top_p":0.9,"top_k":4}}]"#,
        ),
        (
            r#"{"token":"!","logprob":-0.10000000149011612,"bytes":[33]}"#,
            r#"{"token":"!","logprob":-0.1,"bytes":[33]}"#,
        ),
        (
            r#"{"token_logprobs":[null,-0.10000000149011612],"top_logprobs":[null,{"é\"":-0.10000000149011612}]}"#,
            r#"{"token_logprobs":[null,-0.1],"top_logprobs":[null,{"é\"":-0.1}]}"#,
        ),
    ] {
        assert!(same(a, b), "{a}\n{b}");
    }
    for (a, b) in [
        // Another f32.
        (r#"{"logprob":-0.1}"#, r#"{"logprob":-0.10000002}"#),
        (r#"{"logprob":-0.1}"#, r#"{"logprob":null}"#),
        // Not an f32: a number, however near, and a string that spells one.
        (r#"{"created":1758400000}"#, r#"{"created":1758400001}"#),
        (r#"{"created":1.0}"#, r#"{"created":1}"#),
        (r#"{"rank":1}"#, r#"{"rank":2}"#),
        (r#"{"token_ids":[9]}"#, r#"{"token_ids":[10]}"#),
        (
            r#"{"top_logprobs":[{"token":"a","logprob":-1.0,"bytes":[97]}]}"#,
            r#"{"top_logprobs":[{"token":"a","logprob":-1.0,"bytes":[98]}]}"#,
        ),
        (
            r#"{"text":"\"logprob\":0.8999999761581421"}"#,
            r#"{"text":"\"logprob\":0.9"}"#,
        ),
        // Spacing and order.
        (r#"{"a":1,"b":2}"#, r#"{"b":2,"a":1}"#),
        (r#"{"a":1}"#, r#"{"a": 1}"#),
    ] {
        assert!(!same(a, b), "{a}\n{b}");
    }
}

#[test]
fn every_reply_is_the_compat_inferlets_byte_for_byte() {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(golden_dir())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_string_lossy().ends_with(".scenario.json"))
        .collect();
    paths.sort();
    assert!(paths.len() >= 80, "only {} scenarios", paths.len());
    let mut failures = Vec::new();
    for path in &paths {
        let raw: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let expected_path = path
            .to_string_lossy()
            .replace(".scenario.json", ".expected.json");
        let expected: Value =
            serde_json::from_str(&std::fs::read_to_string(&expected_path).unwrap()).unwrap();
        let got = serve(&Scenario { raw });
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        for key in ["frames", "result", "requests"] {
            if comparable(key, &got[key]) != comparable(key, &expected[key]) {
                failures.push(format!(
                    "{name}: {key} differs\n  want {}\n  got  {}",
                    expected[key], got[key]
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
