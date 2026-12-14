//! Golden harness (scratch only, never committed): the compat code with its
//! host boundary replaced by a scripted scenario. `run` replays the
//! scenario's events and returns its outcome; frames the program sends are
//! captured; the model's name, a token's text, the prefix and the short id
//! come from the scenario.

use std::cell::RefCell;

use serde_json::{Value, json};

use crate::demux::Event;
use crate::generate::Logprob;
use crate::request::{Request, ResponseFormat, Role, Thinking, ToolCall, ToolChoice, Effort};
use crate::run::{Finish, Outcome};

thread_local! {
    static SCENARIO: RefCell<Value> = RefCell::new(Value::Null);
    static FRAMES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static REQUESTS: RefCell<Vec<Value>> = const { RefCell::new(Vec::new()) };
}

pub fn load(scenario: Value) {
    SCENARIO.set(scenario);
    FRAMES.set(Vec::new());
    REQUESTS.set(Vec::new());
}

pub fn frames() -> Vec<String> {
    FRAMES.with_borrow(Clone::clone)
}

pub fn requests() -> Vec<Value> {
    REQUESTS.with_borrow(Clone::clone)
}

pub fn capture(frame: String) {
    FRAMES.with_borrow_mut(|f| f.push(frame));
}

fn get(key: &str) -> Value {
    SCENARIO.with_borrow(|s| s.get(key).cloned().unwrap_or(Value::Null))
}

pub fn short_id() -> String {
    get("short_id").as_str().unwrap().to_string()
}

pub fn model_name() -> String {
    get("model").as_str().unwrap().to_string()
}

pub fn decode(token: u32) -> String {
    get("decode")
        .get(token.to_string())
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

pub fn prefix_len() -> usize {
    get("prefix_tokens").as_u64().unwrap_or(0) as usize
}

pub fn prompt_len() -> usize {
    get("prompt_tokens").as_u64().unwrap_or(0) as usize
}

fn logprob(v: &Value) -> Logprob {
    Logprob {
        logprob: v["logprob"].as_f64().unwrap() as f32,
        rank: v["rank"].as_u64().map(|r| r as u32),
        top: v["top"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap() as f32))
                    .collect()
            })
            .unwrap_or_default(),
    }
}

fn sampled(v: &Value) -> Vec<(u32, Logprob)> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|lp| (lp["token"].as_u64().unwrap() as u32, logprob(lp)))
        .collect()
}

fn prompt_scored(v: &Value) -> Vec<(u32, Option<Logprob>)> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|p| {
            (
                p[0].as_u64().unwrap() as u32,
                if p[1].is_null() { None } else { Some(logprob(&p[1])) },
            )
        })
        .collect()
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

fn opt_str(v: &Value) -> Option<String> {
    v.as_str().map(str::to_string)
}

fn usize_of(v: &Value) -> usize {
    v.as_u64().unwrap_or(0) as usize
}

fn outcome(v: &Value) -> Outcome {
    Outcome {
        finish: match v["finish"].as_str().unwrap() {
            "stop" => Finish::Stop,
            "stop_sequence" => Finish::StopSequence,
            "length" => Finish::Length,
            "tool_calls" => Finish::ToolCalls,
            "abort" => Finish::Abort,
            other => panic!("finish {other}"),
        },
        stop_sequence: opt_str(&v["stop_sequence"]),
        stop_reason: opt_str(&v["stop_reason"]),
        stop_token: v["stop_token"].as_u64().map(|t| t as u32),
        prompt_tokens: usize_of(&v["prompt_tokens"]),
        cached_tokens: usize_of(&v["cached_tokens"]),
        completion_tokens: usize_of(&v["completion_tokens"]),
        content: v["content"].as_str().unwrap_or("").to_string(),
        reasoning: v["reasoning"].as_str().unwrap_or("").to_string(),
        tool_calls: v["tool_calls"].as_array().into_iter().flatten().map(call).collect(),
        logprobs: sampled(&v["logprobs"]),
        prompt_logprobs: prompt_scored(&v["prompt_logprobs"]),
        prompt_token_ids: ids(&v["prompt_token_ids"]),
        token_ids: ids(&v["token_ids"]),
    }
}

/// The scripted generation of `req`'s choice.
pub async fn run(req: &Request, mut sink: impl FnMut(Event)) -> Result<Outcome, String> {
    REQUESTS.with_borrow_mut(|r| r.push(canonical(req)));
    let choices = get("choices");
    let choices = choices.as_array().unwrap();
    let choice = &choices[(req.choice as usize).min(choices.len() - 1)];
    for event in choice["events"].as_array().into_iter().flatten() {
        let (kind, v) = event.as_object().unwrap().iter().next().unwrap();
        sink(match kind.as_str() {
            "text" => Event::Text(v.as_str().unwrap().to_string()),
            "reasoning" => Event::Reasoning(v.as_str().unwrap().to_string()),
            "reasoning_end" => Event::ReasoningEnd,
            "tool_call" => Event::ToolCall(call(v)),
            "logprobs" => Event::Logprobs(sampled(v)),
            "prompt_logprobs" => Event::PromptLogprobs(prompt_scored(v)),
            "prompt_tokens" => Event::PromptTokens(ids(v)),
            "tokens" => Event::Tokens(ids(v)),
            other => panic!("event {other}"),
        });
    }
    Ok(outcome(&choice["outcome"]))
}

/// The request as plain JSON, the same shape the wire crate's golden test
/// writes its `ChatRequest` in. A seed only where the request named one.
pub fn canonical(req: &Request) -> Value {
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
    let mode = format!("{:?}", s.logprobs_mode);
    let seeded = get("seeded").as_bool().unwrap_or(false);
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
            "logprobs": s.logprobs, "logprobs_mode": mode, "prompt_logprobs": s.prompt_logprobs,
        },
        "max_tokens": req.max_tokens,
        "min_tokens": req.min_tokens,
        "ignore_eos": req.ignore_eos,
        "stop": req.stop,
        "stop_token_ids": req.stop_token_ids,
        "include_stop_str_in_output": req.include_stop_str_in_output,
        "thinking": match req.thinking { Thinking::ModelDefault => "model_default", Thinking::Enabled => "enabled", Thinking::Disabled => "disabled" },
        "effort": match req.effort { Effort::Xhigh => "xhigh", Effort::Medium => "medium", Effort::Low => "low" },
        "stream": req.stream,
        "return_token_ids": req.return_token_ids,
        "choice": req.choice,
    })
}

/// Polls `future` to its end: the scripted generation never waits.
pub fn block_on<F: std::future::Future>(future: F) -> F::Output {
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    loop {
        if let std::task::Poll::Ready(out) = future.as_mut().poll(&mut cx) {
            return out;
        }
    }
}

/// Every scenario of `adapter` in `dir`: run through `main`, its golden
/// written beside it as `<name>.expected.json`.
pub fn goldens<F: std::future::Future<Output = Result<String, String>>>(
    adapter: &str,
    main: impl Fn(String) -> F,
) {
    let dir = std::env::var("GOLDEN_DIR").expect("GOLDEN_DIR");
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_string_lossy().ends_with(".scenario.json"))
        .collect();
    names.sort();
    for path in names {
        let scenario: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        if scenario["adapter"] != adapter {
            continue;
        }
        load(scenario.clone());
        let input = scenario["input"].to_string();
        let result = block_on(main(input));
        let expected = json!({
            "frames": frames(),
            "result": match result { Ok(body) => json!({"ok": body}), Err(e) => json!({"err": e}) },
            "requests": requests(),
        });
        let out = path.to_string_lossy().replace(".scenario.json", ".expected.json");
        std::fs::write(&out, serde_json::to_string_pretty(&expected).unwrap() + "\n").unwrap();
        eprintln!("golden: {out}");
    }
}
