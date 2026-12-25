//! An answer read whole before any of it goes out (a task's boxes, a
//! detection's) answers a request that streams as the protocol streams a
//! generation: its start, its text in one delta, its finish and the reply's
//! end. A client that asked for a stream reads the text an unstreamed one
//! reads in its body.

use compat::turn::whole_frames;
use compat::{ChatProtocol, ChatRequest, Finish, Finished, Host, Incoming, emit_json, parse_chat};
use serde_json::{Value, json};

const TEXT: &str = r#"{"bboxes":[[1.5,2.0,30.25,40.0]],"labels":["cat"]}"#;

fn read(path: &str, query: Value, body: Value) -> (ChatProtocol, ChatRequest) {
    let envelope = json!({"method": "POST", "path": path, "query": query, "body": body});
    parse_chat(&Incoming::parse(&envelope.to_string()).unwrap()).unwrap()
}

fn host() -> Host {
    Host {
        short_id: "abc".into(),
        created: 0,
        model: "m".into(),
        prefix_tokens: 0,
    }
}

fn outcome() -> Finished {
    let mut done = Finished::new(Finish::Stop, TEXT);
    done.prompt_tokens = 7;
    done.completion_tokens = 3;
    done
}

/// The text a stream's frames carry: each that `delta` finds, in order.
fn streamed(
    protocol: &ChatProtocol,
    req: &ChatRequest,
    delta: impl Fn(&Value) -> Option<String>,
) -> String {
    let frames = whole_frames(protocol, req, &host(), &[outcome()]);
    assert!(!frames.is_empty(), "a stream of no frames");
    frames.iter().filter_map(|f| delta(&f.data)).collect()
}

fn body(protocol: &ChatProtocol, req: &ChatRequest) -> Value {
    serde_json::from_str(&emit_json(protocol, req, &host(), &[outcome()])).unwrap()
}

fn text(v: &Value, at: &str) -> Option<String> {
    v.pointer(at).and_then(Value::as_str).map(str::to_string)
}

#[test]
fn an_answer_read_whole_streams_what_it_answers_unstreamed() {
    let user = json!([{"role": "user", "content": "Go"}]);

    let chat = |stream| {
        read(
            "/v1/chat/completions",
            json!({}),
            json!({"model": "m", "messages": user, "stream": stream}),
        )
    };
    let (p, req) = chat(false);
    assert_eq!(
        text(&body(&p, &req), "/choices/0/message/content").as_deref(),
        Some(TEXT)
    );
    let (p, req) = chat(true);
    assert_eq!(
        streamed(&p, &req, |d| text(d, "/choices/0/delta/content")),
        TEXT
    );
    let finished = whole_frames(&p, &req, &host(), &[outcome()]);
    assert!(
        (finished.iter())
            .any(|f| f.data.pointer("/choices/0/finish_reason") == Some(&json!("stop"))),
        "{finished:?}"
    );

    let messages = |stream| {
        read(
            "/v1/messages",
            json!({}),
            json!({"model": "m", "max_tokens": 8, "messages": user, "stream": stream}),
        )
    };
    let (p, req) = messages(false);
    assert_eq!(
        text(&body(&p, &req), "/content/0/text").as_deref(),
        Some(TEXT)
    );
    let (p, req) = messages(true);
    assert_eq!(streamed(&p, &req, |d| text(d, "/delta/text")), TEXT);

    let responses = |stream| {
        read(
            "/v1/responses",
            json!({}),
            json!({"model": "m", "input": "Go", "stream": stream}),
        )
    };
    let (p, req) = responses(false);
    assert_eq!(
        text(&body(&p, &req), "/output/0/content/0/text").as_deref(),
        Some(TEXT)
    );
    let (p, req) = responses(true);
    let deltas = |d: &Value| {
        (d["type"] == "response.output_text.delta")
            .then(|| text(d, "/delta"))
            .flatten()
    };
    assert_eq!(streamed(&p, &req, deltas), TEXT);

    let contents = json!([{"role": "user", "parts": [{"text": "Go"}]}]);
    let (p, req) = read(
        "/v1beta/models/m:generateContent",
        json!({}),
        json!({"contents": contents}),
    );
    let at = "/candidates/0/content/parts/0/text";
    assert_eq!(text(&body(&p, &req), at).as_deref(), Some(TEXT));
    let (p, req) = read(
        "/v1beta/models/m:streamGenerateContent",
        json!({"alt": "sse"}),
        json!({"contents": contents}),
    );
    assert_eq!(streamed(&p, &req, |d| text(d, at)), TEXT);
}
