//! How an HTTP request reaches the program.
//!
//! The gateway launches a driver with this JSON as its input:
//!
//! ```json
//! {"method": "POST", "path": "/v1/chat/completions", "query": {"alt": "sse"},
//!  "headers": {"content-type": "application/json"}, "body": {…},
//!  "time": 1758400000, "driver_args": {"thinking": true}}
//! ```
//!
//! `path` and `query` are there for the APIs that put meaning in them (Gemini
//! chooses streaming by path); `time` is the request's wall-clock arrival in
//! unix seconds, because the guest has no wall clock of its own;
//! `driver_args` is the `[model] driver_args` table, opaque here. Its HTTP
//! routes add `"continuable": true`, and `continuation` when they continue a
//! turn whose worker was lost; a `continuation` without `continuable`, or one
//! that does not read, is refused. An input without a `body` key is taken to
//! be the body itself, so `pie run` with a hand-written request works too.
//!
//! Parsing is all this does: acting on `continuable` and `continuation` is
//! the driver's.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::error::ApiError;

#[derive(Clone, Debug, PartialEq)]
pub struct Envelope {
    /// `POST` when the input names none.
    pub method: String,
    pub path: String,
    pub query: BTreeMap<String, String>,
    /// Header names lowercased.
    pub headers: BTreeMap<String, String>,
    pub body: Value,
    /// Unix seconds at the gateway, or 0 when the program was not launched
    /// through it.
    pub time: u64,
    /// The `[model] driver_args` table, `{}` when there is none.
    pub driver_args: Value,
    /// The gateway keeps the frames' continuation marks for this request.
    pub continuable: bool,
    /// The turn this request continues, when its worker was lost.
    pub continuation: Option<Continuation>,
}

/// A turn the gateway asks to continue: the id it was answered under, the
/// tokens already generated, and how many frames the client already has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Continuation {
    pub id: String,
    pub tokens: Vec<u32>,
    pub frames: usize,
}

impl Continuation {
    #[must_use]
    pub fn of(value: &Value) -> Option<Self> {
        Some(Self {
            id: value.get("id")?.as_str()?.to_string(),
            tokens: value
                .get("tokens")?
                .as_array()?
                .iter()
                .map(|token| token.as_u64().and_then(|t| u32::try_from(t).ok()))
                .collect::<Option<_>>()?,
            frames: usize::try_from(value.get("frames")?.as_u64()?).ok()?,
        })
    }
}

/// A JSON object's values as strings: a string as itself, anything else as
/// its JSON.
fn strings(value: Option<&Value>) -> BTreeMap<String, String> {
    value
        .and_then(Value::as_object)
        .map(|q| {
            q.iter()
                .map(|(k, v)| {
                    let v = match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    (k.clone(), v)
                })
                .collect()
        })
        .unwrap_or_default()
}

impl Envelope {
    /// The path the host launches a driver with once at start, its body
    /// empty, before it serves a request.
    pub const CHECK: &'static str = "/driver/check";

    /// The answer to the host's start check, where this is one: `read` given
    /// the `driver_args` reads them as a request would, and refuses what a
    /// request would be refused for. `{"ok": true}`, or `{"refused": why}`,
    /// which stops the start. `None` for any other input, `read` not called.
    pub fn checked(&self, read: impl FnOnce(&Value) -> Result<(), String>) -> Option<String> {
        (self.path == Self::CHECK).then(|| {
            match read(&self.driver_args) {
                Ok(()) => json!({"ok": true}),
                Err(why) => json!({"refused": why}),
            }
            .to_string()
        })
    }

    /// Whether the request asks for `path`, the one API a driver serves: a
    /// 404 for one that came by another route. The API routes all launch the
    /// model's driver, and their bodies read alike (a completion's `prompt`
    /// is a picture's too). An input that names no path is `path`'s.
    ///
    /// Every API path is a `POST`: one asked by another method is a 405.
    pub fn asks_for(&self, path: &str) -> Result<(), ApiError> {
        match self.path.trim_end_matches('/') {
            "" => Ok(()),
            asked if asked == path && self.is_post() => Ok(()),
            asked if asked == path => Err(ApiError::new(
                405,
                json!({"error": {"message": format!("`{path}` takes POST, not {}", self.method), "type": "invalid_request_error", "param": null, "code": null}}),
            )),
            asked => Err(ApiError::new(
                404,
                json!({"error": {"message": format!("this model serves `{path}`, not `{asked}`"), "type": "invalid_request_error", "param": null, "code": null}}),
            )),
        }
    }

    /// Whether the request is a `POST`, as every API request a driver
    /// serves is; an input that names no method is one.
    #[must_use]
    pub fn is_post(&self) -> bool {
        self.method.eq_ignore_ascii_case("POST")
    }

    pub fn parse(input: &str) -> Result<Self, String> {
        let value: Value =
            serde_json::from_str(input).map_err(|e| format!("input is not JSON: {e}"))?;
        let Value::Object(mut object) = value else {
            return Err("input is not a JSON object".into());
        };
        let Some(body) = object.remove("body") else {
            return Ok(Self {
                method: "POST".into(),
                path: String::new(),
                query: BTreeMap::new(),
                headers: BTreeMap::new(),
                body: Value::Object(object),
                time: 0,
                driver_args: Value::Object(serde_json::Map::new()),
                continuable: false,
                continuation: None,
            });
        };
        let method = object
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or("POST")
            .to_string();
        let path = object
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let query = strings(object.get("query"));
        let headers = strings(object.get("headers"))
            .into_iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), v))
            .collect();
        let time = object.get("time").and_then(Value::as_u64).unwrap_or(0);
        let driver_args = match object.remove("driver_args") {
            None | Some(Value::Null) => Value::Object(serde_json::Map::new()),
            Some(args) => args,
        };
        let continuable = object.get("continuable").and_then(Value::as_bool) == Some(true);
        let continuation = match object.get("continuation") {
            None => None,
            Some(_) if !continuable => {
                return Err("`continuation` is the gateway's, on a continuable input".into());
            }
            Some(value) => Some(
                Continuation::of(value)
                    .ok_or("`continuation` does not read: an id, tokens and frames")?,
            ),
        };
        Ok(Self {
            method,
            path,
            query,
            headers,
            body,
            time,
            driver_args,
            continuable,
            continuation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What every chat driver reads its request by.
    #[test]
    fn a_chat_driver_refuses_the_apis_it_does_not_serve() {
        for path in ["/v1/embeddings", "/v1/images/generations"] {
            let body = json!({"input": "x", "prompt": "x", "messages": []});
            let asked = Envelope::parse(&json!({"path": path, "body": body}).to_string()).unwrap();
            let why = crate::parse_chat(&asked).expect_err("refused");
            assert_eq!(why.status, 404);
            assert!(why.body.to_string().contains(path), "{}", why.body);
        }
    }

    #[test]
    fn the_start_check_reads_the_args_and_any_other_input_passes_by() {
        let check = |args: Value| {
            let input = json!({"path": Envelope::CHECK, "body": {}, "driver_args": args});
            Envelope::parse(&input.to_string()).unwrap()
        };
        let format = |args: &Value| match args.get("format") {
            Some(_) => Ok(()),
            None => Err("it needs `driver_args.format`".to_string()),
        };
        assert_eq!(
            check(json!({"format": "a"})).checked(format),
            Some(json!({"ok": true}).to_string())
        );
        assert_eq!(
            check(json!({})).checked(format),
            Some(json!({"refused": "it needs `driver_args.format`"}).to_string())
        );
        // A request: not read, so not refused.
        let request =
            Envelope::parse(&json!({"path": "/v1/chat/completions", "body": {}}).to_string());
        let mut read = false;
        let answer = request.unwrap().checked(|_| {
            read = true;
            Err("no".into())
        });
        assert_eq!((answer, read), (None, false));
    }

    #[test]
    fn a_request_for_another_api_is_a_404() {
        let to = |path: &str| Envelope::parse(&json!({"path": path, "body": {}}).to_string());
        let images = "/v1/images/generations";
        assert!(to(images).unwrap().asks_for(images).is_ok());
        assert!(
            to("/v1/images/generations/")
                .unwrap()
                .asks_for(images)
                .is_ok()
        );
        // A body handed to the driver by itself.
        assert!(
            Envelope::parse(r#"{"prompt":"x"}"#)
                .unwrap()
                .asks_for(images)
                .is_ok()
        );
        let why = to("/v1/completions").unwrap().asks_for(images).unwrap_err();
        assert_eq!(why.status, 404);
        assert!(why.body.to_string().contains(images), "{}", why.body);
    }

    #[test]
    fn an_api_path_asked_by_another_method_is_a_405() {
        let asked = |method: &str, path: &str| {
            Envelope::parse(&json!({"method": method, "path": path, "body": {}}).to_string())
                .unwrap()
        };
        let embeddings = "/v1/embeddings";
        assert!(asked("POST", embeddings).asks_for(embeddings).is_ok());
        assert!(asked("post", embeddings).asks_for(embeddings).is_ok());
        let why = asked("GET", embeddings).asks_for(embeddings).unwrap_err();
        assert_eq!(why.status, 405);
        // Another path is still the 404, whatever its method.
        let why = asked("GET", "/v1/rerank").asks_for(embeddings).unwrap_err();
        assert_eq!(why.status, 404);
        for (path, shape) in [
            ("/v1/chat/completions", "/error/type"),
            ("/v1/messages", "/type"),
            ("/v1beta/models/m:generateContent", "/error/status"),
        ] {
            let why = crate::ChatProtocol::of(&asked("GET", path)).unwrap_err();
            assert_eq!(why.status, 405, "{path}");
            assert!(why.body.pointer(shape).is_some(), "{path}: {}", why.body);
            assert!(
                crate::ChatProtocol::of(&asked("POST", path)).is_ok(),
                "{path}"
            );
        }
        let gemini = crate::ChatProtocol::of(&asked("GET", "/v1beta/models/m:generateContent"));
        assert_eq!(gemini.unwrap_err().body["error"]["code"], 405);
        // An unknown path is the driver's 404 before its method is read.
        let why = crate::ChatProtocol::of(&asked("GET", "/v1/rerank")).unwrap_err();
        assert_eq!(why.status, 404);
    }

    #[test]
    fn envelope_every_case() {
        let e = Envelope::parse(
            r#"{"path":"/v1/x","query":{"alt":"sse","n":2},"body":{"a":1},"time":7}"#,
        )
        .unwrap();
        assert_eq!(e.path, "/v1/x");
        assert_eq!(e.query.get("alt").map(String::as_str), Some("sse"));
        assert_eq!(e.query.get("n").map(String::as_str), Some("2"));
        assert_eq!(e.body, json!({"a": 1}));
        assert_eq!(e.time, 7);

        let bare = Envelope::parse(r#"{"messages":[]}"#).unwrap();
        assert_eq!(bare.path, "");
        assert_eq!(bare.body, json!({"messages": []}));
        assert_eq!(bare.time, 0);

        assert!(
            Envelope::parse(r#"{"body":{},"continuation":{"id":"x","tokens":[],"frames":0}}"#)
                .is_err(),
            "a continuation on an input the gateway did not mark"
        );
        assert!(
            Envelope::parse(r#"{"body":{},"continuable":true,"continuation":{"id":"x"}}"#).is_err(),
            "a continuation that does not read"
        );
        assert!(
            Envelope::parse(
                r#"{"body":{},"continuable":true,"continuation":{"id":"x","tokens":[1],"frames":1}}"#
            )
            .is_ok()
        );
        assert!(Envelope::parse("[]").is_err());
        assert!(Envelope::parse("nope").is_err());
    }

    #[test]
    fn the_new_fields_read_and_default() {
        let e = Envelope::parse(
            r#"{"method":"GET","path":"/v1/models","headers":{"Content-Type":"application/json"},
                "body":null,"driver_args":{"thinking":true},"continuable":true,
                "continuation":{"id":"1a2b","tokens":[5,6],"frames":3}}"#,
        )
        .unwrap();
        assert_eq!(e.method, "GET");
        assert_eq!(
            e.headers.get("content-type").map(String::as_str),
            Some("application/json")
        );
        assert_eq!(e.driver_args, json!({"thinking": true}));
        assert!(e.continuable);
        assert_eq!(
            e.continuation,
            Some(Continuation {
                id: "1a2b".into(),
                tokens: vec![5, 6],
                frames: 3
            })
        );

        let plain = Envelope::parse(r#"{"path":"/v1/x","body":{}}"#).unwrap();
        assert_eq!(plain.method, "POST");
        assert!(plain.headers.is_empty());
        assert_eq!(plain.driver_args, json!({}));
        assert!(!plain.continuable);
        assert_eq!(plain.continuation, None);
    }

    #[test]
    fn a_continuation_reads_back_as_the_id_the_tokens_and_the_frames_sent() {
        assert_eq!(
            Continuation::of(&json!({"id": "1a2b", "tokens": [5, 6, 7], "frames": 3})),
            Some(Continuation {
                id: "1a2b".into(),
                tokens: vec![5, 6, 7],
                frames: 3,
            })
        );
        assert_eq!(Continuation::of(&json!({"id": "1a2b"})), None);
        assert_eq!(
            Continuation::of(&json!({"id": "1a2b", "tokens": [-1], "frames": 1})),
            None
        );
    }
}
