//! How an HTTP request reaches a driver: the route's request
//! ([`inferlet::Request`]) read once into plain values, its body as JSON.
//!
//! `path` and `query` are there for the APIs that put meaning in them (Gemini
//! chooses streaming by path); `time` is the request's arrival in unix
//! seconds, which a reply states as its `created`.
//!
//! [`Incoming::parse`] reads one written out as JSON (`{"method", "path",
//! "query", "headers", "body", "time"}`, or the body alone), as the tests
//! and a hand-written request state it.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::error::ApiError;

#[derive(Clone, Debug, PartialEq)]
pub struct Incoming {
    /// `POST` when the input names none.
    pub method: String,
    pub path: String,
    pub query: BTreeMap<String, String>,
    /// Header names lowercased.
    pub headers: BTreeMap<String, String>,
    pub body: Value,
    /// Unix seconds the request arrived, or 0 where a written-out request
    /// states none.
    pub time: u64,
}

/// Unix seconds now, by the wall clock.
#[must_use]
pub fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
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

impl Incoming {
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

    /// A route's request: its body read as JSON (an empty body as `{}`),
    /// arriving now.
    ///
    /// # Errors
    /// The body is not JSON: a 400 in OpenAI's shape.
    pub fn of(req: &inferlet::Request) -> Result<Self, ApiError> {
        let bytes = req.bytes();
        let body = if bytes.iter().all(u8::is_ascii_whitespace) {
            Value::Object(serde_json::Map::new())
        } else {
            serde_json::from_slice(&bytes)
                .map_err(|e| ApiError::openai(format!("the request body is not JSON: {e}"), None))?
        };
        use inferlet::serve::Method;
        let method = match req.method {
            Method::Get => "GET",
            Method::Head => "HEAD",
            Method::Post => "POST",
            Method::Put => "PUT",
            Method::Delete => "DELETE",
            Method::Patch => "PATCH",
            Method::Options => "OPTIONS",
        }
        .to_string();
        // Each name the query states, its value decoded.
        let query = req
            .query
            .split('&')
            .filter_map(|pair| {
                let name = pair.split_once('=').map_or(pair, |(k, _)| k);
                let value = req.query_param(name)?;
                Some((name.to_string(), value))
            })
            .collect();
        let headers = req
            .headers
            .iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), v.clone()))
            .collect();
        Ok(Self {
            method,
            path: req.path.clone(),
            query,
            headers,
            body,
            time: now(),
        })
    }

    /// A request written out as JSON.
    ///
    /// # Errors
    /// `input` is not a JSON object.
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
        Ok(Self {
            method,
            path,
            query,
            headers,
            body,
            time,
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
            let asked = Incoming::parse(&json!({"path": path, "body": body}).to_string()).unwrap();
            let why = crate::parse_chat(&asked).expect_err("refused");
            assert_eq!(why.status, 404);
            assert!(why.body.to_string().contains(path), "{}", why.body);
        }
    }


    #[test]
    fn a_request_for_another_api_is_a_404() {
        let to = |path: &str| Incoming::parse(&json!({"path": path, "body": {}}).to_string());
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
            Incoming::parse(r#"{"prompt":"x"}"#)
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
            Incoming::parse(&json!({"method": method, "path": path, "body": {}}).to_string())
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
    fn incoming_every_case() {
        let e = Incoming::parse(
            r#"{"path":"/v1/x","query":{"alt":"sse","n":2},"body":{"a":1},"time":7}"#,
        )
        .unwrap();
        assert_eq!(e.path, "/v1/x");
        assert_eq!(e.query.get("alt").map(String::as_str), Some("sse"));
        assert_eq!(e.query.get("n").map(String::as_str), Some("2"));
        assert_eq!(e.body, json!({"a": 1}));
        assert_eq!(e.time, 7);

        let bare = Incoming::parse(r#"{"messages":[]}"#).unwrap();
        assert_eq!(bare.path, "");
        assert_eq!(bare.body, json!({"messages": []}));
        assert_eq!(bare.time, 0);

        assert!(Incoming::parse("[]").is_err());
        assert!(Incoming::parse("nope").is_err());
    }

    #[test]
    fn the_new_fields_read_and_default() {
        let e = Incoming::parse(
            r#"{"method":"GET","path":"/v1/models","headers":{"Content-Type":"application/json"},
                "body":null}"#,
        )
        .unwrap();
        assert_eq!(e.method, "GET");
        assert_eq!(
            e.headers.get("content-type").map(String::as_str),
            Some("application/json")
        );

        let plain = Incoming::parse(r#"{"path":"/v1/x","body":{}}"#).unwrap();
        assert_eq!(plain.method, "POST");
        assert!(plain.headers.is_empty());
    }

}
