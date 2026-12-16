//! An API error: an HTTP status and the body each protocol shapes the way
//! its API's clients expect.
//!
//! Deep in a turn a failure is a string. One that parses as
//! `{"status": <u16>, "body": <json>}` ([`emit_error`]) is answered with
//! exactly that status and body ([`refusal`]); anything else is a server
//! error with the string as its message.

use serde_json::{Value, json};

#[derive(Clone, Debug, PartialEq)]
pub struct ApiError {
    pub status: u16,
    pub body: Value,
}

impl ApiError {
    pub fn new(status: u16, body: Value) -> Self {
        Self { status, body }
    }

    /// A 400 in OpenAI's error shape, blaming `param` when one is to blame.
    pub fn openai(message: impl Into<String>, param: Option<&str>) -> Self {
        Self::new(
            400,
            json!({"error": {"message": message.into(), "type": "invalid_request_error", "param": param, "code": null}}),
        )
    }

    /// A server-side failure in OpenAI's error shape: a 503 where a pool
    /// had no room for the request just now (every capacity refusal reads
    /// `<resource> exhausted:`: engine `Error::Exhausted` on `chunks`, the
    /// kv pool, a region's local memory; memory pressure, worth a retry),
    /// else a 500.
    pub fn openai_server(message: impl Into<String>) -> Self {
        let message = message.into();
        let (status, kind) = if message.contains(" exhausted: ") {
            (503, "overloaded_error")
        } else {
            (500, "server_error")
        };
        Self::new(
            status,
            json!({"error": {"message": message, "type": kind, "param": null, "code": null}}),
        )
    }

    /// A 400 in Anthropic's error shape.
    pub fn anthropic(message: impl Into<String>) -> Self {
        Self::new(
            400,
            json!({"type": "error", "error": {"type": "invalid_request_error", "message": message.into()}}),
        )
    }

    /// An error in Gemini's shape: its HTTP `code` and status name.
    pub fn gemini(code: u16, status: &str, message: impl Into<String>) -> Self {
        Self::new(
            code,
            json!({"error": {"code": code, "message": message.into(), "status": status}}),
        )
    }
}

impl From<ApiError> for String {
    fn from(error: ApiError) -> String {
        emit_error(error)
    }
}

impl From<ApiError> for inferlet::Response {
    fn from(error: ApiError) -> inferlet::Response {
        inferlet::Response::json(error.status, &error.body)
    }
}

/// The response a failure answers: an [`emit_error`] string's status and
/// body, or any other string as a server error in OpenAI's shape.
#[must_use]
pub fn refusal(why: String) -> inferlet::Response {
    match serde_json::from_str::<Value>(&why) {
        Ok(v) if is_emitted(&why) => {
            let status = v["status"]
                .as_u64()
                .and_then(|s| u16::try_from(s).ok())
                .unwrap_or(500);
            inferlet::Response::json(status, &v["body"])
        }
        _ => ApiError::openai_server(why).into(),
    }
}

/// A whole JSON reply, 200.
#[must_use]
pub fn reply(body: &str) -> inferlet::Response {
    inferlet::Response::bytes(
        200,
        &[("content-type".to_string(), "application/json".to_string())],
        body.as_bytes(),
    )
}

/// Whether `text` is already an [`emit_error`] string, which a driver
/// passes through rather than wrapping as a server error.
#[must_use]
pub fn is_emitted(text: &str) -> bool {
    serde_json::from_str::<Value>(text)
        .is_ok_and(|v| v.get("status").and_then(Value::as_u64).is_some() && v.get("body").is_some())
}

/// The string a program fails with for `error`.
pub fn emit_error(error: ApiError) -> String {
    json!({"status": error.status, "body": error.body}).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_state_pool_is_a_503_and_anything_else_a_500() {
        let busy = ApiError::openai_server("pipeline: chunks exhausted: wanted 2, 0 available");
        assert_eq!(busy.status, 503);
        let spill = ApiError::openai_server(
            "pipeline: register+bind: program: loading `ptir_fused`: local memory exhausted: \
             `ptir_fused` spills 3496 bytes a thread to it",
        );
        assert_eq!(spill.status, 503);
        assert!(String::from(spill).contains("spills 3496 bytes"));
        assert_eq!(
            ApiError::openai_server("pipeline: forward failed").status,
            500
        );
    }

    #[test]
    fn an_api_error_is_its_status_and_body() {
        let e = ApiError::new(400, json!({"error": {"message": "bad"}}));
        let s: String = e.into();
        let v: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["status"], 400);
        assert_eq!(v["body"]["error"]["message"], "bad");
    }
}
