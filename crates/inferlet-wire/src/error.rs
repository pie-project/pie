//! An API error the gateway turns into an HTTP status and body.
//!
//! The program fails with a string. When that string parses as
//! `{"status": <u16>, "body": <json>}` the gateway answers with exactly that
//! status and body; anything else becomes a 500 with the string as the
//! message. Each protocol shapes `body` the way its API's clients expect.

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
    fn an_api_error_is_its_status_and_body() {
        let e = ApiError::new(400, json!({"error": {"message": "bad"}}));
        let s: String = e.into();
        let v: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["status"], 400);
        assert_eq!(v["body"]["error"]["message"], "bad");
    }
}
