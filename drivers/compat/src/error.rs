//! An API error: an HTTP status and the body each protocol shapes the way
//! its API's clients expect. A driver's turn fails with one; a failure the
//! host reports (a string) becomes a server error in the request's own shape
//! ([`crate::ChatProtocol::server`]).

use serde_json::{Value, json};

#[derive(Clone, Debug, PartialEq)]
pub struct ApiError {
    pub status: u16,
    pub body: Value,
}

/// Whether a host failure is a pool with no room for the request just now
/// (memory pressure, worth a retry): a 503 rather than a 500.
///
/// The host reports its failures as text, with no kind to match on; every
/// capacity refusal reads `<resource> exhausted:` (the engine's `chunks`,
/// the kv pool, a region's local memory). This is the one place that text
/// is read.
#[must_use]
pub fn exhausted(message: &str) -> bool {
    message.contains(" exhausted: ")
}

impl ApiError {
    pub fn new(status: u16, body: Value) -> Self {
        Self { status, body }
    }

    /// The error with `status` for its own.
    #[must_use]
    pub fn with_status(mut self, status: u16) -> Self {
        self.status = status;
        self
    }

    /// The message the body carries.
    #[must_use]
    pub fn message(&self) -> &str {
        self.body
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or_default()
    }

    /// The field an OpenAI-shaped body blames, where it blames one.
    #[must_use]
    pub fn param(&self) -> Option<&str> {
        self.body.pointer("/error/param").and_then(Value::as_str)
    }

    /// A 400 in OpenAI's error shape, blaming `param` when one is to blame.
    pub fn openai(message: impl Into<String>, param: Option<&str>) -> Self {
        Self::new(
            400,
            json!({"error": {"message": message.into(), "type": "invalid_request_error", "param": param, "code": null}}),
        )
    }

    /// A server-side failure in OpenAI's error shape: a 503 where the host
    /// had no room for the request just now ([`exhausted`]), else a 500.
    pub fn openai_server(message: impl Into<String>) -> Self {
        let message = message.into();
        let (status, kind) = if exhausted(&message) {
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

    /// A server-side failure in Anthropic's error shape: a 529
    /// `overloaded_error` where the host had no room ([`exhausted`]), else a
    /// 500 `api_error`.
    pub fn anthropic_server(message: impl Into<String>) -> Self {
        let message = message.into();
        let (status, kind) = if exhausted(&message) {
            (529, "overloaded_error")
        } else {
            (500, "api_error")
        };
        Self::new(
            status,
            json!({"type": "error", "error": {"type": kind, "message": message}}),
        )
    }

    /// An error in Gemini's shape: its HTTP `code` and status name.
    pub fn gemini(code: u16, status: &str, message: impl Into<String>) -> Self {
        Self::new(
            code,
            json!({"error": {"code": code, "message": message.into(), "status": status}}),
        )
    }

    /// A server-side failure in Gemini's shape: a 503 `UNAVAILABLE` where
    /// the host had no room ([`exhausted`]), else a 500 `INTERNAL`.
    pub fn gemini_server(message: impl Into<String>) -> Self {
        let message = message.into();
        if exhausted(&message) {
            Self::gemini(503, "UNAVAILABLE", message)
        } else {
            Self::gemini(500, "INTERNAL", message)
        }
    }
}

impl From<crate::multipart::MultipartError> for ApiError {
    /// A form that does not read: a 400 in OpenAI's shape, the API whose
    /// routes take forms.
    fn from(error: crate::multipart::MultipartError) -> Self {
        Self::openai(error.0, None)
    }
}

impl From<ApiError> for inferlet::Response {
    fn from(error: ApiError) -> inferlet::Response {
        inferlet::Response::json(error.status, &error.body)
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
        assert!(spill.body.to_string().contains("spills 3496 bytes"));
        assert_eq!(
            ApiError::openai_server("pipeline: forward failed").status,
            500
        );
    }

    #[test]
    fn a_full_pool_is_overloaded_in_each_shape() {
        let busy = "chunks exhausted: wanted 2, 0 available";
        assert_eq!(ApiError::anthropic_server(busy).status, 529);
        assert_eq!(ApiError::gemini_server(busy).status, 503);
        assert_eq!(ApiError::anthropic_server("forward failed").status, 500);
        let gemini = ApiError::gemini_server("forward failed");
        assert_eq!(gemini.body["error"]["status"], "INTERNAL");
    }
}
