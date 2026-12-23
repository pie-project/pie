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

/// The codes the runtime's planner leads a refusal with (`[code] `) where
/// the device and the tiers below had no room for a request just now, and
/// another may: `admission_refused` (a newcomer's first ask fits nowhere),
/// `tiers_full` (every tier full, the lowest process failed so the others
/// go on) and `starved` (a wait no move could fund). The planner states
/// them as its errors' kinds (`planner::error::{ADMISSION_REFUSED,
/// TIERS_FULL, STARVED}`); a driver reads the host's failures as text, so
/// it reads the code at their head, never their words.
pub const SHORTAGE_CODES: [&str; 3] = ["admission_refused", "tiers_full", "starved"];

/// Whether a host failure is a shortage the request may wait out by trying
/// again: a pool's capacity refusal ([`exhausted`]) or the planner's
/// refusal by one of [`SHORTAGE_CODES`]. A 503 (an overloaded 529), its own
/// text kept.
#[must_use]
pub fn shortage(message: &str) -> bool {
    exhausted(message)
        || SHORTAGE_CODES
            .iter()
            .any(|code| message.contains(&format!("[{code}] ")))
}

/// The code the runtime (`planner::error::CONTEXT_EXCEEDED`) and a
/// prefill's guest (`inferlet::step::prompt_fits`) lead the refusal of a
/// prompt past the context with.
pub const CONTEXT_CODE: &str = "context_length_exceeded";

/// Whether a host failure is a request past the context one sequence holds:
/// the request's to shorten, so a 400 with its own text, which names the
/// limit.
#[must_use]
pub fn past_context(message: &str) -> bool {
    message.contains(&format!("[{CONTEXT_CODE}] "))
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

    /// A host's failure in OpenAI's error shape: a 400 where the request is
    /// past the context ([`past_context`]), a 503 where the host had no room
    /// for it just now ([`shortage`]), else a 500.
    pub fn openai_server(message: impl Into<String>) -> Self {
        let message = message.into();
        if past_context(&message) {
            let mut error = Self::openai(message, None);
            error.body["error"]["code"] = CONTEXT_CODE.into();
            return error;
        }
        let (status, kind) = if shortage(&message) {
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

    /// A host's failure in Anthropic's error shape: a 400 where the request
    /// is past the context ([`past_context`]), a 529 `overloaded_error`
    /// where the host had no room ([`shortage`]), else a 500 `api_error`.
    pub fn anthropic_server(message: impl Into<String>) -> Self {
        let message = message.into();
        if past_context(&message) {
            return Self::anthropic(message);
        }
        let (status, kind) = if shortage(&message) {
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

    /// A host's failure in Gemini's shape: a 400 `INVALID_ARGUMENT` where
    /// the request is past the context ([`past_context`]), a 503
    /// `UNAVAILABLE` where the host had no room ([`shortage`]), else a 500
    /// `INTERNAL`.
    pub fn gemini_server(message: impl Into<String>) -> Self {
        let message = message.into();
        if past_context(&message) {
            Self::gemini(400, "INVALID_ARGUMENT", message)
        } else if shortage(&message) {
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
    fn a_request_past_the_context_is_a_400_in_every_shape() {
        let past = "pipeline: frame slot 0: [context_length_exceeded] past the 1000 tokens";
        let chat = ApiError::openai_server(past);
        assert_eq!((chat.status, chat.message()), (400, past));
        assert_eq!(chat.body["error"]["type"], "invalid_request_error");
        assert_eq!(chat.body["error"]["code"], CONTEXT_CODE);
        assert_eq!(ApiError::anthropic_server(past).status, 400);
        assert_eq!(ApiError::gemini_server(past).status, 400);
    }

    /// The planner's shortage refusals are a wait the client makes by
    /// trying again, in every API's shape, by their codes: a 503 (529)
    /// with their own text. The same words without the code are no
    /// refusal of the planner's, and stay a 500.
    #[test]
    fn a_planner_shortage_is_a_503_in_every_shape() {
        for message in [
            "pipeline: [admission_refused] refused at admission: the first ask of 900 kv pages \
             fits nowhere (device 12 of 1000 pages free, host 0 of 0, disk 0 of 0)",
            "[tiers_full] every tier full: device 0 of 1000 pages free, host 0 of 64, disk 0 of 0",
            "fire: [starved] There wasn't enough memory to answer.",
        ] {
            let chat = ApiError::openai_server(message);
            assert_eq!(chat.status, 503, "{message}");
            assert_eq!(chat.body["error"]["type"], "overloaded_error");
            assert_eq!(chat.message(), message);
            assert_eq!(ApiError::anthropic_server(message).status, 529, "{message}");
            assert_eq!(ApiError::gemini_server(message).status, 503, "{message}");
        }
        assert_eq!(
            ApiError::openai_server("a process starved of tiers_full admission_refused").status,
            500
        );
    }
}
