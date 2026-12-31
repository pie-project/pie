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

/// The code a host refusal leads with whose cause is the request's own to
/// change, where it is one: a need that never fits (`never_fits`), a
/// sequence past the engine's context (`context_length_exceeded`), what a
/// lane states that the model cannot take (`invalid_request`). The host
/// leads such a refusal with `[code] ` however the text is wrapped on the
/// way; this is the one place that code is read.
#[must_use]
pub fn requests_own(message: &str) -> Option<&'static str> {
    ["never_fits", CONTEXT_CODE, "invalid_request"]
        .into_iter()
        .find(|code| message.contains(&format!("[{code}] ")))
}

/// The code an engine leads a refusal with whose cause is this deployment's
/// (`engine::UNSERVED`): its kernels refuse the pass the request needs, now
/// and at every retry.
pub const UNSERVED_CODE: &str = "unserved";

/// Whether a host failure is that refusal: a 501, its own text kept.
#[must_use]
pub fn unserved(message: &str) -> bool {
    message.contains(&format!("[{UNSERVED_CODE}] "))
}

/// The codes the host marks a failure with (`[code] `, its client's sentence
/// after it) that the same request may outlive: the planner's shortages,
/// `admission_refused` (a newcomer's first ask fits nowhere), `tiers_full`
/// (every tier full, the lowest process failed so the others go on) and
/// `starved` (a wait no move could fund), and `device_lost`
/// (`engine::DEVICE_LOST`), the device's own failure under it. A driver
/// reads the host's failures as text, so it reads the code, never the words.
pub const AGAIN_CODES: [&str; 4] = ["admission_refused", "tiers_full", "starved", "device_lost"];

/// Whether the request may be tried again as it is after a host failure: a
/// pool's capacity refusal ([`exhausted`]) or one of [`AGAIN_CODES`]. A 503 (an overloaded 529), its own
/// text kept.
#[must_use]
pub fn again(message: &str) -> bool {
    exhausted(message)
        || AGAIN_CODES
            .iter()
            .any(|code| message.contains(&format!("[{code}] ")))
}

/// What a client is told of a host failure (`message`), whose whole text,
/// the engine's and the guest's wrapping of it (lanes, instances, the
/// channel it came through), goes to the log alone: a refusal of the
/// request's own ([`requests_own`]), one it may outlive
/// ([`AGAIN_CODES`]) or what this deployment serves none of
/// ([`unserved`]) its own sentence, what follows the code; a pool's
/// capacity refusal ([`exhausted`]) from the pool on; any other failure
/// that it failed, in plain words. This is the one place a host's failure
/// is cut to what its client reads.
#[must_use]
pub fn told(message: &str) -> String {
    eprintln!("{message}");
    let coded = requests_own(message)
        .into_iter()
        .chain(AGAIN_CODES)
        .chain([UNSERVED_CODE])
        .find_map(|code| {
            let marker = format!("[{code}] ");
            message.find(&marker).map(|at| at + marker.len())
        });
    if let Some(from) = coded {
        return message[from..].to_string();
    }
    if let Some(at) = message.find(" exhausted: ") {
        let from = message[..at].rfind(": ").map_or(0, |colon| colon + 2);
        return message[from..].to_string();
    }
    "the server failed while answering this request; its log holds why".to_string()
}

/// `message`, written to the log as well.
fn logged(message: impl Into<String>) -> String {
    let message = message.into();
    eprintln!("{message}");
    message
}

/// The code the runtime (`planner::error::CONTEXT_EXCEEDED`) and a
/// prefill's guest (`inferlet::step::prompt_fits`) lead the refusal of a
/// prompt past the context with.
pub const CONTEXT_CODE: &str = "context_length_exceeded";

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

    /// A 404 in OpenAI's error shape: the request's `model` is none served.
    pub fn openai_no_model(message: impl Into<String>) -> Self {
        Self::new(
            404,
            json!({"error": {"message": message.into(), "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}),
        )
    }

    /// A host failure in OpenAI's error shape: a 400 where its cause is the
    /// request's own ([`requests_own`]), a 501 where this deployment serves
    /// none of it ([`unserved`]), a 503 where the host had no room for it
    /// just now ([`again`]), else a 500.
    pub fn openai_server(message: impl Into<String>) -> Self {
        let message = message.into();
        let said = told(&message);
        // The request's own to change: a 400 that names its code.
        if let Some(code) = requests_own(&message) {
            return Self::new(
                400,
                json!({"error": {"message": said, "type": "invalid_request_error", "param": null, "code": code}}),
            );
        }
        let (status, kind) = if unserved(&message) {
            (501, "server_error")
        } else if again(&message) {
            (503, "overloaded_error")
        } else {
            (500, "server_error")
        };
        Self::new(
            status,
            json!({"error": {"message": said, "type": kind, "param": null, "code": null}}),
        )
    }

    /// What no request to this deployment can be served, by how its server
    /// is set up (the route's `args`, what its model states): a 501 in
    /// OpenAI's server error shape, its reason the driver's own words, for
    /// the client and the log alike (no host failure to cut).
    pub fn openai_unservable(message: impl Into<String>) -> Self {
        Self::new(
            501,
            json!({"error": {"message": logged(message), "type": "server_error", "param": null, "code": null}}),
        )
    }

    /// [`ApiError::openai_unservable`] in Anthropic's shape: a 501 `api_error`.
    pub fn anthropic_unservable(message: impl Into<String>) -> Self {
        Self::new(
            501,
            json!({"type": "error", "error": {"type": "api_error", "message": logged(message)}}),
        )
    }

    /// [`ApiError::openai_unservable`] in Gemini's shape: a 501 `UNIMPLEMENTED`.
    pub fn gemini_unservable(message: impl Into<String>) -> Self {
        Self::gemini(501, "UNIMPLEMENTED", logged(message))
    }

    /// A 400 in Anthropic's error shape.
    pub fn anthropic(message: impl Into<String>) -> Self {
        Self::new(
            400,
            json!({"type": "error", "error": {"type": "invalid_request_error", "message": message.into()}}),
        )
    }

    /// A host failure in Anthropic's error shape: a 400 where its cause is
    /// the request's own ([`requests_own`]), a 501 `api_error` where this
    /// deployment serves none of it ([`unserved`]), a 529 `overloaded_error`
    /// where the host had no room ([`again`]), else a 500 `api_error`.
    pub fn anthropic_server(message: impl Into<String>) -> Self {
        let message = message.into();
        let said = told(&message);
        // The request's own to change: a 400, as Anthropic answers one.
        if requests_own(&message).is_some() {
            return Self::new(
                400,
                json!({"type": "error", "error": {"type": "invalid_request_error", "message": said}}),
            );
        }
        let (status, kind) = if unserved(&message) {
            (501, "api_error")
        } else if again(&message) {
            (529, "overloaded_error")
        } else {
            (500, "api_error")
        };
        Self::new(
            status,
            json!({"type": "error", "error": {"type": kind, "message": said}}),
        )
    }

    /// An error in Gemini's shape: its HTTP `code` and status name.
    pub fn gemini(code: u16, status: &str, message: impl Into<String>) -> Self {
        Self::new(
            code,
            json!({"error": {"code": code, "message": message.into(), "status": status}}),
        )
    }

    /// A host failure in Gemini's shape: a 400 `INVALID_ARGUMENT` where its
    /// cause is the request's own ([`requests_own`]), a 501 `UNIMPLEMENTED`
    /// where this deployment serves none of it ([`unserved`]), a 503
    /// `UNAVAILABLE` where the host had no room ([`again`]), else a 500
    /// `INTERNAL`.
    pub fn gemini_server(message: impl Into<String>) -> Self {
        let message = message.into();
        let said = told(&message);
        if requests_own(&message).is_some() {
            Self::gemini(400, "INVALID_ARGUMENT", said)
        } else if unserved(&message) {
            Self::gemini(501, "UNIMPLEMENTED", said)
        } else if again(&message) {
            Self::gemini(503, "UNAVAILABLE", said)
        } else {
            Self::gemini(500, "INTERNAL", said)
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

/// What an `OPTIONS` is answered where the model is one the driver serves.
#[must_use]
pub fn served() -> inferlet::Response {
    inferlet::Response::bytes(204, &[], &[])
}

/// A whole JSON reply, 200.
#[must_use]
pub fn reply(body: &str) -> inferlet::Response {
    reply_with(body, &[])
}

/// [`reply`], `more` among its headers.
#[must_use]
pub fn reply_with(body: &str, more: &[(String, String)]) -> inferlet::Response {
    let mut headers = vec![("content-type".to_string(), "application/json".to_string())];
    headers.extend_from_slice(more);
    inferlet::Response::bytes(200, &headers, body.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refusal by how the server is set up is a 501 on every API's
    /// shape, its reason the client's to read whole.
    #[test]
    fn a_refusal_by_the_server_s_setup_is_a_501_with_its_reason() {
        let why = "this model's tokenizer gives no token the role `eos`: state `args.stop`";
        for refused in [
            ApiError::openai_unservable(why),
            ApiError::anthropic_unservable(why),
            ApiError::gemini_unservable(why),
        ] {
            assert_eq!(refused.status, 501);
            assert_eq!(refused.message(), why);
        }
        assert_eq!(
            ApiError::openai_unservable(why).body["error"]["type"],
            "server_error"
        );
        assert_eq!(
            ApiError::anthropic_unservable(why).body["error"]["type"],
            "api_error"
        );
        assert_eq!(
            ApiError::gemini_unservable(why).body["error"]["status"],
            "UNIMPLEMENTED"
        );
    }

    /// A pass this deployment's kernels refuse is a 501 on every API's
    /// shape, in the kernel's words, however the host wraps them.
    #[test]
    fn a_pass_the_kernels_refuse_is_a_501_in_their_words() {
        let own = "this deployment cannot serve a pass with `reading` = `audio.encode`: \
                   `attn.rel_pos` would not enqueue: rows of at most 1024 channels";
        let message = format!(
            "a decode fire: pipeline: register+bind: program: lane 0 reads [\"hidden\"]: \
             [unserved] {own}"
        );
        for refused in [
            ApiError::openai_server(&message),
            ApiError::anthropic_server(&message),
            ApiError::gemini_server(&message),
        ] {
            assert_eq!((refused.status, refused.message()), (501, own));
        }
    }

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

    /// A refusal the host leads with a request's own code is a 400 naming
    /// it, however wrapped: a picture of a size the model's grid does not
    /// divide (sd15 at 504 pixels a side), a clip past an input's most, a
    /// pass that never fits a fire, a picture this engine's attention cannot
    /// read ahead (the model's text alone served).
    #[test]
    fn a_refusal_of_what_the_request_states_is_a_400() {
        for (message, code) in [
            (
                "pipeline: frame slot 0: engine: lane 1 refused: [invalid_request] this fire \
                 cannot be walked: lane 1's 1x63x63 clip does not divide into the grid its model \
                 reads group bounds at, each extent divided by [1, 2, 2]: ask for a size each of \
                 whose extents those divide",
                "invalid_request",
            ),
            (
                "[invalid_request] input `rows` serves a clip of at most 15190 voxels a lane; \
                 this one, [150, 104, 1], holds 15600",
                "invalid_request",
            ),
            (
                "a fire of the text reading: pipeline: frame slot 0: [never_fits] pipeline: a \
                 pass of 390 rows would run 390 in one fire, past the 332 rows this \
                 deployment's fire holds (the deployment's bound, not the model's)",
                "never_fits",
            ),
            (
                "[invalid_request] pipeline: this model's pictures read their own rows ahead \
                 (`attn.paged`'s `ceiling`), which this engine's attention does not; it serves \
                 the model's text alone",
                "invalid_request",
            ),
        ] {
            let refused = ApiError::openai_server(message);
            assert_eq!(refused.status, 400, "{message}");
            // (the same refusal is a 400 on every API's shape)
            assert_eq!(ApiError::anthropic_server(message).status, 400, "{message}");
            assert_eq!(ApiError::gemini_server(message).status, 400, "{message}");
            assert_eq!(refused.body["error"]["code"], code);
            assert!(refused.message().contains("does not divide") || !message.contains("divide"));
        }
        // A lane this load faults for its own sake is the server's, on
        // every shape.
        let ours = "pipeline: frame slot 0: engine: lane 1 refused: the runtime and the \
                    artifact disagree about what is loaded";
        assert_eq!(ApiError::openai_server(ours).status, 500);
        assert_eq!(ApiError::anthropic_server(ours).status, 500);
        assert_eq!(ApiError::gemini_server(ours).status, 500);
    }

    /// A picture or clip too large for this deployment (its voxels past
    /// what a fire of its class holds) comes back as the host wraps it, led
    /// by `[never_fits] ` inside: a 400 the client reads by machine, its
    /// own sentence its text, from the image and speech routes alike.
    #[test]
    fn a_clip_past_what_a_fire_holds_is_a_400() {
        for message in [
            "pipeline: frame slot 0: [never_fits] pipeline: lane 0's indivisible voxel clip \
             [1, 128, 128] of 16384 rows exceeds the 4096 voxel rows a fire of its class holds \
             — this request can never fit on this engine",
            "pipeline: frame slot 0: [never_fits] pipeline: pass carries 9000 voxel rows, \
             exceeding the 4096 a fire of its classes holds — this request can never fit on \
             this engine",
        ] {
            let refused = ApiError::openai_server(message);
            assert_eq!(refused.status, 400, "{message}");
            assert_eq!(refused.body["error"]["code"], "never_fits");
            let own = message.split("[never_fits] ").nth(1).expect("its sentence");
            assert_eq!(refused.message(), own);
            assert_eq!(ApiError::anthropic_server(message).status, 400, "{message}");
            assert_eq!(ApiError::gemini_server(message).status, 400, "{message}");
        }
    }

    /// A refused lane's client reads its own sentence alone, by either way
    /// a guest's failure leaves it (a channel's take, a frame's slot), on
    /// every shape: no lane, no instance, no path of a build, nothing of the
    /// channel it came through. A failure of the server's says that it
    /// failed, in plain words; the whole text is the log's.
    #[test]
    fn a_client_reads_its_own_sentence_and_no_internals() {
        let own = "token 200000, out of range for a vocabulary of 151936";
        for message in [
            format!(
                "prefill drain: channel inferlet/src/step/mod.rs:598 take: channel is poisoned: \
                 pipeline: forward failed: engine: lane 0 refused: instance 1: \
                 [invalid_request] {own}"
            ),
            format!(
                "pipeline: frame slot 0: pipeline: pipeline failed: pipeline: forward failed: \
                 engine: lane 1 refused: instance 13: [invalid_request] {own}"
            ),
        ] {
            for said in [
                ApiError::openai_server(&message).message().to_string(),
                ApiError::anthropic_server(&message).body["error"]["message"].to_string(),
                ApiError::gemini_server(&message).body["error"]["message"].to_string(),
            ] {
                assert_eq!(said.trim_matches('"'), own, "{message}");
            }
        }
        let failed = "prefill drain: channel /home/u/pie/crates/inferlet/src/step/mod.rs:598 \
                      take: channel is poisoned: pipeline: forward failed: device lost";
        for said in [
            ApiError::openai_server(failed).body.to_string(),
            ApiError::anthropic_server(failed).body.to_string(),
            ApiError::gemini_server(failed).body.to_string(),
        ] {
            assert!(!said.contains('/') && !said.contains("poisoned"), "{said}");
            assert!(said.contains("the server failed"), "{said}");
        }
    }

    #[test]
    fn a_request_past_the_context_is_a_400_in_every_shape() {
        let past = "pipeline: frame slot 0: [context_length_exceeded] past the 1000 tokens";
        let chat = ApiError::openai_server(past);
        assert_eq!((chat.status, chat.message()), (400, "past the 1000 tokens"));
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
    fn what_a_request_may_outlive_is_a_503_in_every_shape() {
        for message in [
            "pipeline: [admission_refused] refused at admission: the first ask of 900 kv pages \
             fits nowhere (device 12 of 1000 pages free, host 0 of 0, disk 0 of 0)",
            "[tiers_full] every tier full: device 0 of 1000 pages free, host 0 of 64, disk 0 of 0",
            "fire: [starved] There wasn't enough memory to answer.",
            "engine: lane 0 faulted: DeviceLost [device_lost] the device failed under this request",
        ] {
            let chat = ApiError::openai_server(message);
            assert_eq!(chat.status, 503, "{message}");
            assert_eq!(chat.body["error"]["type"], "overloaded_error");
            let own = message.split("] ").nth(1).expect("its sentence");
            assert_eq!(chat.message(), own);
            assert_eq!(ApiError::anthropic_server(message).status, 529, "{message}");
            assert_eq!(ApiError::gemini_server(message).status, 503, "{message}");
        }
        assert_eq!(
            ApiError::openai_server("a process starved of tiers_full admission_refused").status,
            500
        );
    }
}
