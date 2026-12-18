//! `GET /v1/models`: the one model a chat route serves, as the list a
//! client reads before it asks for a completion.

use serde_json::{Value, json};

use crate::Incoming;

/// Whether `incoming` asks for the model list.
#[must_use]
pub fn asked(incoming: &Incoming) -> bool {
    incoming.method.eq_ignore_ascii_case("GET")
        && incoming.path.trim_end_matches('/') == "/v1/models"
}

/// The id the route's model goes by: the route's `model` arg, else the
/// deployment's name as the host gives it, else `default`.
#[must_use]
pub fn id(args: &Value, host: &str) -> String {
    args.get("model")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .or(Some(host).filter(|id| !id.is_empty()))
        .unwrap_or("default")
        .to_string()
}

/// The list of the one model `id`, as of `created` (Unix seconds).
#[must_use]
pub fn list(id: &str, created: u64) -> Value {
    json!({
        "object": "list",
        "data": [{
            "id": id,
            "object": "model",
            "created": created,
            "owned_by": "pie",
        }],
    })
}
