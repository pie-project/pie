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

#[cfg(test)]
mod tests {
    use super::*;

    fn asking(method: &str, path: &str) -> Incoming {
        Incoming::parse(&json!({ "method": method, "path": path, "body": {} }).to_string()).unwrap()
    }

    #[test]
    fn a_get_of_the_model_list_is_asked_for_and_nothing_else_is() {
        assert!(asked(&asking("GET", "/v1/models")));
        assert!(asked(&asking("get", "/v1/models/")));
        assert!(!asked(&asking("POST", "/v1/models")));
        assert!(!asked(&asking("GET", "/v1/chat/completions")));
        assert!(!asked(&asking("GET", "/v1beta/models/m:generateContent")));
    }

    #[test]
    fn the_id_is_the_route_s_then_the_host_s_then_default() {
        assert_eq!(
            id(&json!({ "model": "mine", "format": "x" }), "dep"),
            "mine"
        );
        assert_eq!(id(&json!({ "model": "" }), "dep"), "dep");
        assert_eq!(id(&json!({ "format": "x" }), "dep"), "dep");
        assert_eq!(id(&json!({}), ""), "default");
    }

    #[test]
    fn the_list_is_one_model_in_the_list_shape() {
        assert_eq!(
            list("dep", 7),
            json!({
                "object": "list",
                "data": [{ "id": "dep", "object": "model", "created": 7, "owned_by": "pie" }],
            })
        );
    }
}
