//! `GET /v1/models`: the model a chat route serves and the adapters served
//! beside it, as the list a client reads before it asks for a completion; and
//! which of them a request's `model` names.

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

/// The list of the model `id` and its `adapters`, as of `created` (Unix
/// seconds).
#[must_use]
pub fn list(id: &str, adapters: &[String], created: u64) -> Value {
    let model =
        |id: &str| json!({"id": id, "object": "model", "created": created, "owned_by": "pie"});
    let adapted = adapters.iter().map(|adapter| {
        let mut adapted = model(adapter);
        adapted["parent"] = json!(id);
        adapted
    });
    json!({"object": "list", "data": std::iter::once(model(id)).chain(adapted).collect::<Vec<_>>()})
}

/// The request served by the model its `model` (`asked`) names: the adapter
/// of that name, else the route's own model, which is `default` too. The name
/// it is answered under.
///
/// # Errors
///
/// Where adapters are served, a name that is neither theirs nor the model's:
/// a 404's reason. Where none are, any name is the one model's.
pub fn serve(asked: Option<&str>, args: &Value) -> Result<String, String> {
    let host = inferlet::model::name();
    let own = [id(args, &host), "default".to_string(), host];
    let adapter = named(asked, &own, &inferlet::model::adapters())?;
    if let Some(name) = &adapter {
        inferlet::model::adapter(Some(name))?;
    }
    let [.., host] = own;
    Ok(adapter.unwrap_or(host))
}

fn named(
    asked: Option<&str>,
    own: &[String],
    adapters: &[String],
) -> Result<Option<String>, String> {
    let Some(asked) = asked.filter(|asked| !asked.is_empty()) else {
        return Ok(None);
    };
    if let Some(adapter) = adapters.iter().find(|adapter| *adapter == asked) {
        return Ok(Some(adapter.clone()));
    }
    if adapters.is_empty() || own.iter().any(|own| own == asked) {
        return Ok(None);
    }
    Err(format!("no model `{asked}` is served here"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request names an adapter or the model; another name is refused only
    /// where it might have been meant for an adapter.
    #[test]
    fn a_request_is_answered_by_the_model_it_names() {
        let own = ["qwen".to_string(), "qwen3.zt".to_string()];
        let adapters = ["terse".to_string()];
        assert_eq!(
            named(Some("terse"), &own, &adapters),
            Ok(Some("terse".into()))
        );
        for base in [None, Some(""), Some("qwen"), Some("qwen3.zt")] {
            assert_eq!(named(base, &own, &adapters), Ok(None));
        }
        assert!(named(Some("gpt"), &own, &adapters).is_err());
        assert_eq!(named(Some("gpt"), &own, &[]), Ok(None));
        let ids = list("qwen", &adapters, 0)["data"].clone();
        assert_eq!(ids[1]["id"], "terse");
        assert_eq!(ids[1]["parent"], ids[0]["id"]);
    }
}
