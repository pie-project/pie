//! What a program publishes of its model to its guests
//! (`program(..., meta = {...})`), as one JSON object the host passes on
//! unread, but for [`CONTEXT`], the context the model serves, which sizes
//! its budgets.

/// The top-level key of a model's meta naming the context it serves, in
/// tokens, where its checkpoint's config would read as another.
pub const CONTEXT: &str = "context";

/// The context `meta` (a model's meta, as JSON) states ([`CONTEXT`]), where
/// it states one.
#[must_use]
pub fn context(meta: &str) -> Option<i64> {
    serde_json::from_str::<serde_json::Value>(meta)
        .ok()?
        .get(CONTEXT)?
        .as_i64()
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_context_is_the_meta_s_top_level_int() {
        assert_eq!(super::context(r#"{"context": 131072}"#), Some(131_072));
        assert_eq!(super::context(r#"{"latent": {"channels": 32}}"#), None);
        assert_eq!(super::context(r#"{"context": "long"}"#), None);
        assert_eq!(super::context("{}"), None);
    }
}
