//! What a program publishes of its model to its guests
//! (`program(..., meta = {...})`), as one JSON object the host passes on
//! unread, but for [`CONTEXT`], the context the model serves, and
//! [`FIRE_ROWS`], the rows of one fire, which size its budgets.

/// The top-level key of a model's meta naming the context it serves, in
/// tokens, where its checkpoint's config would read as another.
pub const CONTEXT: &str = "context";

/// The top-level key of a model's meta naming the rows of the largest fire
/// its guests cannot cut, where that is past its context: a memory as long as
/// the context beside the decoder's tokens.
pub const FIRE_ROWS: &str = "fire_rows";

/// The context `meta` (a model's meta, as JSON) states ([`CONTEXT`]), where
/// it states one.
#[must_use]
pub fn context(meta: &str) -> Option<i64> {
    stated(meta, CONTEXT)
}

/// The rows of one fire `meta` states ([`FIRE_ROWS`]), where it states them.
#[must_use]
pub fn fire_rows(meta: &str) -> Option<u32> {
    u32::try_from(stated(meta, FIRE_ROWS)?).ok()
}

fn stated(meta: &str, key: &str) -> Option<i64> {
    serde_json::from_str::<serde_json::Value>(meta)
        .ok()?
        .get(key)?
        .as_i64()
}
