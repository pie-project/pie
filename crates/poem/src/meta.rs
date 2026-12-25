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

/// The top-level key of a model's meta naming how often a conversation with
/// it is served, in milliseconds: a fire of it each `period_ms`, late past
/// that.
pub const PERIOD: &str = "period_ms";

/// The period `meta` (a model's meta, as JSON) states ([`PERIOD`]), in
/// microseconds, where it states one.
#[must_use]
pub fn period_us(meta: &str) -> Option<u32> {
    let ms = serde_json::from_str::<serde_json::Value>(meta)
        .ok()?
        .get(PERIOD)?
        .as_f64()
        .filter(|ms| *ms > 0.0)?;
    Some((ms * 1e3).round() as u32)
}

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

#[cfg(test)]
mod tests {
    #[test]
    fn a_period_is_read_in_microseconds_or_is_none() {
        assert_eq!(
            super::period_us(r#"{"period_ms": 133.33333}"#),
            Some(133_333)
        );
        for none in ["{}", r#"{"period_ms": 0}"#, "not json"] {
            assert_eq!(super::period_us(none), None);
        }
    }
}
