//! HTTP paths as a cluster splits them: the reserved `/_pie` tree each
//! gateway answers itself, and the route prefixes drivers are mounted at,
//! matched by their longest prefix of a path, one rule for worker and
//! gateway alike.

/// The prefix of the paths a gateway answers itself; no route mounts under
/// it.
pub const RESERVED: &str = "/_pie";

/// Where a gateway serves the bodies it holds for in-flight requests.
pub const BLOBS_PATH: &str = "/_pie/blobs";

/// The HTTP methods a driver serves, as the WIT `method` enum names them;
/// a request of any other is refused 405.
pub const METHODS: &[&str] = &["GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"];

/// Whether `path` is `/_pie` or under it.
#[must_use]
pub fn is_reserved(path: &str) -> bool {
    takes(RESERVED, path)
}

/// `prefix` as a route keeps it: with a leading `/` and no trailing one.
#[must_use]
pub fn normal(prefix: &str) -> String {
    let trimmed = prefix.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        "/".to_string()
    } else if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    }
}

/// Whether the route at the normal `prefix` takes `path`: `/` takes every
/// path, any other the path itself and the paths under it, at a segment
/// boundary (`/a` takes `/a` and `/a/b`, not `/ab`).
#[must_use]
pub fn takes(prefix: &str, path: &str) -> bool {
    prefix == "/"
        || path
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// How well the normal `prefix` takes `path`: `None` where it does not,
/// else a rank by which the longest prefix wins.
#[must_use]
pub fn rank(prefix: &str, path: &str) -> Option<usize> {
    takes(prefix, path).then(|| if prefix == "/" { 0 } else { prefix.len() })
}

/// The item of `items` whose prefix (as `prefix_of` gives it) takes `path`
/// best: the longest.
pub fn longest<'a, T>(
    items: impl IntoIterator<Item = &'a T>,
    prefix_of: impl Fn(&T) -> &str,
    path: &str,
) -> Option<&'a T>
where
    T: 'a,
{
    items
        .into_iter()
        .filter_map(|item| rank(prefix_of(item), path).map(|rank| (rank, item)))
        .max_by_key(|(rank, _)| *rank)
        .map(|(_, item)| item)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prefix_takes_whole_segments() {
        assert!(takes("/v1", "/v1"));
        assert!(takes("/v1", "/v1/x"));
        assert!(!takes("/v1", "/v1x"));
        assert!(takes("/", "/anything"));
    }

    #[test]
    fn the_reserved_tree_is_the_root_and_under_it() {
        assert!(is_reserved("/_pie"));
        assert!(is_reserved("/_pie/"));
        assert!(is_reserved("/_pie/ws"));
        assert!(!is_reserved("/_pies"));
    }

    #[test]
    fn a_prefix_is_kept_with_one_leading_slash_and_none_trailing() {
        assert_eq!(normal("/"), "/");
        assert_eq!(normal(""), "/");
        assert_eq!(normal("/v1/audio/"), "/v1/audio");
        assert_eq!(normal("custom/rerank"), "/custom/rerank");
    }
}
