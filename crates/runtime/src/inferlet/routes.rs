//! The worker's routes: which driver answers each request by the longest
//! prefix of its path that a route mounts (`[routes]` in the
//! configuration, `--driver` for `/`). With none mounted, no request but
//! the gateway's own `/_pie/*` is answered.

use std::sync::RwLock;

use serde_json::Value;

/// A driver mounted at a prefix.
#[derive(Debug, Clone, PartialEq)]
pub struct Mount {
    /// The path prefix it answers, `/` for every path no longer prefix
    /// takes. Kept without a trailing `/`, but for `/` itself.
    pub prefix: String,
    /// The program it runs, installed under this name.
    pub program: String,
    /// Its route's options, handed to each `serve` as JSON.
    pub args: Value,
}

static MOUNTS: RwLock<Vec<Mount>> = RwLock::new(Vec::new());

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

/// Whether the route at `prefix` takes `path`: `/` takes every path, any
/// other the path itself and the paths under it.
#[must_use]
pub fn takes(prefix: &str, path: &str) -> bool {
    prefix == "/"
        || path
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// Mounts `mounts`, in place of what was mounted.
pub fn mount(mounts: Vec<Mount>) {
    *MOUNTS.write().unwrap() = mounts;
}

/// The route that answers `path`: its longest mounted prefix.
#[must_use]
pub fn route(path: &str) -> Option<Mount> {
    route_in(&MOUNTS.read().unwrap(), path)
}

fn route_in(mounts: &[Mount], path: &str) -> Option<Mount> {
    mounts
        .iter()
        .filter(|mount| takes(&mount.prefix, path))
        .max_by_key(|mount| {
            if mount.prefix == "/" {
                0
            } else {
                mount.prefix.len()
            }
        })
        .cloned()
}

/// Whether a route mounts the program `name`.
#[must_use]
pub fn is_mounted(name: &str) -> bool {
    MOUNTS
        .read()
        .unwrap()
        .iter()
        .any(|mount| mount.program == name)
}

/// A driver a route mounts, as the configuration gives it: its component's
/// bytes, held for the process.
#[derive(Debug, Clone)]
pub struct Routed {
    /// The path prefix it answers.
    pub prefix: String,
    /// What the configuration names it by: a file name, or a path.
    pub driver: String,
    pub component: &'static [u8],
    /// As [`crate::bootstrap::BuiltinProgram::source`].
    pub source: &'static str,
    /// Its route's options.
    pub args: Value,
}

/// `builtins` with each of `routed`'s drivers among them, and the routes
/// that mount them. A driver is installed once, under its file's stem, by
/// however many routes mount it; two files of one stem are each a name of
/// their own.
#[must_use]
pub fn install(
    mut builtins: Vec<crate::bootstrap::BuiltinProgram>,
    routed: &[Routed],
) -> (Vec<crate::bootstrap::BuiltinProgram>, Vec<Mount>) {
    let mut named: Vec<(&'static [u8], &'static str)> = Vec::new();
    let mut mounts = Vec::new();
    for route in routed {
        let name = match named
            .iter()
            .find(|(bytes, _)| bytes.as_ptr() == route.component.as_ptr())
        {
            Some((_, name)) => *name,
            None => {
                let stem = std::path::Path::new(&route.driver).file_stem().map_or_else(
                    || route.driver.clone(),
                    |s| s.to_string_lossy().into_owned(),
                );
                let stem: String = stem
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                            c
                        } else {
                            '-'
                        }
                    })
                    .collect();
                let taken = |name: &str| {
                    named.iter().any(|(_, n)| *n == name)
                        || builtins.iter().any(|builtin| builtin.name == name)
                };
                let mut name = stem.clone();
                let mut n = 2;
                while taken(&name) {
                    name = format!("{stem}-{n}");
                    n += 1;
                }
                let name: &'static str = Box::leak(name.into_boxed_str());
                builtins.push(crate::bootstrap::BuiltinProgram {
                    name,
                    component: route.component,
                    source: route.source,
                });
                named.push((route.component, name));
                name
            }
        };
        mounts.push(Mount {
            prefix: normal(&route.prefix),
            program: name.to_string(),
            args: route.args.clone(),
        });
    }
    (builtins, mounts)
}

/// Every route mounted.
#[must_use]
pub fn mounted() -> Vec<Mount> {
    MOUNTS.read().unwrap().clone()
}

/// The prefixes mounted, which the worker tells the cluster it answers.
#[must_use]
pub fn prefixes() -> Vec<String> {
    MOUNTS
        .read()
        .unwrap()
        .iter()
        .map(|mount| mount.prefix.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(prefix: &str, program: &str) -> Mount {
        Mount {
            prefix: normal(prefix),
            program: program.to_string(),
            args: Value::Null,
        }
    }

    #[test]
    fn the_longest_mounted_prefix_answers() {
        let mounts = [
            at("/", "chatml"),
            at("/v1/embeddings", "embed"),
            at("/v1/audio/", "asr"),
        ];
        let answers = |path: &str| route_in(&mounts, path).map(|mount| mount.program);
        assert_eq!(answers("/v1/embeddings").as_deref(), Some("embed"));
        assert_eq!(answers("/v1/embeddings/x").as_deref(), Some("embed"));
        assert_eq!(answers("/v1/embeddingsx").as_deref(), Some("chatml"));
        assert_eq!(answers("/v1/audio/speech").as_deref(), Some("asr"));
        assert_eq!(answers("/v1/chat/completions").as_deref(), Some("chatml"));
        assert_eq!(answers("/custom").as_deref(), Some("chatml"));
    }

    #[test]
    fn with_no_root_an_unmounted_path_has_no_route() {
        let mounts = [at("/v1/embeddings", "embed")];
        assert!(route_in(&mounts, "/v1/chat/completions").is_none());
        assert!(route_in(&[], "/").is_none());
    }

    #[test]
    fn a_prefix_is_kept_with_one_leading_slash_and_none_trailing() {
        assert_eq!(normal("/"), "/");
        assert_eq!(normal(""), "/");
        assert_eq!(normal("/v1/audio/"), "/v1/audio");
        assert_eq!(normal("custom/rerank"), "/custom/rerank");
    }
}
