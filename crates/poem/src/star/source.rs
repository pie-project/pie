//! Where a program's files come from, and how a `load` names one.
//!
//! A source is a directory on disk or an in-memory map of files, each keyed
//! by its path under the source's root. Either way a `load` is resolved by
//! one normalizer: `./x.poem` and `../lib/x.poem` against the directory of
//! the file that loads them, a bare `x.poem` likewise; `//lib/x` and
//! `//pie/codec.poem`, the older virtual prefixes, as aliases of `lib/x` and
//! `lib/codec.poem`. No path leaves the root: an absolute path, or a `..`
//! past it, is refused.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The older prefix of the catalog's libraries, now an alias of `lib/`.
const LIB_ALIAS: &str = "//lib/";
/// The older prefix of the importer's own files, now an alias of `lib/`.
const PIE_ALIAS: &str = "//pie/";

/// The root-relative path `id` names, loaded from the file at the
/// root-relative path `importer` (none for an entry). `//lib/x` and `//pie/x`
/// are aliases of `lib/x`.
pub fn normalize(importer: Option<&str>, id: &str) -> anyhow::Result<String> {
    let from = || match importer {
        Some(file) => format!(" (loaded from `{file}`)"),
        None => String::new(),
    };
    if id.is_empty() {
        anyhow::bail!("an empty path names no file{}", from());
    }
    if id.contains('\\') {
        anyhow::bail!("`{id}` separates its path with `\\`; use `/`{}", from());
    }
    let (base, rest) = if let Some(rest) = id.strip_prefix(LIB_ALIAS) {
        ("lib", rest)
    } else if let Some(rest) = id.strip_prefix(PIE_ALIAS) {
        ("lib", rest)
    } else if id.starts_with('/') {
        anyhow::bail!(
            "`{id}` is an absolute path; a load is relative to the file that loads it{}",
            from()
        );
    } else {
        (importer.map_or("", parent), id)
    };
    let mut parts: Vec<&str> = base.split('/').filter(|p| !p.is_empty()).collect();
    for part in rest.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    anyhow::bail!("`{id}` leaves the root it is loaded under{}", from());
                }
            }
            part => parts.push(part),
        }
    }
    if parts.is_empty() || rest.ends_with('/') {
        anyhow::bail!("`{id}` names a directory, not a file{}", from());
    }
    Ok(parts.join("/"))
}

/// The directory of the root-relative path `file`, `""` at the root.
fn parent(file: &str) -> &str {
    file.rsplit_once('/').map_or("", |(dir, _)| dir)
}

/// Where a program's files are read from.
#[derive(Clone, Debug)]
pub enum Source {
    /// The files under a directory.
    Dir(PathBuf),
    /// Files held in memory, each keyed by its normalized root-relative path:
    /// for hosts with no filesystem.
    Files(BTreeMap<String, String>),
}

impl Source {
    /// The files under `root`.
    pub fn dir(root: impl Into<PathBuf>) -> Source {
        Source::Dir(root.into())
    }

    /// The files `files` (root-relative path, text), each path normalized as
    /// a load would name it; two paths naming one file must hold one text.
    pub fn files<K: AsRef<str>, V: Into<String>>(
        files: impl IntoIterator<Item = (K, V)>,
    ) -> anyhow::Result<Source> {
        let mut map = BTreeMap::new();
        for (path, text) in files {
            let path = path.as_ref();
            let key = normalize(None, path)?;
            let text = text.into();
            match map.get(&key) {
                Some(held) if *held != text => {
                    anyhow::bail!("`{path}` and another path both name `{key}`, with two texts")
                }
                _ => {
                    map.insert(key, text);
                }
            }
        }
        Ok(Source::Files(map))
    }

    /// The key of the file `id` names when `importer` loads it: its path under
    /// the root, after any link on disk is followed, so two spellings of one
    /// file are one key.
    pub(crate) fn resolve(&self, importer: Option<&str>, id: &str) -> anyhow::Result<String> {
        let key = normalize(importer, id)?;
        match self {
            Source::Files(files) => {
                if files.contains_key(&key) {
                    Ok(key)
                } else {
                    Err(missing(&key, id, importer))
                }
            }
            Source::Dir(root) => {
                let root = root
                    .canonicalize()
                    .map_err(|why| anyhow::anyhow!("the root {root:?}: {why}"))?;
                let path = root.join(&key);
                let real = path
                    .canonicalize()
                    .map_err(|_| missing(&key, id, importer))?;
                let under = real.strip_prefix(&root).map_err(|_| {
                    anyhow::anyhow!("`{id}` links out of the root {root:?} (to {real:?})")
                })?;
                relative(under)
            }
        }
    }

    /// The text of the file at `key`, a key [`Source::resolve`] answered.
    pub(crate) fn read(&self, key: &str) -> anyhow::Result<String> {
        match self {
            Source::Files(files) => files
                .get(key)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("no `{key}` to read")),
            Source::Dir(root) => std::fs::read_to_string(root.join(key))
                .map_err(|why| anyhow::anyhow!("read `{key}` under {root:?}: {why}")),
        }
    }
}

fn missing(key: &str, id: &str, importer: Option<&str>) -> anyhow::Error {
    match importer {
        Some(file) if key != id => {
            anyhow::anyhow!("`{file}` loads `{id}`, and there is no `{key}`")
        }
        Some(file) => anyhow::anyhow!("`{file}` loads `{id}`, and there is no such file"),
        None => anyhow::anyhow!("there is no `{key}`"),
    }
}

/// `path`, a path under a root, as a key: its parts joined by `/`.
fn relative(path: &Path) -> anyhow::Result<String> {
    let parts: Option<Vec<&str>> = path.iter().map(|part| part.to_str()).collect();
    let parts = parts.ok_or_else(|| anyhow::anyhow!("{path:?} is not UTF-8"))?;
    Ok(parts.join("/"))
}

#[cfg(test)]
mod tests {
    use super::normalize;

    #[test]
    fn a_load_is_relative_to_its_importer() {
        assert_eq!(normalize(None, "a.poem").unwrap(), "a.poem");
        assert_eq!(normalize(None, "./a.poem").unwrap(), "a.poem");
        assert_eq!(
            normalize(Some("m.poem"), "./lib/x.poem").unwrap(),
            "lib/x.poem"
        );
        assert_eq!(
            normalize(Some("fam/m.poem"), "./x.poem").unwrap(),
            "fam/x.poem"
        );
        assert_eq!(
            normalize(Some("fam/m.poem"), "../lib/x.poem").unwrap(),
            "lib/x.poem"
        );
        assert_eq!(
            normalize(Some("fam/m.poem"), "x.poem").unwrap(),
            "fam/x.poem"
        );
        assert_eq!(
            normalize(Some("a/b/m.poem"), "../../x.poem").unwrap(),
            "x.poem"
        );
    }

    #[test]
    fn the_older_prefixes_are_aliases_of_lib() {
        assert_eq!(
            normalize(Some("fam/m.poem"), "//lib/nn.poem").unwrap(),
            "lib/nn.poem"
        );
        assert_eq!(
            normalize(None, "//pie/codec.poem").unwrap(),
            "lib/codec.poem"
        );
    }

    #[test]
    fn no_path_leaves_the_root() {
        for (importer, id) in [
            (None, "../x.poem"),
            (Some("m.poem"), "../x.poem"),
            (Some("fam/m.poem"), "../../x.poem"),
            (Some("m.poem"), "/etc/passwd"),
            (Some("m.poem"), "./"),
            (Some("m.poem"), "."),
            (Some("m.poem"), ""),
            (Some("m.poem"), "lib\\x.poem"),
            (Some("m.poem"), "//lib/../../x.poem"),
        ] {
            assert!(
                normalize(importer, id).is_err(),
                "{importer:?} loads {id:?}"
            );
        }
    }
}
