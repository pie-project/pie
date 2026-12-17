//! What a `.zt` serving artifact says of itself: the backend layout its
//! planes are written in (`pie.layout/1`), which a load must match, and the
//! entry it was imported for (`pie.source/1`), which says where it came from
//! and is looked nothing up by. Whether it serves a trace is the trace's
//! planes to say: a load checks every one it reads by name, shape and dtype.

use std::fmt;

use ztensor::format::cbor::Value;

use crate::error::Error;
use crate::serving::{LAYOUT_REVISION, PROFILE_FAMILY};

/// The key the layout record is written under.
pub const LAYOUT: &str = "pie.layout/1";

/// Every revision of the layout record's key starts so.
pub const LAYOUT_FAMILY: &str = "pie.layout/";

/// The key the provenance record is written under.
pub const SOURCE: &str = "pie.source/1";

/// Every revision of the provenance record's key starts so.
pub const SOURCE_FAMILY: &str = "pie.source/";

/// The backend layout a serving artifact's planes are written in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub backend: String,
    pub layout_revision: u64,
    pub adapters_zeroed: bool,
}

/// How a load's backend or revision differs from the artifact's layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mismatch {
    pub field: &'static str,
    pub artifact: String,
    pub wanted: String,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} is {:?} in the artifact and {:?} in this load",
            self.field, self.artifact, self.wanted
        )
    }
}

impl Mismatch {
    /// The refusal of the artifact at `artifact`.
    #[must_use]
    pub fn refuse(&self, artifact: &str) -> String {
        format!(
            "checkpoint: the serving artifact {artifact:?} is laid out for {} {:?} and this \
             load is {:?}. This file is how this machine holds the model, not a cache of a \
             boot, so nothing here rewrites it and nothing here deletes it — import the \
             checkpoint again for this backend.",
            self.field, self.artifact, self.wanted,
        )
    }
}

impl Layout {
    /// The layout this build writes for `backend`.
    #[must_use]
    pub fn of(backend: &str) -> Layout {
        Layout {
            backend: backend.to_string(),
            layout_revision: LAYOUT_REVISION,
            adapters_zeroed: true,
        }
    }

    /// The record, keyed as it is written among a file's attributes.
    #[must_use]
    pub fn encode(&self) -> (Value, Value) {
        (
            text(LAYOUT),
            Value::Map(vec![
                (text("backend"), text(&self.backend)),
                (text("layout_revision"), Value::Uint(self.layout_revision)),
                (text("adapters_zeroed"), Value::Bool(self.adapters_zeroed)),
            ]),
        )
    }

    /// The layout a file's `attributes` state: `None` where they state no
    /// record of a serving artifact at all (an ordinary checkpoint), a
    /// refusal where they state one this build does not read.
    pub fn decode(attributes: &Value) -> Result<Option<Layout>, Error> {
        let Some(record) = attributes.get(LAYOUT) else {
            return match stated(attributes) {
                Some(key) => Err(Error::Unsupported(format!(
                    "the serving artifact states {key:?} and this build reads {LAYOUT:?}; \
                     import it again rather than repairing it"
                ))),
                None => Ok(None),
            };
        };
        let backend = match record.get("backend") {
            Some(Value::Text(it)) => it.clone(),
            Some(_) => return Err(malformed(LAYOUT, "backend", "is not text")),
            None => return Err(missing(LAYOUT, "backend")),
        };
        let layout_revision = match record.get("layout_revision") {
            Some(Value::Uint(it)) => *it,
            Some(_) => {
                return Err(malformed(
                    LAYOUT,
                    "layout_revision",
                    "is not an unsigned integer",
                ));
            }
            None => return Err(missing(LAYOUT, "layout_revision")),
        };
        let adapters_zeroed = match record.get("adapters_zeroed") {
            Some(Value::Bool(it)) => *it,
            Some(_) => return Err(malformed(LAYOUT, "adapters_zeroed", "is not a boolean")),
            None => return Err(missing(LAYOUT, "adapters_zeroed")),
        };
        if !adapters_zeroed {
            return Err(malformed(
                LAYOUT,
                "adapters_zeroed",
                "is false, so a restore would seat an adapter's contents as though they \
                 were a weight",
            ));
        }
        Ok(Some(Layout {
            backend,
            layout_revision,
            adapters_zeroed,
        }))
    }

    /// Whether a load on `backend` by this build reads this layout.
    pub fn check(&self, backend: &str) -> Result<(), Mismatch> {
        if self.backend != backend {
            return Err(Mismatch {
                field: "backend",
                artifact: self.backend.clone(),
                wanted: backend.to_string(),
            });
        }
        if self.layout_revision != LAYOUT_REVISION {
            return Err(Mismatch {
                field: "layout_revision",
                artifact: self.layout_revision.to_string(),
                wanted: LAYOUT_REVISION.to_string(),
            });
        }
        Ok(())
    }
}

/// What a serving artifact states of itself, as its writer writes it: the
/// layout its planes are in, and, for an import of a program's entry, the
/// entry and the program's digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Records {
    /// The backend layout its planes are in; none for a canonical artifact,
    /// each weight stored as its program declares it, which every backend
    /// lays out at load.
    pub layout: Option<Layout>,
    pub source: Option<Source>,
}

impl Records {
    /// The records of an artifact this build lays out for `backend`, of no
    /// entry.
    #[must_use]
    pub fn of(backend: &str) -> Records {
        Records {
            layout: Some(Layout::of(backend)),
            source: None,
        }
    }

    /// The records of a canonical artifact, of no entry: no backend layout.
    #[must_use]
    pub fn canonical() -> Records {
        Records {
            layout: None,
            source: None,
        }
    }

    /// These records, of an import of `entry`, its program's `digest` then.
    #[must_use]
    pub fn with_source(mut self, entry: &str, digest: &str) -> Records {
        self.source = Some(Source {
            entry: entry.to_string(),
            digest: digest.to_string(),
        });
        self
    }

    /// Each record, keyed as it is written among a file's attributes.
    #[must_use]
    pub fn encode(&self) -> Vec<(Value, Value)> {
        let mut records: Vec<(Value, Value)> = self.layout.iter().map(Layout::encode).collect();
        records.extend(self.source.as_ref().map(Source::encode));
        records
    }
}

/// The program entry a serving artifact was imported for, and the
/// program's digest then.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub entry: String,
    pub digest: String,
}

impl Source {
    /// The record, keyed as it is written among a file's attributes.
    #[must_use]
    pub fn encode(&self) -> (Value, Value) {
        (
            text(SOURCE),
            Value::Map(vec![
                (text("entry"), text(&self.entry)),
                (text("digest"), text(&self.digest)),
            ]),
        )
    }

    /// The provenance a file's `attributes` state, if any.
    pub fn decode(attributes: &Value) -> Result<Option<Source>, Error> {
        let Some(record) = attributes.get(SOURCE) else {
            return match attributes_key(attributes, SOURCE_FAMILY) {
                Some(key) => Err(Error::Unsupported(format!(
                    "the serving artifact states {key:?} and this build reads {SOURCE:?}; \
                     import it again rather than repairing it"
                ))),
                None => Ok(None),
            };
        };
        let field = |name: &str| match record.get(name) {
            Some(Value::Text(it)) => Ok(it.clone()),
            Some(_) => Err(malformed(SOURCE, name, "is not text")),
            None => Err(missing(SOURCE, name)),
        };
        Ok(Some(Source {
            entry: field("entry")?,
            digest: field("digest")?,
        }))
    }

    /// Whether the artifact serves under the entry `entry`, whose program's
    /// digest is now `digest`: another entry is refused by name; a program
    /// edited since the import serves, with a warning to say so.
    pub fn check(&self, entry: &str, digest: &str) -> Result<Option<String>, String> {
        if self.entry != entry {
            return Err(format!(
                "this artifact was imported for the entry `{}`, and this load serves \
                 `{entry}`: state `[model] spec = \"{}\"` to serve it",
                self.entry, self.entry
            ));
        }
        if !self.digest.is_empty() && self.digest != digest {
            return Ok(Some(format!(
                "the entry `{entry}` changed since this artifact was imported (its digest \
                 was {} and is {digest}); it serves, as every plane it reads is checked",
                self.digest
            )));
        }
        Ok(None)
    }
}

/// The key of a serving artifact's record this build does not read, if the
/// attributes state one.
fn stated(attributes: &Value) -> Option<&str> {
    attributes_key(attributes, LAYOUT_FAMILY).or_else(|| attributes_key(attributes, PROFILE_FAMILY))
}

fn attributes_key<'a>(attributes: &'a Value, family: &str) -> Option<&'a str> {
    let Value::Map(entries) = attributes else {
        return None;
    };
    entries.iter().find_map(|(key, _)| match key {
        Value::Text(key) if key.starts_with(family) => Some(key.as_str()),
        _ => None,
    })
}

/// Whether `key` is one of the records' keys, which no provenance string may
/// be written under.
#[must_use]
pub fn is_record_key(key: &str) -> bool {
    key.starts_with(LAYOUT_FAMILY) || key.starts_with(SOURCE_FAMILY)
}

fn missing(record: &str, field: &str) -> Error {
    Error::Checkpoint(format!(
        "the serving artifact's `{record}` carries no {field}, which it requires"
    ))
}

fn malformed(record: &str, field: &str, why: &str) -> Error {
    Error::Checkpoint(format!("the serving artifact's `{record}` {field} {why}"))
}

fn text(s: &str) -> Value {
    Value::Text(s.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attributes(entries: Vec<(Value, Value)>) -> Value {
        Value::Map(entries)
    }

    #[test]
    fn a_layout_reads_back_as_written() {
        let layout = Layout::of("cuda");
        let read = Layout::decode(&attributes(vec![layout.encode()])).unwrap();
        assert_eq!(read, Some(layout));
    }

    #[test]
    fn a_layout_serves_its_backend_at_this_revision_only() {
        let layout = Layout::of("cuda");
        assert_eq!(layout.check("cuda"), Ok(()));
        let other = layout.check("metal").unwrap_err();
        assert_eq!(other.field, "backend");
        assert!(other.refuse("a.zt").contains("\"metal\""), "{other}");
        let older = Layout {
            layout_revision: LAYOUT_REVISION + 1,
            ..Layout::of("cuda")
        };
        assert_eq!(older.check("cuda").unwrap_err().field, "layout_revision");
    }

    #[test]
    fn an_ordinary_checkpoint_states_no_layout() {
        assert_eq!(Layout::decode(&attributes(Vec::new())).unwrap(), None);
        let plain = attributes(vec![(text("license"), text("apache-2.0"))]);
        assert_eq!(Layout::decode(&plain).unwrap(), None);
    }

    #[test]
    fn an_artifact_of_the_older_stamp_is_imported_again() {
        let older = attributes(vec![(
            text("pie.serving/1"),
            Value::Map(vec![(text("backend"), text("cuda"))]),
        )]);
        let why = Layout::decode(&older).unwrap_err().to_string();
        assert!(
            why.contains("pie.serving/1") && why.contains("import it again"),
            "{why}"
        );
        let later = attributes(vec![(text("pie.layout/2"), Value::Map(Vec::new()))]);
        assert!(Layout::decode(&later).is_err());
    }

    #[test]
    fn a_layout_missing_a_field_or_holding_adapters_is_refused() {
        let without = attributes(vec![(
            text(LAYOUT),
            Value::Map(vec![(text("backend"), text("cuda"))]),
        )]);
        assert!(
            Layout::decode(&without)
                .unwrap_err()
                .to_string()
                .contains("layout_revision")
        );
        let adapters = Layout {
            adapters_zeroed: false,
            ..Layout::of("cuda")
        };
        let why = Layout::decode(&attributes(vec![adapters.encode()])).unwrap_err();
        assert!(why.to_string().contains("adapters_zeroed"), "{why}");
    }

    #[test]
    fn a_source_reads_back_and_refuses_another_entry_by_name() {
        let source = Source {
            entry: "qwen3_0p6b".to_string(),
            digest: "abc".to_string(),
        };
        let read = Source::decode(&attributes(vec![source.encode()])).unwrap();
        assert_eq!(read.as_ref(), Some(&source));
        assert_eq!(source.check("qwen3_0p6b", "abc"), Ok(None));
        let why = source.check("qwen3_1p7b", "abc").unwrap_err();
        assert!(why.contains("[model] spec = \"qwen3_0p6b\""), "{why}");
    }

    #[test]
    fn a_source_of_an_edited_program_warns_and_serves() {
        let source = Source {
            entry: "qwen3_0p6b".to_string(),
            digest: "abc".to_string(),
        };
        let warned = source.check("qwen3_0p6b", "def").unwrap();
        assert!(warned.is_some_and(|said| said.contains("changed")));
        let undigested = Source {
            digest: String::new(),
            ..source
        };
        assert_eq!(undigested.check("qwen3_0p6b", "def"), Ok(None));
    }

    #[test]
    fn no_source_is_stated_by_an_artifact_without_one() {
        let layout_only = attributes(vec![Layout::of("cuda").encode()]);
        assert_eq!(Source::decode(&layout_only).unwrap(), None);
    }
}
