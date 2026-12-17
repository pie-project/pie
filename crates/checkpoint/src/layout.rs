//! What a `.zt` serving artifact says of itself: the architecture and
//! arguments it was imported for (`pie.source/2`), which a boot checks
//! against the ones it serves. Its planes are laid out for no backend:
//! whether it serves a trace is the trace's planes to say, as a load lays
//! each out and checks it by name, shape and dtype.

use std::collections::BTreeMap;

use ztensor::format::cbor::Value;

use crate::error::Error;

/// Every revision of the backend layout record an older import wrote
/// starts so: such an artifact is imported again.
pub const LAYOUT_FAMILY: &str = "pie.layout/";

/// The stamp an older import still wrote before the layout record.
const SERVING_FAMILY: &str = "pie.serving/";

/// The key the provenance record is written under.
pub const SOURCE: &str = "pie.source/2";

/// Every revision of the provenance record's key starts so.
pub const SOURCE_FAMILY: &str = "pie.source/";

/// What a serving artifact states of itself, as its writer writes it: for
/// an import of an architecture, its file, arguments and digest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Records {
    pub source: Option<Source>,
}

impl Records {
    /// The records of an artifact of no architecture: each weight stored as
    /// its program declares it, which every backend lays out at load.
    #[must_use]
    pub fn canonical() -> Records {
        Records::default()
    }

    /// Whether a file's `attributes` state the backend layout an older
    /// import wrote, which no load of this build reads: such an artifact is
    /// imported again.
    pub fn refuse_a_layout(attributes: &Value) -> Result<(), Error> {
        match attributes_key(attributes, LAYOUT_FAMILY)
            .or_else(|| attributes_key(attributes, SERVING_FAMILY))
        {
            Some(key) => Err(Error::Unsupported(format!(
                "the serving artifact states {key:?}, a backend layout an older import wrote; \
                 its planes are laid out for one backend, and a load lays each out itself \
                 now. Import it again rather than repairing it"
            ))),
            None => Ok(()),
        }
    }

    /// These records, of an import of the architecture file `arch` under
    /// `args` (each value its TOML literal), its program's `digest` then.
    #[must_use]
    pub fn with_source(mut self, arch: &str, args: &Args, digest: &str) -> Records {
        self.source = Some(Source {
            arch: arch.to_string(),
            args: args.clone(),
            digest: digest.to_string(),
        });
        self
    }

    /// Each record, keyed as it is written among a file's attributes.
    #[must_use]
    pub fn encode(&self) -> Vec<(Value, Value)> {
        self.source.iter().map(Source::encode).collect()
    }
}

/// An architecture's arguments, each value its TOML literal (`"4b"`, `2`,
/// `false`), by name.
pub type Args = BTreeMap<String, String>;

/// The arguments a source records that an import does not read: the served
/// ones may differ.
const SERVED_ONLY: [&str; 1] = ["kv_dtype"];

/// The architecture a serving artifact was imported for: its file
/// (`qwen35.poem`), the arguments it was imported under, and the program's
/// digest then.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub arch: String,
    pub args: Args,
    pub digest: String,
}

impl Source {
    /// The record, keyed as it is written among a file's attributes.
    #[must_use]
    pub fn encode(&self) -> (Value, Value) {
        (
            text(SOURCE),
            Value::Map(vec![
                (text("arch"), text(&self.arch)),
                (
                    text("args"),
                    Value::Map(
                        self.args
                            .iter()
                            .map(|(key, value)| (text(key), text(value)))
                            .collect(),
                    ),
                ),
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
        let args = match record.get("args") {
            Some(Value::Map(entries)) => entries
                .iter()
                .map(|(key, value)| match (key, value) {
                    (Value::Text(key), Value::Text(value)) => Ok((key.clone(), value.clone())),
                    _ => Err(malformed(SOURCE, "args", "is not a map of text to text")),
                })
                .collect::<Result<Args, Error>>()?,
            Some(_) => return Err(malformed(SOURCE, "args", "is not a map")),
            None => return Err(missing(SOURCE, "args")),
        };
        Ok(Some(Source {
            arch: field("arch")?,
            args,
            digest: field("digest")?,
        }))
    }

    /// Whether the artifact serves as the architecture file `arch` under
    /// `args`, whose program's digest is now `digest`: another architecture,
    /// or arguments the import read differently, are refused by name; a
    /// program edited since the import serves, with a warning to say so.
    pub fn check(&self, arch: &str, args: &Args, digest: &str) -> Result<Option<String>, String> {
        if self.arch != arch {
            return Err(format!(
                "this artifact was imported for `--arch {}`, and this boot serves `{arch}`",
                self.arch
            ));
        }
        let read = |args: &Args| -> Args {
            args.iter()
                .filter(|(key, _)| !SERVED_ONLY.contains(&key.as_str()))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect()
        };
        let (imported, served) = (read(&self.args), read(args));
        if imported != served {
            let spelled = |args: &Args| {
                args.iter()
                    .map(|(key, value)| format!("-a {key}={value}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            return Err(format!(
                "this artifact was imported for `--arch {arch}` under `{}`, and this boot \
                 serves it under `{}`: state the arguments it was imported under",
                spelled(&imported),
                spelled(&served),
            ));
        }
        if !self.digest.is_empty() && self.digest != digest {
            return Ok(Some(format!(
                "`{arch}` changed since this artifact was imported (its digest was {} and \
                 is {digest}); it serves, as every plane it reads is checked",
                self.digest
            )));
        }
        Ok(None)
    }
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
    key.starts_with(LAYOUT_FAMILY)
        || key.starts_with(SERVING_FAMILY)
        || key.starts_with(SOURCE_FAMILY)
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
    fn an_artifact_an_older_import_laid_out_is_imported_again() {
        assert!(Records::refuse_a_layout(&attributes(Vec::new())).is_ok());
        let plain = attributes(vec![(text("license"), text("apache-2.0"))]);
        assert!(Records::refuse_a_layout(&plain).is_ok());
        for key in ["pie.layout/1", "pie.serving/1"] {
            let laid = attributes(vec![(
                text(key),
                Value::Map(vec![(text("backend"), text("cuda"))]),
            )]);
            let why = Records::refuse_a_layout(&laid).unwrap_err().to_string();
            assert!(
                why.contains(key) && why.contains("Import it again"),
                "{why}"
            );
        }
    }

    fn qwen35_4b() -> Source {
        Source {
            arch: "qwen35.poem".to_string(),
            args: Args::from([
                ("size".to_string(), "\"4b\"".to_string()),
                ("kv_dtype".to_string(), "\"bf16\"".to_string()),
            ]),
            digest: "abc".to_string(),
        }
    }

    #[test]
    fn a_source_reads_back_and_refuses_another_arch_or_args_by_name() {
        let source = qwen35_4b();
        let read = Source::decode(&attributes(vec![source.encode()])).unwrap();
        assert_eq!(read.as_ref(), Some(&source));
        assert_eq!(source.check("qwen35.poem", &source.args, "abc"), Ok(None));
        let why = source
            .check("llama3.poem", &source.args, "abc")
            .unwrap_err();
        assert!(why.contains("--arch qwen35.poem"), "{why}");
        let other = Args::from([("size".to_string(), "\"9b\"".to_string())]);
        let why = source.check("qwen35.poem", &other, "abc").unwrap_err();
        assert!(
            why.contains("-a size=\"4b\"") && why.contains("-a size=\"9b\""),
            "{why}"
        );
        // The kv dtype is the boot's to choose.
        let e4m3 = Args::from([
            ("size".to_string(), "\"4b\"".to_string()),
            ("kv_dtype".to_string(), "\"e4m3\"".to_string()),
        ]);
        assert_eq!(source.check("qwen35.poem", &e4m3, "abc"), Ok(None));
    }

    #[test]
    fn a_source_of_an_edited_program_warns_and_serves() {
        let source = qwen35_4b();
        let warned = source.check("qwen35.poem", &source.args, "def").unwrap();
        assert!(warned.is_some_and(|said| said.contains("changed")));
        let undigested = Source {
            digest: String::new(),
            ..source
        };
        assert_eq!(
            undigested.check("qwen35.poem", &undigested.args, "def"),
            Ok(None)
        );
    }

    #[test]
    fn a_source_of_the_older_entry_record_is_imported_again() {
        let older = Value::Map(vec![(
            text("pie.source/1"),
            Value::Map(vec![
                (text("entry"), text("qwen3_0p6b")),
                (text("digest"), text("abc")),
            ]),
        )]);
        let why = Source::decode(&older).unwrap_err().to_string();
        assert!(why.contains("import it again"), "{why}");
    }

    #[test]
    fn no_source_is_stated_by_an_artifact_without_one() {
        let plain = attributes(vec![(text("license"), text("apache-2.0"))]);
        assert_eq!(Source::decode(&plain).unwrap(), None);
    }
}
