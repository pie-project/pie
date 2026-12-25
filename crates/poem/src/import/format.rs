//! The ways a family's checkpoints are laid out, and the one a checkpoint is.
//!
//! A container (safetensors, GGUF, a diffusers pipeline) says nothing of how a
//! model's tensors are named or which configuration keys state its shape; a
//! family does. It lists its formats, each with what only its checkpoints hold
//! and the configuration a checkpoint of it states, and [`read_one`] reads a
//! checkpoint by the one format that recognizes it: none recognizing it, or
//! two, is a refusal, not a first-that-works.

use ztensor::format::cbor::Value;

use crate::import::Error;

pub use checkpoint::file::snapshot::{CHAT_TEMPLATE, CONFIG};

type Recognizes<'a> = Box<dyn Fn(&ztensor::Source) -> Result<bool, String> + 'a>;

/// A format that recognized a checkpoint: read already where reading was the
/// test of it, or still to read.
enum Recognized<'a, T> {
    Read(String, Result<T, Error>),
    ToRead(Format<'a, T>),
}

/// One way a family's checkpoints are laid out.
pub struct Format<'a, T> {
    name: String,
    recognizes: Option<Recognizes<'a>>,
    states: Vec<Stated>,
    read: Box<dyn FnOnce() -> Result<T, Error> + 'a>,
}

impl<'a, T> Format<'a, T> {
    /// The format `name`: a checkpoint `recognizes` holds is one of it, and
    /// `read` reads it. One it cannot tell of is refused with why.
    pub fn new(
        name: impl Into<String>,
        recognizes: impl Fn(&ztensor::Source) -> Result<bool, String> + 'a,
        read: impl FnOnce() -> Result<T, Error> + 'a,
    ) -> Format<'a, T> {
        Format {
            name: name.into(),
            recognizes: Some(Box::new(recognizes)),
            states: Vec::new(),
            read: Box::new(read),
        }
    }

    /// The format `name`, recognized by `read` reading a checkpoint: for a
    /// family whose formats share their names, so that reading is the only
    /// test of one. Two readings of a checkpoint still refuse it.
    pub fn reading(
        name: impl Into<String>,
        read: impl FnOnce() -> Result<T, Error> + 'a,
    ) -> Format<'a, T> {
        Format {
            name: name.into(),
            recognizes: None,
            states: Vec::new(),
            read: Box::new(read),
        }
    }

    /// What a checkpoint of this format states of the model it holds: a
    /// checkpoint stating another value is another model's.
    #[must_use]
    pub fn stating(mut self, states: impl IntoIterator<Item = Stated>) -> Format<'a, T> {
        self.states.extend(states);
        self
    }
}

/// What a checkpoint states at `key`, and what the model is built with.
#[derive(Clone, Debug, PartialEq)]
pub struct Stated {
    pub key: Key,
    pub want: Want,
}

/// What a statement has to be for the model to be the checkpoint's.
#[derive(Clone, Debug, PartialEq)]
pub enum Want {
    Number(f64),
    AtLeast(f64),
    /// These numbers, in any order; one alone is that number.
    Numbers(Vec<f64>),
    Text(String),
    /// A text holding each of `has` and none of `lacks`: a chat template told
    /// by the words its format turns on.
    Wording {
        has: Vec<String>,
        lacks: Vec<String>,
    },
    /// Nothing: a checkpoint stating anything there is another model's.
    Nothing,
}

/// Where a checkpoint states a value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Key {
    /// A dotted path into the snapshot's configuration (`config.json`, or a
    /// pipeline's per-component configurations under their prefix), read in a
    /// GGUF at the key its header states the same under ([`GGUF_KEYS`]); else
    /// into what else a snapshot states (`generation_config.eos_token_id`,
    /// `chat_template`), or a container attribute's own name.
    Config(String),
    /// A top-level attribute of the container (a GGUF metadata key).
    Attribute(String),
}

/// Under what key a GGUF's header states what a configuration states at a
/// path, `*` the `general.architecture` it names.
const GGUF_KEYS: &[(&str, &str)] = &[
    ("rope_theta", "*.rope.freq_base"),
    ("rope_parameters.rope_theta", "*.rope.freq_base"),
    ("max_position_embeddings", "*.context_length"),
    ("num_hidden_layers", "*.block_count"),
    ("rms_norm_eps", "*.attention.layer_norm_rms_epsilon"),
    ("sliding_window", "*.attention.sliding_window"),
    (CHAT_TEMPLATE, "tokenizer.chat_template"),
];

/// The configuration value at `path` must be `want`.
pub fn config(path: impl Into<String>, want: impl Into<f64>) -> Stated {
    Stated {
        key: Key::Config(path.into()),
        want: Want::Number(want.into()),
    }
}

/// The container attribute `key` must be `want`.
pub fn attribute(key: impl Into<String>, want: impl Into<f64>) -> Stated {
    Stated {
        key: Key::Attribute(key.into()),
        want: Want::Number(want.into()),
    }
}

impl Stated {
    /// A depth or a bank's breadth: the checkpoint may hold more than the
    /// model reads, since a miniature reads a prefix of its whole model's layers
    /// or experts; fewer is another model's.
    #[must_use]
    pub fn or_deeper(mut self) -> Stated {
        if let Want::Number(n) = self.want {
            self.want = Want::AtLeast(n);
        }
        self
    }

    /// Whether no checkpoint stating something here agrees with both.
    #[must_use]
    pub fn excludes(&self, other: &Stated) -> bool {
        use Want::{Nothing, Number, Numbers, Text, Wording};
        self.key == other.key
            && match (&self.want, &other.want) {
                (Number(a), Number(b)) => !same(*a, *b),
                (Numbers(a), Numbers(b)) => !alike(a, b),
                (Numbers(many), Number(one)) | (Number(one), Numbers(many)) => {
                    !alike(many, &[*one])
                }
                (Text(a), Text(b)) => a != b,
                (Text(text), Wording { has, lacks }) | (Wording { has, lacks }, Text(text)) => {
                    lacks.iter().any(|w| text.contains(w.as_str()))
                        || !has.iter().all(|w| text.contains(w.as_str()))
                }
                (Nothing, Nothing) => false,
                (Nothing, _) | (_, Nothing) => true,
                (Wording { has, lacks }, Wording { has: h, lacks: l }) => {
                    has.iter().any(|w| l.contains(w)) || h.iter().any(|w| lacks.contains(w))
                }
                _ => false,
            }
    }
}

/// Reads `src` as `family` by the one of `formats` that recognizes it, once the
/// configuration it states agrees with the model's.
pub fn read_one<T>(
    family: &str,
    src: &ztensor::Source,
    formats: Vec<Format<'_, T>>,
) -> Result<T, Error> {
    let annotate = |format: &str, why: Error| match why {
        Error::Illegible { name, detail } => Error::Illegible {
            name,
            detail: format!("as {format}, {detail}"),
        },
        other => other,
    };
    let names: Vec<String> = formats.iter().map(|f| f.name.clone()).collect();
    let mut refusals: Vec<String> = Vec::new();
    let mut recognized: Vec<Recognized<'_, T>> = Vec::new();
    for format in formats {
        match &format.recognizes {
            Some(recognizes) => {
                let holds = recognizes(src).map_err(|why| Error::Illegible {
                    name: family.to_string(),
                    detail: format!("whether it is {} cannot be told: {why}", format.name),
                })?;
                if holds {
                    recognized.push(Recognized::ToRead(format));
                }
            }
            None => {
                let Format {
                    name, states, read, ..
                } = format;
                match agrees(src, &states) {
                    Err(detail) => refusals.push(format!("as {name}, {detail}")),
                    Ok(()) => match read() {
                        Ok(read) => recognized.push(Recognized::Read(name, Ok(read))),
                        Err(why) => refusals.push(format!("as {name}, {why}")),
                    },
                }
            }
        }
    }
    match recognized.len() {
        0 => Err(Error::Illegible {
            name: family.to_string(),
            detail: if refusals.is_empty() {
                format!(
                    "no format of `{family}` recognizes this checkpoint; it reads {}",
                    names.join(", ")
                )
            } else {
                format!(
                    "no format of `{family}` reads this checkpoint — {}",
                    refusals.join("; ")
                )
            },
        }),
        1 => match recognized.remove(0) {
            Recognized::Read(_, read) => read,
            Recognized::ToRead(format) => {
                agrees(src, &format.states).map_err(|detail| Error::Illegible {
                    name: family.to_string(),
                    detail: format!("as {}, {detail}", format.name),
                })?;
                let name = format.name;
                (format.read)().map_err(|why| annotate(&name, why))
            }
        },
        _ => Err(Error::Illegible {
            name: family.to_string(),
            detail: format!(
                "{} all recognize this checkpoint; a format recognizes what only its \
                 checkpoints hold",
                recognized
                    .iter()
                    .map(|r| match r {
                        Recognized::Read(name, _) => name.as_str(),
                        Recognized::ToRead(format) => format.name.as_str(),
                    })
                    .collect::<Vec<_>>()
                    .join(" and ")
            ),
        }),
    }
}

/// Whether every value `states` names that `src` states is the one wanted; a
/// value the checkpoint does not state is not held against it.
fn agrees(src: &ztensor::Source, states: &[Stated]) -> Result<(), String> {
    for Stated { key, want } in states {
        let Some((found, spelled)) = found(src, key) else {
            continue;
        };
        let differs = |found: &dyn std::fmt::Display, want: &dyn std::fmt::Display| {
            Err(format!(
                "the checkpoint states {spelled} as {found} and this model is built for {want}"
            ))
        };
        if let (Want::Number(_) | Want::Numbers(_), Value::Array(items)) = (want, found) {
            let found: Vec<f64> = items.iter().filter_map(number).collect();
            let want = match want {
                Want::Numbers(want) => want.clone(),
                Want::Number(want) => vec![*want],
                _ => unreachable!("matched above"),
            };
            if !alike(&found, &want) {
                return differs(&format!("{found:?}"), &format!("{want:?}"));
            }
            continue;
        }
        match (want, number(found), found.as_text()) {
            (Want::Numbers(want), Some(found), _) if !alike(want, &[found]) => {
                return differs(&found, &format!("{want:?}"));
            }
            (Want::Number(want), Some(found), _) if !same(found, *want) => {
                return differs(&found, want);
            }
            (Want::AtLeast(want), Some(found), _) if found < *want => {
                return differs(&found, &format!("{want} or more"));
            }
            (Want::Text(want), _, Some(found)) if found != want => {
                return differs(&format!("`{found}`"), &format!("`{want}`"));
            }
            (Want::Wording { has, lacks }, _, Some(found)) => {
                let off = (has.iter().find(|w| !found.contains(w.as_str())))
                    .map(|w| ("has not", w))
                    .or_else(|| {
                        let held = lacks.iter().find(|w| found.contains(w.as_str()))?;
                        Some(("has", held))
                    });
                if let Some((how, words)) = off {
                    return Err(format!(
                        "{spelled} {how} {words:?}, which tells this model's from another's"
                    ));
                }
            }
            (Want::Nothing, Some(_), _) | (Want::Nothing, _, Some(_)) => {
                return Err(format!(
                    "the checkpoint states {spelled}, and this model's states none"
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

/// What `src` states at `key`, and how a refusal spells where.
fn found<'s>(src: &'s ztensor::Source, key: &Key) -> Option<(&'s Value, String)> {
    let attributes = src.attributes()?;
    let own = |key: &str| Some((attributes.get(key)?, format!("its `{key}`")));
    let path = match key {
        Key::Attribute(key) => return own(key),
        Key::Config(path) => path,
    };
    if let Some(value) = attributes.get(CONFIG).and_then(|c| at_path(c, path)) {
        return Some((value, format!("its configuration's `{path}`")));
    }
    let header = GGUF_KEYS
        .iter()
        .find(|(known, _)| known == path)
        .and_then(|(_, key)| match key.strip_prefix('*') {
            Some(rest) => {
                let architecture = attributes.get("general.architecture")?.as_text()?;
                own(&format!("{architecture}{rest}"))
            }
            None => own(key),
        });
    header.or_else(|| own(path)).or_else(|| {
        let (file, path) = path.split_once('.')?;
        let value = at_path(attributes.get(file)?, path)?;
        Some((value, format!("its {file}'s `{path}`")))
    })
}

/// The number `src`'s configuration states at the dotted `path`, if it states one.
#[must_use]
pub fn stated(src: &ztensor::Source, path: &str) -> Option<f64> {
    src.attributes()
        .and_then(|a| a.get(CONFIG))
        .and_then(|c| at_path(c, path))
        .and_then(number)
}

fn at_path<'v>(value: &'v Value, path: &str) -> Option<&'v Value> {
    path.split('.').try_fold(value, |at, key| at.get(key))
}

fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Uint(n) => Some(*n as f64),
        Value::Nint(n) => Some(-1.0 - *n as f64),
        Value::Float(x) => Some(*x),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
}

/// Whether `a` and `b` are the same numbers, in any order.
fn alike(a: &[f64], b: &[f64]) -> bool {
    let within = |a: &[f64], b: &[f64]| a.iter().all(|a| b.iter().any(|b| same(*a, *b)));
    within(a, b) && within(b, a)
}

fn same(found: f64, want: f64) -> bool {
    found == want || (found - want).abs() <= 1e-6 * want.abs().max(found.abs())
}
