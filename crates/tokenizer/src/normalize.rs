//! A tokenizer's normalizer as a list of steps, each Hugging Face's
//! `tokenizers` normalizer of the same name: run in order over each span of
//! text between added tokens, before the pre-tokenizer.

use anyhow::{Context, Result, bail, ensure};
use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

/// One normalizer step.
pub(crate) enum Step {
    Lowercase,
    Nfc,
    Nfkc,
    /// Every match of `pattern` replaced by `content`.
    Replace {
        pattern: Pattern,
        content: String,
    },
    /// Whitespace trimmed from either end.
    Strip {
        left: bool,
        right: bool,
    },
    /// SentencePiece's precompiled character map (`nmt_nfkc` and the like),
    /// kept with the bytes it was read from.
    Precompiled {
        charsmap: Vec<u8>,
        map: spm_precompiled::Precompiled,
    },
    /// The same map as SentencePiece itself applies it: from each place, what
    /// its longest key there is written as.
    Charsmap(Charsmap),
}

/// A SentencePiece character map: a double-array trie of keys, each leading to
/// where what it is written as lies in a text of NUL-ended entries. Its bytes
/// may be anyone's: what leads outside it matches nothing.
pub(crate) struct Charsmap {
    bytes: Vec<u8>,
    units: Vec<u32>,
    written: String,
}

impl Charsmap {
    pub(crate) fn read(bytes: Vec<u8>) -> Result<Self> {
        let (size, rest) = bytes
            .split_first_chunk::<4>()
            .context("a character map opens with its trie's size")?;
        let size = u32::from_le_bytes(*size) as usize;
        ensure!(
            size > 0 && size.is_multiple_of(4) && size <= rest.len(),
            "a character map of {} bytes states a trie of {size}",
            bytes.len()
        );
        let (trie, written) = rest.split_at(size);
        let units = (trie.as_chunks::<4>().0.iter())
            .map(|unit| u32::from_le_bytes(*unit))
            .collect();
        let written = std::str::from_utf8(written)
            .context("a character map writes text")?
            .to_string();
        Ok(Self {
            units,
            written,
            bytes,
        })
    }

    /// The longest key `text` begins with: its length, and what it is
    /// written as.
    fn longest(&self, text: &str) -> Option<(usize, &str)> {
        let offset = |unit: u32| (unit >> 10) << ((unit & (1 << 9)) >> 6);
        let mut at = offset(*self.units.first()?);
        let mut found = None;
        for (i, &byte) in text.as_bytes().iter().enumerate() {
            at ^= u32::from(byte);
            let Some(&unit) = self.units.get(at as usize) else {
                break;
            };
            if unit & ((1 << 31) | 0xff) != u32::from(byte) {
                break;
            }
            at ^= offset(unit);
            if unit & (1 << 8) != 0 && text.is_char_boundary(i + 1) {
                let leaf = self.units.get(at as usize).map(|leaf| leaf & !(1 << 31));
                let entry = leaf.and_then(|from| self.written.get(from as usize..));
                let entry = entry.map(|entry| entry.split('\0').next().unwrap_or(entry));
                found = entry.map(|entry| (i + 1, entry)).or(found);
            }
        }
        found
    }

    pub(crate) fn apply(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(c) = rest.chars().next() {
            let (taken, written) =
                (self.longest(rest)).unwrap_or_else(|| (c.len_utf8(), &rest[..c.len_utf8()]));
            out.push_str(written);
            rest = &rest[taken..];
        }
        out
    }
}

pub(crate) enum Pattern {
    Literal(String),
    Regex(fancy_regex::Regex),
}

impl std::fmt::Debug for Step {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.describe())
    }
}

impl Step {
    fn apply(&self, text: String) -> String {
        match self {
            Self::Lowercase => text.to_lowercase(),
            Self::Nfc => text.nfc().collect(),
            Self::Nfkc => text.nfkc().collect(),
            Self::Replace {
                pattern: Pattern::Literal(from),
                content,
            } => text.replace(from.as_str(), content),
            Self::Replace {
                pattern: Pattern::Regex(regex),
                content,
            } => regex.replace_all(&text, content.as_str()).into_owned(),
            Self::Strip { left, right } => {
                let mut s = text.as_str();
                if *left {
                    s = s.trim_start();
                }
                if *right {
                    s = s.trim_end();
                }
                s.to_string()
            }
            Self::Precompiled { map, .. } => map.normalize_string(&text),
            Self::Charsmap(map) => map.apply(&text),
        }
    }

    pub(crate) fn describe(&self) -> StepDescriptor {
        match self {
            Self::Lowercase => StepDescriptor::Lowercase,
            Self::Nfc => StepDescriptor::Nfc,
            Self::Nfkc => StepDescriptor::Nfkc,
            Self::Replace { pattern, content } => match pattern {
                Pattern::Literal(from) => StepDescriptor::Replace {
                    literal: Some(from.clone()),
                    regex: None,
                    content: content.clone(),
                },
                Pattern::Regex(regex) => StepDescriptor::Replace {
                    literal: None,
                    regex: Some(regex.as_str().to_string()),
                    content: content.clone(),
                },
            },
            Self::Strip { left, right } => StepDescriptor::Strip {
                left: *left,
                right: *right,
            },
            Self::Precompiled { charsmap, .. } => StepDescriptor::Precompiled {
                charsmap: BASE64_STANDARD.encode(charsmap),
            },
            Self::Charsmap(map) => StepDescriptor::Charsmap {
                charsmap: BASE64_STANDARD.encode(&map.bytes),
            },
        }
    }

    pub(crate) fn rebuild(descriptor: &StepDescriptor) -> Result<Self> {
        Ok(match descriptor {
            StepDescriptor::Lowercase => Self::Lowercase,
            StepDescriptor::Nfc => Self::Nfc,
            StepDescriptor::Nfkc => Self::Nfkc,
            StepDescriptor::Replace {
                literal,
                regex,
                content,
            } => Self::Replace {
                pattern: match (literal, regex) {
                    (Some(from), None) => Pattern::Literal(from.clone()),
                    (None, Some(regex)) => Pattern::Regex(compile(regex)?),
                    _ => bail!("a Replace step states one literal or one regex"),
                },
                content: content.clone(),
            },
            StepDescriptor::Strip { left, right } => Self::Strip {
                left: *left,
                right: *right,
            },
            StepDescriptor::Precompiled { charsmap } => {
                let charsmap = BASE64_STANDARD
                    .decode(charsmap)
                    .context("a precompiled character map is base64")?;
                precompiled(charsmap)?
            }
            StepDescriptor::Charsmap { charsmap } => {
                let charsmap = BASE64_STANDARD
                    .decode(charsmap)
                    .context("a character map is base64")?;
                Self::Charsmap(Charsmap::read(charsmap)?)
            }
        })
    }
}

/// A step as plain data, for a baked tokenizer's descriptor.
#[derive(Serialize, Deserialize, Debug, PartialEq, Eq, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum StepDescriptor {
    Lowercase,
    Nfc,
    Nfkc,
    Replace {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        literal: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        regex: Option<String>,
        content: String,
    },
    Strip {
        left: bool,
        right: bool,
    },
    Precompiled {
        charsmap: String,
    },
    Charsmap {
        charsmap: String,
    },
}

fn compile(regex: &str) -> Result<fancy_regex::Regex> {
    fancy_regex::Regex::new(regex)
        .with_context(|| format!("compiling the normalizer regex {regex:?}"))
}

fn precompiled(charsmap: Vec<u8>) -> Result<Step> {
    let map = spm_precompiled::Precompiled::from(&charsmap)
        .map_err(|why| anyhow::anyhow!("reading a precompiled character map: {why:?}"))?;
    Ok(Step::Precompiled { charsmap, map })
}

/// `text` after each of `steps` in turn.
pub(crate) fn normalize(steps: &[Step], text: &str) -> String {
    steps
        .iter()
        .fold(text.to_string(), |text, step| step.apply(text))
}

/// The steps a `tokenizer.json`'s `normalizer` node states: none, one, or a
/// `Sequence` of them. A precompiled map with no bytes is no step.
pub(crate) fn steps_of(node: Option<&serde_json::Value>) -> Result<Vec<Step>> {
    let Some(node) = node.filter(|node| !node.is_null()) else {
        return Ok(Vec::new());
    };
    let kind = node
        .get("type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    if kind == "Sequence" {
        let children = node
            .get("normalizers")
            .and_then(serde_json::Value::as_array)
            .context("a Sequence normalizer lists its `normalizers`")?;
        let mut steps = Vec::with_capacity(children.len());
        for child in children {
            steps.extend(steps_of(Some(child))?);
        }
        return Ok(steps);
    }
    let text = |key: &str| node.get(key).and_then(serde_json::Value::as_str);
    let flag = |key: &str| node.get(key).and_then(serde_json::Value::as_bool);
    Ok(match kind {
        "Lowercase" => vec![Step::Lowercase],
        "NFC" => vec![Step::Nfc],
        "NFKC" => vec![Step::Nfkc],
        "Replace" => {
            let pattern = node
                .get("pattern")
                .context("a Replace states its `pattern`")?;
            let pattern = match (
                pattern.get("String").and_then(serde_json::Value::as_str),
                pattern.get("Regex").and_then(serde_json::Value::as_str),
            ) {
                (Some(from), None) => Pattern::Literal(from.to_string()),
                (None, Some(regex)) => Pattern::Regex(compile(regex)?),
                _ => bail!("a Replace's `pattern` is one `String` or one `Regex`"),
            };
            let content = text("content").context("a Replace states its `content`")?;
            vec![Step::Replace {
                pattern,
                content: content.to_string(),
            }]
        }
        "Strip" => vec![Step::Strip {
            left: flag("strip_left").unwrap_or(true),
            right: flag("strip_right").unwrap_or(true),
        }],
        "Precompiled" => {
            let charsmap = text("precompiled_charsmap").unwrap_or("");
            if charsmap.is_empty() {
                Vec::new()
            } else {
                let charsmap = BASE64_STANDARD
                    .decode(charsmap)
                    .context("a precompiled character map is base64")?;
                ensure!(!charsmap.is_empty(), "an empty precompiled character map");
                vec![precompiled(charsmap)?]
            }
        }
        other => bail!("unsupported normalizer: {other:?}"),
    })
}
