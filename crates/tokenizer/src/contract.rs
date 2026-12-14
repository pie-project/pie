use serde_json::Value;

use crate::Tokenizer;
use crate::loader::{QWEN_SPLITS, QWEN2_SPLIT_REGEX, QWEN35_SPLIT_REGEX};

/// Marker tokens the vocabulary must hold, and markers pinned at an id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Contract {
    pub markers: Vec<Vec<String>>,
    pub pinned: Vec<(String, u32)>,
    pub split: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    Split(String, String),
    Missing {
        marker: String,
    },
    Displaced {
        marker: String,
        want: u32,
        found: u32,
    },
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Split(want, found) => write!(f, "expected split {want:?}, found {found:?}"),
            Self::Missing { marker } => write!(
                f,
                "the serving row reads a `{marker}` token and this artifact's \
                 tokenizer spells no such token; the row and the checkpoint \
                 are not each other's"
            ),
            Self::Displaced {
                marker,
                want,
                found,
            } => write!(
                f,
                "the serving row pins `{marker}` at id {want} and this \
                 artifact's tokenizer holds it at {found}; a pinned marker \
                 selects a reading of the artifact, and this artifact answers \
                 a different one"
            ),
        }
    }
}

impl std::error::Error for Fault {}

impl Contract {
    fn legacy_split(&self, found: Option<&str>, allow_old: bool) -> Result<bool, Fault> {
        self.split.as_deref().map_or(Ok(false), |want| {
            let named = QWEN_SPLITS.into_iter().find(|(name, _)| *name == want);
            match (named, found) {
                (Some((_, expected)), Some(found)) if expected == found => Ok(false),
                (Some((_, QWEN35_SPLIT_REGEX)), Some(QWEN2_SPLIT_REGEX)) if allow_old => Ok(true),
                _ => Err(Fault::Split(want.into(), found.unwrap_or("none").into())),
            }
        })
    }

    pub fn repair_split(&self, split: &mut Value) -> Result<bool, Fault> {
        let changed = self.legacy_split(split.as_str(), true)?;
        if changed {
            *split = QWEN35_SPLIT_REGEX.into();
        }
        Ok(changed)
    }

    pub fn repair_descriptor(&self, bytes: &[u8]) -> anyhow::Result<Option<Vec<u8>>> {
        if self.split.is_none() {
            return Ok(None);
        }
        let mut descriptor: Value = serde_json::from_slice(bytes)?;
        let byte_level = descriptor["pipeline"]["kind"] == "byte_level_regex";
        let pattern = match descriptor.pointer_mut("/pipeline/splitters") {
            Some(Value::Array(parts)) if byte_level && parts.len() == 1 => &mut parts[0],
            _ => &mut Value::Null,
        };
        self.repair_split(pattern)?
            .then(|| serde_json::to_vec(&descriptor).map_err(Into::into))
            .transpose()
    }

    pub fn verify(&self, tokenizer: &Tokenizer) -> Result<(), Fault> {
        self.legacy_split(tokenizer.split_regex(), false)?;
        self.verify_markers(tokenizer)
    }

    pub fn verify_for_load(&self, tokenizer: &Tokenizer, model_id: &str) -> Result<(), Fault> {
        let legacy = self.legacy_split(tokenizer.split_regex(), true)?;
        self.verify_markers(tokenizer)?;
        if legacy {
            tracing::warn!(
                "{model_id} uses an old tokenizer split. Thai/Hindi combining marks may tokenize wrongly until it is re-imported."
            );
        }
        Ok(())
    }

    fn verify_markers(&self, tokenizer: &Tokenizer) -> Result<(), Fault> {
        for group in &self.markers {
            for marker in group {
                if tokenizer.token_to_id(marker).is_none() {
                    return Err(Fault::Missing {
                        marker: marker.clone(),
                    });
                }
            }
        }
        for (marker, want) in &self.pinned {
            match tokenizer.token_to_id(marker) {
                None => {
                    return Err(Fault::Missing {
                        marker: marker.clone(),
                    });
                }
                Some(found) if found != *want => {
                    return Err(Fault::Displaced {
                        marker: marker.clone(),
                        want: *want,
                        found,
                    });
                }
                Some(_) => {}
            }
        }
        Ok(())
    }
}
