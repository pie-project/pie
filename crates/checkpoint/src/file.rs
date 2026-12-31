#[cfg(feature = "import")]
pub mod diffusers;
pub mod emit;
pub mod formats;
mod lanes;
pub mod read;
pub mod serve;
pub mod snapshot;
pub mod write;
pub mod zt;

pub use zt::{encoding_of, plane_in, typed_factors};

/// The first of `names`, a checkpoint's tensors, that is a scale of the weight
/// stored as `codes`: a tensor of its own that is called one (`X.scale_weight`
/// or `X.weight_scale_inv` beside `X.weight`). What tells codes some factor
/// scales from plain float8, whose bare values are the weight's, for the
/// planner and for an importer's library alike.
pub fn scale_beside<'a>(names: impl IntoIterator<Item = &'a str>, codes: &str) -> Option<&'a str> {
    let module = codes.strip_suffix(".weight");
    names.into_iter().find(|name| {
        let own = name.strip_prefix(codes).or_else(|| {
            let leaf = name.strip_prefix(module?)?.strip_prefix('.')?;
            (!leaf.contains('.')).then_some(leaf)
        });
        own.is_some_and(|own| own.contains("scale"))
    })
}

use crate::types::{CheckpointFormat, Encoding, FileId, TensorId};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Metadata {
    pub files: Vec<File>,
    pub tensors: Vec<RawTensor>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Attributes {
    by_key: std::collections::BTreeMap<String, Attribute>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Attribute {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    Aggregate,
}

impl Attributes {
    #[must_use]
    pub fn from_pairs(pairs: impl IntoIterator<Item = (String, Attribute)>) -> Self {
        Self {
            by_key: pairs.into_iter().collect(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Attribute> {
        self.by_key.get(key)
    }

    #[must_use]
    pub fn text(&self, key: &str) -> Option<&str> {
        match self.by_key.get(key)? {
            Attribute::Text(value) => Some(value),
            _ => None,
        }
    }

    #[must_use]
    pub fn architecture(&self) -> Option<&str> {
        self.text("general.architecture")
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        let map: serde_json::Map<String, serde_json::Value> = self
            .by_key
            .iter()
            .map(|(key, value)| {
                let value = match value {
                    Attribute::Uint(n) => (*n).into(),
                    Attribute::Int(n) => (*n).into(),
                    Attribute::Float(n) => serde_json::Number::from_f64(*n)
                        .map_or(serde_json::Value::Null, serde_json::Value::Number),
                    Attribute::Bool(b) => (*b).into(),
                    Attribute::Text(s) => s.clone().into(),
                    Attribute::Aggregate => serde_json::Value::Null,
                };
                (key.clone(), value)
            })
            .collect();
        serde_json::Value::Object(map).to_string()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TokenizerTables {
    pub model: String,
    pub pre: Option<String>,
    pub tokens: Vec<String>,
    pub token_types: Vec<i64>,
    pub merges: Vec<String>,
    pub scores: Vec<f64>,
}

impl TokenizerTables {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct File {
    pub id: FileId,
    pub path: String,
    pub size_bytes: u64,
    pub format: CheckpointFormat,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawTensor {
    pub id: TensorId,
    pub name: String,
    pub file_id: FileId,
    pub file_offset: u64,
    pub span_bytes: u64,
    pub shape: Vec<i64>,
    pub encoding: Encoding,
    /// What the object stands for that is no tensor of the model's
    /// (`ztensor::vocab::Profile`): its tokenizer, its configuration.
    pub profile: Option<String>,
    /// The plane holding its block factors, where its object's type states
    /// one (a `.zt` group's gain beside block-FP8 codes): what a cast from
    /// it reads them through.
    pub factors: Option<String>,
}

impl Metadata {
    pub fn tensor(&self, id: TensorId) -> Option<&RawTensor> {
        self.tensors
            .get(id.0 as usize)
            .filter(|tensor| tensor.id == id)
            .or_else(|| self.tensors.iter().find(|tensor| tensor.id == id))
    }

    pub fn tensor_by_name(&self, name: &str) -> Option<&RawTensor> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    pub fn weights(&self) -> impl Iterator<Item = &RawTensor> {
        self.tensors
            .iter()
            .filter(|tensor| tensor.profile.is_none())
    }

    /// The objects a profile names: no tensor of the model's.
    pub fn profiled(&self) -> impl Iterator<Item = &RawTensor> {
        self.tensors
            .iter()
            .filter(|tensor| tensor.profile.is_some())
    }

    /// The object a profile names, of `name`.
    pub fn profiled_object(&self, name: &str) -> Option<&RawTensor> {
        self.profiled().find(|tensor| tensor.name == name)
    }
}

pub struct Sources<'a> {
    metadata: &'a Metadata,
    by_name: std::collections::HashMap<&'a str, u32>,
    factors: Option<&'a std::collections::BTreeMap<String, String>>,
}

impl<'a> Sources<'a> {
    pub fn new(metadata: &'a Metadata) -> Self {
        let by_name = metadata
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, tensor)| tensor.profile.is_none())
            .filter_map(|(at, tensor)| u32::try_from(at).ok().map(|at| (tensor.name.as_str(), at)))
            .collect();
        Self {
            metadata,
            by_name,
            factors: None,
        }
    }

    /// These sources, a release's FP8 planes scaled by the factors `factors`
    /// names for each (a contract's [`ModelContract::factors`]).
    ///
    /// [`ModelContract::factors`]: crate::contract::ModelContract::factors
    #[must_use]
    pub fn stating(mut self, factors: &'a std::collections::BTreeMap<String, String>) -> Self {
        self.factors = Some(factors);
        self
    }

    pub fn metadata(&self) -> &'a Metadata {
        self.metadata
    }

    pub fn by_name(&self, name: &str) -> Option<&'a RawTensor> {
        self.metadata.tensors.get(*self.by_name.get(name)? as usize)
    }

    /// The block factors the FP8 plane `raw` is read under: those its
    /// object's type states, for a `.zt`'s; those its import states, for a
    /// release's. None is found by its name.
    pub fn fp8_block_scale(&self, raw: &RawTensor) -> Option<&'a RawTensor> {
        let factors = raw
            .factors
            .as_ref()
            .or_else(|| self.factors?.get(&raw.name))?;
        self.by_name(factors)
    }

    pub fn tensor(&self, id: TensorId) -> Option<&'a RawTensor> {
        self.metadata.tensor(id)
    }
}

impl crate::contract::infer::CheckpointTypes for Sources<'_> {
    fn tensor_type(&self, name: &str) -> Option<crate::contract::TensorType> {
        self.by_name(name).map(|raw| crate::contract::TensorType {
            shape: raw.shape.clone(),
            encoding: crate::types::normalize_encoding(&raw.encoding),
        })
    }
}

impl crate::contract::infer::CheckpointTypes for Metadata {
    fn tensor_type(&self, name: &str) -> Option<crate::contract::TensorType> {
        self.weights()
            .find(|tensor| tensor.name == name)
            .map(|raw| crate::contract::TensorType {
                shape: raw.shape.clone(),
                encoding: crate::types::normalize_encoding(&raw.encoding),
            })
    }
}
