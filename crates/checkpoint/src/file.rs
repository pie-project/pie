#[cfg(feature = "import")]
pub mod diffusers;
pub mod emit;
pub mod formats;
pub mod read;
pub mod serve;
pub mod snapshot;
pub mod write;
pub mod zt;

pub use zt::{encoding_of, plane_in, typed_factors};

use crate::types::{CheckpointFormat, DType, Encoding, FileId, TensorId};

/// The name of the block factors the plane `name` (stored `encoding` at
/// `shape`) is read under, `beside` telling the encoding and shape of a
/// tensor stored next to it: for e4m3 codes, plain factors as
/// `<name>_scale_inv` (exponents stored as bytes there are an MXFP8 codec's
/// own scale, not block factors), e8m0 exponents as `<stem>.scale`, or plain
/// factors as `<stem>.weight_scale`, one a 128x128 block of a projection
/// (more than the one of a tensor scaled whole). Any other plane has none.
pub fn fp8_block_factors(
    name: &str,
    encoding: &Encoding,
    shape: &[i64],
    beside: impl Fn(&str) -> Option<(Encoding, Vec<i64>)>,
) -> Option<String> {
    if !matches!(encoding, Encoding::Raw(DType::E4m3)) {
        return None;
    }
    let inverse = format!("{name}_scale_inv");
    if beside(&inverse).is_some_and(|(e, _)| !matches!(e, Encoding::Raw(DType::U8))) {
        return Some(inverse);
    }
    let stem = name.strip_suffix(".weight")?;
    let exponents = format!("{stem}.scale");
    if beside(&exponents).is_some_and(|(e, _)| matches!(e, Encoding::Raw(DType::E8m0))) {
        return Some(exponents);
    }
    let factors = format!("{stem}.weight_scale");
    let blocks: Vec<i64> = shape.iter().map(|n| (n + 127) / 128).collect();
    beside(&factors)
        .is_some_and(|(e, held)| {
            matches!(e, Encoding::Raw(DType::F32 | DType::Bf16))
                && shape.len() == 2
                && held == blocks
                && blocks.iter().product::<i64>() > 1
        })
        .then_some(factors)
}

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

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TokenizerTables {
    pub model: String,
    pub pre: Option<String>,
    pub tokens: Vec<String>,
    pub token_types: Vec<i64>,
    pub merges: Vec<String>,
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
        Self { metadata, by_name }
    }

    pub fn metadata(&self) -> &'a Metadata {
        self.metadata
    }

    pub fn by_name(&self, name: &str) -> Option<&'a RawTensor> {
        self.metadata.tensors.get(*self.by_name.get(name)? as usize)
    }

    /// The block factors the FP8 plane `raw` is read under: those its
    /// object's type states, for a `.zt`'s; a release's as
    /// [`fp8_block_factors`] names them beside it.
    pub fn fp8_block_scale(&self, raw: &RawTensor) -> Option<&'a RawTensor> {
        if let Some(factors) = &raw.factors {
            return self.by_name(factors);
        }
        let typed = self
            .metadata
            .files
            .iter()
            .any(|file| file.id == raw.file_id && file.format == CheckpointFormat::Zt);
        if typed {
            return None;
        }
        let name = fp8_block_factors(&raw.name, &raw.encoding, &raw.shape, |n| {
            self.by_name(n)
                .map(|t| (t.encoding.clone(), t.shape.clone()))
        })?;
        self.by_name(&name)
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
