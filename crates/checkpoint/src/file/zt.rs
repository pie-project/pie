use std::path::{Path, PathBuf};

use ztensor::format::cbor::Value;
use ztensor::{Plane, Source, Tensor, Term};

use crate::error::Error;
use crate::file::{Attribute, Attributes, File, Metadata, RawTensor, TokenizerTables};
use crate::term::{dtype_of_leaf, gguf_scheme, gguf_type_of, plane_name, spec_of_canonical};
use crate::types::{Axis, CheckpointFormat, DType, Encoding, FileId, QuantSpec, TensorId};

fn index(path: &Path) -> Result<Source, Error> {
    if ztensor::memfs::is_mounted(path) {
        return Source::open(path).map_err(Error::from);
    }
    #[cfg(feature = "import")]
    return ztensor_compat::index(path)
        .map_err(Error::from)
        .and_then(crate::file::snapshot::legs_by_name);
    #[cfg(not(feature = "import"))]
    native(path)
}

/// The `.zt` at `path`: what a build without `import` reads, refusing any
/// other format with the command that converts it.
#[cfg(not(feature = "import"))]
pub(crate) fn native(path: &Path) -> Result<Source, Error> {
    if path.extension().is_some_and(|e| e == "zt") {
        return Source::open(path).map_err(Error::from);
    }
    Err(Error::Unsupported(format!(
        "{} is not a `.zt`; this build reads `.zt` alone: convert it with `ztensor import`",
        path.display()
    )))
}

fn index_all(paths: &[PathBuf]) -> Result<Source, Error> {
    if let Some((model, beside)) = crate::file::read::release_and_beside(paths) {
        let beside = (beside.iter())
            .map(|path| index(path))
            .collect::<Result<Vec<_>, _>>()?;
        return Source::beside(index_all(&model)?, beside).map_err(Error::from);
    }
    #[cfg(feature = "import")]
    if !paths.iter().any(ztensor::memfs::is_mounted) {
        return ztensor_compat::index_all(paths)
            .map_err(Error::from)
            .and_then(crate::file::snapshot::legs_by_name);
    }
    let sources = paths
        .iter()
        .map(|path| index(path))
        .collect::<Result<_, _>>()?;
    Source::merge(sources).map_err(Error::from)
}

pub fn parse(path: &Path) -> Result<Metadata, Error> {
    describe(&index(path)?)
}

pub fn parse_files(paths: &[PathBuf]) -> Result<Metadata, Error> {
    describe(&index_all(paths)?)
}

pub fn parse_groups(path: &Path) -> Result<Vec<(String, Vec<String>)>, Error> {
    describe_groups(&index(path)?)
}

pub fn describe_groups(source: &Source) -> Result<Vec<(String, Vec<String>)>, Error> {
    let mut groups = Vec::new();
    for tensor in source.tensors() {
        let planes = planes_of(&tensor)?;
        if planes.len() > 1 {
            let names = planes.into_iter().map(|plane| plane.name).collect();
            groups.push((tensor.name().to_string(), names));
        }
    }
    Ok(groups)
}

pub fn parse_attributes(path: &Path) -> Result<Attributes, Error> {
    Ok(attributes_of(&index(path)?))
}

pub fn parse_attributes_files(paths: &[PathBuf]) -> Result<Attributes, Error> {
    let mut paths = paths.to_vec();
    paths.sort();
    Ok(attributes_of(&index_all(&paths)?))
}

pub fn parse_tokenizer_tables(path: &Path) -> Result<TokenizerTables, Error> {
    Ok(tokenizer_tables_of(&index(path)?))
}

fn tokenizer_tables_of(source: &Source) -> TokenizerTables {
    let Some(Value::Map(entries)) = source.attributes() else {
        return TokenizerTables::default();
    };
    let find = |name: &str| {
        entries
            .iter()
            .find(|(key, _)| matches!(key, Value::Text(text) if text == name))
            .map(|(_, value)| value)
    };
    let text = |name: &str| match find(name) {
        Some(Value::Text(value)) => Some(value.clone()),
        _ => None,
    };
    let texts = |name: &str| match find(name) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::Text(value) => Some(value.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let ints = |name: &str| match find(name) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::Uint(value) => i64::try_from(*value).ok(),
                Value::Nint(value) => Some(-1 - i64::try_from(*value).unwrap_or(i64::MAX)),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let floats = |name: &str| match find(name) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::Float(value) => Some(*value),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    TokenizerTables {
        model: text("tokenizer.ggml.model").unwrap_or_default(),
        pre: text("tokenizer.ggml.pre"),
        tokens: texts("tokenizer.ggml.tokens"),
        token_types: ints("tokenizer.ggml.token_type"),
        merges: texts("tokenizer.ggml.merges"),
        scores: floats("tokenizer.ggml.scores"),
    }
}

fn attributes_of(source: &Source) -> Attributes {
    let Some(Value::Map(entries)) = source.attributes() else {
        return Attributes::default();
    };
    Attributes::from_pairs(entries.iter().filter_map(|(key, value)| {
        let Value::Text(key) = key else { return None };
        let value = match value {
            Value::Uint(v) => Attribute::Uint(*v),
            Value::Nint(v) => Attribute::Int(-1 - i64::try_from(*v).unwrap_or(i64::MAX)),
            Value::Float(v) => Attribute::Float(*v),
            Value::Bool(v) => Attribute::Bool(*v),
            Value::Text(v) => Attribute::Text(v.clone()),
            _ => Attribute::Aggregate,
        };
        Some((key.clone(), value))
    }))
}

pub fn verify(path: &Path) -> Result<usize, Error> {
    let source = Source::open(path).map_err(Error::from)?;
    let mut count = 0usize;
    for tensor in source.tensors() {
        if tensor.verify().map_err(Error::from)? == ztensor::Verified::NoDigest {
            return Err(Error::Checkpoint(format!(
                "tensor '{}' carries no digest to verify",
                tensor.name()
            )));
        }
        count += 1;
    }
    Ok(count)
}

pub fn artifact_identity(path: &Path) -> Result<Option<Vec<u8>>, Error> {
    if !(path.is_file() || ztensor::memfs::is_mounted(path))
        || !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zt"))
    {
        return Ok(None);
    }
    let Some(manifest) = ztensor::read::manifest_of(path).map_err(Error::from)? else {
        return Ok(None);
    };
    let mut identity = Vec::new();
    for (name, object) in &manifest.objects {
        let Some(digest) = &object.blob.digest else {
            return Err(Error::Checkpoint(format!(
                "{}: object {name:?} carries no digest, so the file has no identity",
                path.display()
            )));
        };
        identity.extend_from_slice(name.as_bytes());
        identity.extend_from_slice(digest.to_string().as_bytes());
    }
    for (name, shard) in &manifest.shards {
        identity.extend_from_slice(name.as_bytes());
        identity.extend_from_slice(shard.digest.to_string().as_bytes());
        identity.extend_from_slice(&shard.size.to_le_bytes());
    }
    Ok(Some(identity))
}

pub fn read_attributes(path: &Path) -> Result<std::collections::BTreeMap<String, String>, Error> {
    let source = Source::open(path).map_err(Error::from)?;
    let Some(Value::Map(entries)) = source.attributes() else {
        return Ok(std::collections::BTreeMap::new());
    };
    Ok(entries
        .iter()
        .filter_map(|(key, value)| match (key, value) {
            (Value::Text(key), Value::Text(value)) => Some((key.clone(), value.clone())),
            _ => None,
        })
        .collect())
}

pub fn describe(source: &Source) -> Result<Metadata, Error> {
    let mut files = Vec::with_capacity(source.stores().len());
    for (index, store) in source.stores().iter().enumerate() {
        files.push(File {
            id: FileId(u32::try_from(index).map_err(|_| {
                Error::Checkpoint("checkpoint has more files than a file id holds".into())
            })?),
            path: store.path().display().to_string(),
            size_bytes: store.len(),
            format: checkpoint_format(store.format()),
        });
    }

    let mut tensors = Vec::new();
    for tensor in source.tensors() {
        let at = tensor.locate().map_err(|why| {
            Error::Unsupported(format!(
                "{}: this blob is encoded and not addressable ({why}); the loader \
                 addresses checkpoint bytes where they lie",
                tensor.name()
            ))
        })?;
        let profile = ztensor::vocab::profile_in(tensor.attributes()).map(str::to_string);
        for plane in planes_of(&tensor)? {
            let id = TensorId(u32::try_from(tensors.len()).map_err(|_| {
                Error::Checkpoint("checkpoint has more tensors than a tensor id holds".into())
            })?);
            tensors.push(RawTensor {
                id,
                name: plane.name,
                file_id: FileId(at.store.0),
                file_offset: at.offset + plane.offset,
                span_bytes: plane.len,
                shape: plane.shape,
                encoding: plane.encoding,
                profile: profile.clone(),
                factors: plane.factors,
            });
        }
    }
    Ok(Metadata { files, tensors })
}

struct PlaneRead {
    name: String,
    offset: u64,
    len: u64,
    shape: Vec<i64>,
    encoding: Encoding,
    /// The plane holding its block factors, as its object's type states.
    factors: Option<String>,
}

fn planes_of(tensor: &Tensor<'_>) -> Result<Vec<PlaneRead>, Error> {
    let name = tensor.name();
    let signed = |shape: &[u64]| -> Result<Vec<i64>, Error> {
        shape
            .iter()
            .map(|&d| {
                i64::try_from(d).map_err(|_| {
                    Error::Checkpoint(format!("{name}: dimension {d} does not fit an i64"))
                })
            })
            .collect()
    };
    match (tensor.layout(), tensor.term()) {
        (None, Some(term)) => {
            let planes = term.planes(tensor.shape()).map_err(Error::from)?;
            canonical(name, term, &planes, signed)
        }
        (Some(layout), _) => {
            let Some(kind) = gguf_type_of(layout) else {
                return Err(Error::Unsupported(format!(
                    "{name}: layout {layout:?} is one this loader cannot address bytes under"
                )));
            };
            let scheme = gguf_scheme(kind).ok_or_else(|| {
                Error::Unsupported(format!("{name}: ggml type {kind:?} has no loader scheme"))
            })?;
            let row = ztensor::vocab::gguf::row_of(kind).ok_or_else(|| {
                Error::Internal(format!("gguf type {kind:?} has no registry row"))
            })?;
            let spec = QuantSpec {
                scheme,
                logical_dtype: DType::Bf16,
                bits_per_element: scheme.default_bits(),
                group_size: u32::try_from(row.elems_per_block).map_err(|_| {
                    Error::Internal(format!("gguf type {kind:?} has a block no u32 counts"))
                })?,
                channel_axis: None,
            };
            Ok(vec![PlaneRead {
                name: name.to_string(),
                offset: 0,
                len: tensor.nbytes(),
                shape: signed(tensor.shape())?,
                encoding: Encoding::Quant(spec),
                factors: None,
            }])
        }
        (None, None) => Err(Error::Checkpoint(format!("{name}: no type and no layout"))),
    }
}

fn canonical(
    name: &str,
    term: &Term,
    planes: &[Plane],
    signed: impl Fn(&[u64]) -> Result<Vec<i64>, Error>,
) -> Result<Vec<PlaneRead>, Error> {
    let mut out = Vec::with_capacity(planes.len());
    // Codes no quantization decodes are scaled by the gain plane beside
    // them, as the type states: block FP8's factors or exponents.
    let gain = planes
        .iter()
        .any(|plane| plane.path == "gain")
        .then(|| plane_name(name, "gain"));
    for plane in planes {
        // A format no quantization decodes (block FP8: plain e4m3 codes,
        // their scales beside them) is read plane by plane, each its own
        // elements.
        let spec = match plane.path.as_str() {
            "code" => spec_of_canonical(term),
            _ => None,
        };
        let encoding = match spec {
            Some(mut spec) => {
                spec.channel_axis = plane
                    .shape
                    .len()
                    .checked_sub(1)
                    .and_then(|last| u8::try_from(last).ok())
                    .map(Axis);
                Encoding::Quant(spec)
            }
            None => Encoding::Raw(dtype_of_leaf(plane.leaf).ok_or_else(|| {
                Error::Unsupported(format!(
                    "{name}: plane {:?} holds `{}`, which has no device representation",
                    plane.path, plane.leaf
                ))
            })?),
        };
        let factors = match (&encoding, plane.path.as_str()) {
            (Encoding::Raw(_), "code") => gain.clone(),
            _ => None,
        };
        out.push(PlaneRead {
            name: plane_name(name, &plane.path),
            offset: plane.offset,
            len: plane.len,
            shape: signed(&plane.shape)?,
            encoding,
            factors,
        });
    }
    Ok(out)
}

fn checkpoint_format(label: &str) -> CheckpointFormat {
    match label {
        "zt" => CheckpointFormat::Zt,
        "safetensors" => CheckpointFormat::Safetensors,
        "gguf" => CheckpointFormat::Gguf,
        "npz" => CheckpointFormat::Npz,
        "pt" => CheckpointFormat::Pt,
        "hdf5" => CheckpointFormat::Hdf5,
        "onnx" => CheckpointFormat::Onnx,
        _ => CheckpointFormat::Unknown,
    }
}

/// The plane `name` of `src`, its encoding and shape: an object of that
/// name, else the plane of an object its name is one of (`w.scales`, the
/// scales of `w`); none where `src` holds neither.
pub fn plane_in(src: &ztensor::Source, name: &str) -> Option<Result<(Encoding, Vec<i64>), Error>> {
    let read = |object: &str| {
        let tensor = src.get(object)?;
        match planes_of(&tensor) {
            Ok(planes) => planes
                .into_iter()
                .find(|plane| plane.name == name)
                .map(|plane| Ok((plane.encoding, plane.shape))),
            Err(why) => Some(Err(why)),
        }
    };
    std::iter::once(name.to_string())
        .chain(
            crate::term::plane_of(name)
                .into_iter()
                .map(|(object, _)| object),
        )
        .find_map(|object| read(&object))
}

/// The block factors of the plane `name` of `src`, where a `.zt` holds the
/// object it is a plane of: the plane that object's type states scales it
/// (a block-FP8 group's gain), else none. `None` where no `.zt` object
/// holds `name`: a release's tensor, whose factors its import states.
pub fn typed_factors(src: &ztensor::Source, name: &str) -> Option<Option<String>> {
    let read = |object: &str| {
        let tensor = src.get(object)?;
        let at = tensor.locate().ok()?;
        if src.stores().get(at.store.0 as usize)?.format() != "zt" {
            return None;
        }
        let planes = planes_of(&tensor).ok()?;
        let plane = planes.into_iter().find(|plane| plane.name == name)?;
        Some(plane.factors)
    };
    std::iter::once(name.to_string())
        .chain(
            crate::term::plane_of(name)
                .into_iter()
                .map(|(object, _)| object),
        )
        .find_map(|object| read(&object))
}

pub fn encoding_of(tensor: &Tensor<'_>) -> Result<Encoding, Error> {
    planes_of(tensor)?
        .into_iter()
        .next()
        .map(|plane| plane.encoding)
        .ok_or_else(|| Error::Checkpoint(format!("{}: an object with no planes", tensor.name())))
}
