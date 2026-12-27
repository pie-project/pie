//! A checkpoint as it lies on disk, opened as one tensor name space: a
//! diffusers pipeline, a serving artifact, or the safetensors / zt containers of
//! a snapshot directory. The configuration a snapshot ships beside its weights
//! rides along as the source's `config` attribute, so an import reads what the
//! checkpoint states of itself from the source it reads the weights from.

use std::path::{Path, PathBuf};

use ztensor::format::cbor::Value;

use crate::error::Error;
#[cfg(feature = "import")]
use crate::file::diffusers;

/// The attribute a snapshot's configuration rides under: the snapshot's
/// `config.json`, or for a diffusers pipeline a map from each component's
/// name prefix (`dit`, `te`, `vae`, ...) to that component's `config.json`.
pub const CONFIG: &str = "config";

/// The attribute a snapshot's `generation_config.json` rides under.
pub const GENERATION_CONFIG: &str = "generation_config";

/// The attribute the chat template a snapshot ships rides under: its
/// `chat_template.jinja`, or what its `tokenizer_config.json` states, several
/// one after another.
pub const CHAT_TEMPLATE: &str = "chat_template";

/// The container at `path`: any format this build reads.
fn opened(path: &Path) -> Result<ztensor::Source, Error> {
    #[cfg(feature = "import")]
    return ztensor_compat::index(path)
        .or_else(|_| ztensor::Source::open(path))
        .map_err(Error::from);
    #[cfg(not(feature = "import"))]
    crate::file::zt::native(path)
}

/// The containers `paths` as one name space: any formats this build reads.
fn opened_all(paths: &[PathBuf]) -> Result<ztensor::Source, Error> {
    if let Some((model, beside)) = crate::file::read::release_and_beside(paths) {
        // A release's own files are the model; a container a user wrote
        // beside them is read for the names they lack.
        let beside = (beside.iter())
            .map(|path| opened(path))
            .collect::<Result<Vec<_>, _>>()?;
        return ztensor::Source::beside(opened_all(&model)?, beside).map_err(Error::from);
    }
    #[cfg(feature = "import")]
    return ztensor_compat::index_all(paths)
        .or_else(|_| ztensor::Source::open_all(paths))
        .map_err(Error::from);
    #[cfg(not(feature = "import"))]
    {
        let sources = (paths.iter())
            .map(|path| crate::file::zt::native(path))
            .collect::<Result<_, _>>()?;
        ztensor::Source::merge(sources).map_err(Error::from)
    }
}

/// The checkpoint at `path` as one source, its configuration attached.
pub fn open(path: &Path) -> Result<ztensor::Source, Error> {
    #[cfg(feature = "import")]
    if diffusers::is_pipeline(path) {
        let components = diffusers::components(path)?;
        let source = diffusers::open_from(&components, path)?;
        let mut configs = Vec::new();
        for component in &components {
            let Some(config) = &component.config else {
                continue;
            };
            let key = component.prefix.trim_end_matches('.').to_string();
            configs.push((Value::Text(key), json_file(config)?));
        }
        return Ok(if configs.is_empty() {
            source
        } else {
            source.with_attribute(CONFIG, Value::Map(configs))
        });
    }
    let containers = containers(path)?;
    let source = if let [container] = containers.as_slice() {
        opened(container).map_err(|why| {
            Error::Checkpoint(format!(
                "cannot open {} as a tensor container: {why}",
                container.display()
            ))
        })?
    } else {
        opened_all(&containers).map_err(|why| {
            Error::Checkpoint(format!(
                "cannot open the {} containers under {} as one tensor name space: {why}",
                containers.len(),
                path.display()
            ))
        })?
    };
    if path.is_dir() {
        stating(source, path)
    } else {
        Ok(source)
    }
}

/// The checkpoint in the directory `dir` as one source of the files `files`
/// alone (each relative to `dir`), its configuration attached: what an import
/// naming the files it reads opens (a release shipping several checkpoints
/// beside each other, their tensors named alike). A file naming a tensor
/// another of them names too is read under its own stem: a head saved alone
/// as `sparse_linear.pt` beside another holds `sparse_linear.weight`.
pub fn open_files(dir: &Path, files: &[String]) -> Result<ztensor::Source, Error> {
    let containers = named_files(dir, files)?;
    let source = opened_apart(&containers).map_err(|why| {
        Error::Checkpoint(format!(
            "cannot open {} under {} as one tensor name space: {why}",
            files.join(", "),
            dir.display()
        ))
    })?;
    stating(source, dir)
}

/// The containers `paths` as one name space ([`opened_all`]), each whose names
/// meet another's under its stem.
fn opened_apart(paths: &[PathBuf]) -> Result<ztensor::Source, Error> {
    let sources = (paths.iter())
        .map(|path| opened(path))
        .collect::<Result<Vec<_>, _>>()?;
    let mut holders: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for name in sources.iter().flat_map(ztensor::Source::names) {
        *holders.entry(name.to_string()).or_default() += 1;
    }
    let meets = |source: &ztensor::Source| source.names().any(|name| holders[name] > 1);
    if !sources.iter().any(meets) {
        return opened_all(paths);
    }
    let apart = (sources.into_iter().zip(paths))
        .map(|(source, path)| {
            let stem = path.file_stem().and_then(|stem| stem.to_str());
            match stem.filter(|_| meets(&source)) {
                Some(stem) => source.under(&format!("{stem}.")),
                None => Ok(source),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    ztensor::Source::merge(apart).map_err(Error::from)
}

/// `source` with what the snapshot `dir` states of itself beside its weights.
fn stating(mut source: ztensor::Source, dir: &Path) -> Result<ztensor::Source, Error> {
    let config = dir.join("config.json");
    if config.is_file() {
        source = source.with_attribute(CONFIG, json_file(&config)?);
    }
    let generation = dir.join("generation_config.json");
    if generation.is_file() {
        source = source.with_attribute(GENERATION_CONFIG, json_file(&generation)?);
    }
    if let Some(template) = chat_template(dir)? {
        source = source.with_attribute(CHAT_TEMPLATE, Value::Text(template));
    }
    Ok(source)
}

fn chat_template(dir: &Path) -> Result<Option<String>, Error> {
    let (file, tokenizer) = (
        dir.join("chat_template.jinja"),
        dir.join("tokenizer_config.json"),
    );
    if file.is_file() {
        let text = std::fs::read_to_string(&file);
        let unread = |why| Error::Checkpoint(format!("cannot read {}: {why}", file.display()));
        return text.map(Some).map_err(unread);
    }
    if !tokenizer.is_file() {
        return Ok(None);
    }
    let stated = json_file(&tokenizer)?;
    Ok(match stated.get(CHAT_TEMPLATE) {
        Some(Value::Text(template)) => Some(template.clone()),
        Some(Value::Array(named)) => {
            let texts = named.iter().filter_map(|t| t.get("template")?.as_text());
            Some(texts.collect::<Vec<_>>().join("\n"))
        }
        _ => None,
    })
}

/// The checkpoint at `path` as a program reads it: of a directory, the files
/// `files` its import names alone ([`open_files`]), where it names them;
/// else all of it ([`open`]).
pub fn open_read(path: &Path, files: Option<&[String]>) -> Result<ztensor::Source, Error> {
    match files {
        Some(files) if path.is_dir() => open_files(path, files),
        _ => open(path),
    }
}

/// The files `files` under `dir`, each refused by name where it lacks.
pub(crate) fn named_files(dir: &Path, files: &[String]) -> Result<Vec<PathBuf>, Error> {
    files
        .iter()
        .map(|file| {
            let path = dir.join(file);
            if path.is_file() {
                Ok(path)
            } else {
                Err(Error::Checkpoint(format!(
                    "the import reads `{file}`, which {} does not hold",
                    dir.display()
                )))
            }
        })
        .collect()
}

fn containers(path: &Path) -> Result<Vec<PathBuf>, Error> {
    if !path.is_dir() {
        return Ok(vec![path.to_path_buf()]);
    }
    let root = path.join("model.zt");
    if root.is_file() {
        return Ok(vec![root]);
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(path)
        .map_err(|why| {
            Error::Checkpoint(format!(
                "cannot read the checkpoint directory {}: {why}",
                path.display()
            ))
        })?
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let name = path.file_name()?.to_str()?;
            (name.ends_with(".safetensors") || name.ends_with(".zt")).then_some(path)
        })
        .collect();
    if !found.is_empty() {
        for folder in crate::file::read::CODEC_FOLDERS {
            let Ok(entries) = std::fs::read_dir(path.join(folder)) else {
                continue;
            };
            found.extend(entries.flatten().map(|entry| entry.path()).filter(|p| {
                p.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.ends_with(".safetensors") || name.ends_with(".zt"))
            }));
        }
    }
    found.sort();
    let copy = crate::file::read::whole_copy(path);
    found.retain(|container| !copy.contains(container));
    if found.is_empty() {
        return Err(Error::Checkpoint(format!(
            "{} holds no `.safetensors` and no `.zt` container",
            path.display()
        )));
    }
    Ok(found)
}

fn json_file(path: &Path) -> Result<Value, Error> {
    let text = std::fs::read_to_string(path)
        .map_err(|why| Error::Checkpoint(format!("cannot read {}: {why}", path.display())))?;
    let json: serde_json::Value = serde_json::from_str(&text)
        .or_else(|why| serde_json::from_str(&python_literals(&text)).map_err(|_| why))
        .map_err(|why| Error::Checkpoint(format!("{} is not valid JSON: {why}", path.display())))?;
    Ok(cbor(&json))
}

/// `text` with the literals Python's `json` writes and JSON lacks, outside
/// strings, spelled as JSON: `Infinity` as the largest finite f64 (a limit
/// such as a time step's reads the same), `NaN` as null.
pub fn python_literals(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut in_string = false;
    while let Some(c) = rest.chars().next() {
        if in_string {
            out.push(c);
            rest = &rest[c.len_utf8()..];
            if c == '\\' {
                if let Some(e) = rest.chars().next() {
                    out.push(e);
                    rest = &rest[e.len_utf8()..];
                }
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        if let Some(tail) = rest.strip_prefix("Infinity") {
            out.push_str("1.7976931348623157e308");
            rest = tail;
        } else if let Some(tail) = rest.strip_prefix("NaN") {
            out.push_str("null");
            rest = tail;
        } else {
            in_string = c == '"';
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

/// A JSON value as the attribute value a source carries.
#[must_use]
fn cbor(json: &serde_json::Value) -> Value {
    match json {
        serde_json::Value::Null => Value::Null,
        serde_json::Value::Bool(b) => Value::Bool(*b),
        serde_json::Value::Number(n) => match (n.as_u64(), n.as_i64(), n.as_f64()) {
            (Some(u), _, _) => Value::Uint(u),
            (None, Some(i), _) => Value::Nint(i.unsigned_abs() - 1),
            (_, _, Some(f)) => Value::Float(f),
            _ => Value::Null,
        },
        serde_json::Value::String(s) => Value::Text(s.clone()),
        serde_json::Value::Array(items) => Value::Array(items.iter().map(cbor).collect()),
        serde_json::Value::Object(map) => Value::Map(
            map.iter()
                .map(|(k, v)| (Value::Text(k.clone()), cbor(v)))
                .collect(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_codec_in_a_folder_of_its_own_is_read_beside_the_root() {
        for folder in crate::file::read::CODEC_FOLDERS {
            let dir = std::env::temp_dir().join(format!("pie-{folder}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(dir.join(folder)).expect("a release's folders");
            for (at, name) in [("a.zt", "backbone"), (folder, "decoder")] {
                let at = dir.join(at);
                let file = if at.is_dir() { at.join("b.zt") } else { at };
                let mut writer = ztensor::Writer::create(&file).expect("a container");
                writer
                    .add(name, vec![1], ztensor::Leaf::BF16, &[0u8; 2])
                    .expect("a tensor");
                writer.finish().expect("the container closes");
            }
            let source = open(&dir).expect("the release opens");
            for name in ["backbone", "decoder"] {
                assert!(source.get(name).is_some(), "{folder}: {name}");
            }
            std::fs::remove_dir_all(&dir).expect("the folders go");
        }
    }
}
