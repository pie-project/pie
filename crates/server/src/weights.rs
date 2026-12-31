use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use runtime::model::ModelMetadata;

use checkpoint::file::read::{parse_metadata, read_object};

/// The `.zt` artifact a model's weights are, as `ztensor import` wrote it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Model {
    path: PathBuf,
}

impl Model {
    /// The artifact at `path`.
    #[must_use]
    pub fn artifact(path: PathBuf) -> Model {
        Model { path }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn metadata(&self) -> Result<ModelMetadata> {
        let path = &self.path;
        let checkpoint =
            parse_metadata(path).map_err(|err| anyhow!("cannot read {}: {err}", path.display()))?;

        // Each tokenizer it carries whole, by the name its objects go under.
        let descriptor = tokenizer::canonical::under("", tokenizer::canonical::DESCRIPTOR);
        let mut tokenizer = Vec::new();
        for object in checkpoint.profiled() {
            if object.profile.as_deref() != Some(ztensor::vocab::TOKENIZER) {
                continue;
            }
            let Some(prefix) = object.name.strip_suffix(descriptor.as_str()) else {
                continue;
            };
            let mut read = Vec::new();
            for name in tokenizer::canonical::OBJECTS {
                let name = tokenizer::canonical::under(prefix, name);
                let Some(bytes) = read_object(&checkpoint, &name)? else {
                    read.clear();
                    break;
                };
                read.push((name, bytes));
            }
            if read.is_empty() {
                continue;
            }
            for name in tokenizer::canonical::OPTIONAL_OBJECTS {
                let name = tokenizer::canonical::under(prefix, name);
                if let Some(bytes) = read_object(&checkpoint, &name)? {
                    read.push((name, bytes));
                }
            }
            tokenizer.append(&mut read);
        }
        Ok(ModelMetadata {
            tokenizer: (!tokenizer.is_empty()).then_some(tokenizer),
            weights: model_artifact_digest(path)
                .inspect_err(|why| {
                    tracing::warn!(
                        "its cached state is keyed by the model's name alone, as another \
                         fine-tune's would be: {why:#}"
                    );
                })
                .ok(),
        })
    }
}

fn expand_tilde(raw: &str) -> PathBuf {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(raw)
}

/// The `.zt` artifact `weights` names, the one form a boot serves. A
/// checkpoint directory or a GGUF is refused with the `ztensor import` that
/// converts it for `arch`.
///
/// # Errors
///
/// An empty or missing path, or one that is no `.zt` file.
pub fn resolve(weights: &str, arch: Option<&runtime::arch::Arch>) -> Result<Model> {
    let trimmed = weights.trim();
    if trimmed.is_empty() {
        bail!("[model].weights is empty; set it to a path to a `.zt` artifact");
    }
    let path = expand_tilde(trimmed);
    if is_file(&path) && is_artifact_path(&path) {
        // Absolute: a load reads the artifact's files beside its directory,
        // and a relative name would be taken from there a second time.
        let path = if path.is_file() {
            std::path::absolute(&path)?
        } else {
            path
        };
        return Ok(Model::artifact(path));
    }
    if !is_file(&path) && !path.is_dir() {
        bail!(
            "model weights {trimmed:?} do not exist: {}",
            if is_artifact_path(&path) {
                let (file, args) = named(arch);
                format!(
                    "check the path, or write it with `ztensor import --arch {file}{args} \
                     <checkpoint directory> -o {}`",
                    path.display()
                )
            } else {
                import_hint(&path, arch)
            }
        );
    }
    let what = if path.is_dir() {
        "a checkpoint directory"
    } else {
        "a checkpoint file"
    };
    bail!(
        "model weights {trimmed:?} are {what}, and pie serves `.zt` artifacts alone: {}",
        import_hint(&path, arch)
    )
}

/// `arch`'s file and its `-a` flags, as an import names them.
fn named(arch: Option<&runtime::arch::Arch>) -> (String, String) {
    arch.map_or_else(
        || ("<family>.poem".to_string(), String::new()),
        |arch| (arch.file.clone(), arch.flags()),
    )
}

/// The `ztensor import` that writes the artifact of the checkpoint at
/// `path` for `arch`, beside it.
fn import_hint(path: &Path, arch: Option<&runtime::arch::Arch>) -> String {
    let (file, args) = named(arch);
    // A directory's name is its whole (`Model-4B`); a file's, its stem.
    let name = if path.is_dir() {
        path.file_name()
    } else {
        path.file_stem()
    };
    let stem = name.map_or_else(|| "model".into(), |stem| stem.to_string_lossy());
    let out = path.with_file_name(format!("{stem}.zt"));
    format!(
        "convert it with `ztensor import --arch {file}{args} {} -o {}` and serve that",
        path.display(),
        out.display()
    )
}

/// A file on disk, or an artifact a host mounted in memory (the browser's).
pub(crate) fn is_file(path: &Path) -> bool {
    path.is_file() || ztensor::memfs::is_mounted(path)
}

pub(crate) fn is_artifact_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zt"))
}

/// The digest that names the artifact at `path`'s content: its manifest's
/// identity, which `ztensor import` writes.
///
/// # Errors
///
/// The artifact is unreadable, or states no identity.
pub(crate) fn model_artifact_digest(path: &Path) -> Result<[u8; 32]> {
    let identity = checkpoint::file::zt::artifact_identity(path)
        .map_err(|err| anyhow!("reading the identity of {path:?}: {err}"))?
        .ok_or_else(|| {
            anyhow!(
                "{path:?} states no identity in its manifest; import it again with `ztensor import`"
            )
        })?;
    Ok(*blake3::hash(&identity).as_bytes())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn a_relative_artifact_resolves_absolute() {
        let dir = tempfile::tempdir_in(".").unwrap();
        let name = dir
            .path()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        std::fs::write(dir.path().join("m.zt"), b"").unwrap();
        let model = resolve(&format!("{name}/m.zt"), None).unwrap();
        assert!(model.path().is_absolute());
        assert!(model.path().ends_with(format!("{name}/m.zt")));
    }
    use tokenizer::canonical::CanonicalTokenizer;

    use checkpoint::file::write::Writer;
    use checkpoint::types::{DType, Encoding, TensorDecl, TensorId};

    #[test]
    fn weights_every_case() {
        a_checkpoint_is_refused_with_the_import_that_converts_it();
        an_artifact_hands_over_its_compiled_metadata();
    }

    fn a_checkpoint_is_refused_with_the_import_that_converts_it() {
        let dir = tempfile::tempdir().unwrap();
        let snapshot = dir.path().join("Model-4B");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("config.json"), b"{}").unwrap();
        let gguf = dir.path().join("model-4b.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        let arch = runtime::arch::Arch::new(
            "family.poem",
            runtime::arch::parse_args(&["size=4b"]).unwrap(),
        );
        let why = resolve(snapshot.to_str().unwrap(), Some(&arch))
            .unwrap_err()
            .to_string();
        let command = format!(
            "`ztensor import --arch family.poem -a size=4b {} -o {}`",
            snapshot.display(),
            dir.path().join("Model-4B.zt").display()
        );
        assert!(why.contains("checkpoint directory"), "{why}");
        assert!(why.contains(&command), "{why}");
        let why = resolve(gguf.to_str().unwrap(), Some(&arch))
            .unwrap_err()
            .to_string();
        assert!(why.contains("checkpoint file"), "{why}");
        assert!(
            why.contains(&format!("-o {}`", dir.path().join("model-4b.zt").display())),
            "{why}"
        );
        let why = resolve(dir.path().join("nowhere.zt").to_str().unwrap(), None)
            .unwrap_err()
            .to_string();
        assert!(
            why.contains("--arch <family>.poem <checkpoint directory> -o "),
            "{why}"
        );
    }

    pub(crate) fn artifact(dir: &Path, weight: u8, whole_tokenizer: bool) -> Model {
        let path = dir.join("model.zt");
        let canonical = tokenizer::Tokenizer::from_vocab(&["a".to_string(), "b".to_string()])
            .to_canonical()
            .unwrap();
        let mut writer = Writer::create(&path, &Default::default()).unwrap();
        for (name, bytes) in canonical.objects() {
            if !whole_tokenizer && name == tokenizer::canonical::MERGE_TABLE {
                continue;
            }
            writer
                .add_profiled(ztensor::vocab::TOKENIZER, name, bytes)
                .unwrap();
        }
        for (name, bytes) in canonical.objects_under("tokenizer_2") {
            writer
                .add_profiled(ztensor::vocab::TOKENIZER, &name, &bytes)
                .unwrap();
        }
        writer
            .add_tensor(
                &TensorDecl {
                    id: TensorId(0),
                    name: "w".to_string(),
                    shape: vec![4],
                    encoding: Encoding::Raw(DType::U8),
                    alignment: 1,
                    visibility: Default::default(),
                },
                &[weight; 4],
            )
            .unwrap();
        writer.finish().unwrap();
        Model::artifact(path)
    }

    fn an_artifact_hands_over_its_compiled_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let lifted = artifact(dir.path(), 1, true).metadata().unwrap();
        // Another artifact's cached state is another's to read.
        let other = tempfile::tempdir().unwrap();
        let other = artifact(other.path(), 2, true).metadata().unwrap();
        assert!(lifted.weights.is_some());
        assert_ne!(lifted.weights, other.weights);
        let original = tokenizer::Tokenizer::from_vocab(&["a".to_string(), "b".to_string()]);
        let rebuilt = |lifted: &ModelMetadata, prefix| {
            let objects = lifted.tokenizer.as_ref().expect("no compiled tokenizer");
            let read = |name: &str| {
                let (_, bytes) = objects.iter().find(|(have, _)| have == name)?;
                Some(bytes.clone())
            };
            let canonical = CanonicalTokenizer::from_objects_under(prefix, read).ok()?;
            Some(tokenizer::Tokenizer::from_canonical(&canonical).unwrap())
        };
        for prefix in ["tokenizer", "tokenizer_2"] {
            let rebuilt = rebuilt(&lifted, prefix).expect(prefix);
            assert_eq!(rebuilt.vocab_size(), original.vocab_size());
        }

        // One it carries in part is left out, and the other is not.
        let lifted = artifact(dir.path(), 1, false).metadata().unwrap();
        assert!(rebuilt(&lifted, "tokenizer").is_none());
        assert!(rebuilt(&lifted, "tokenizer_2").is_some());
    }
}
