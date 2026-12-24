use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use runtime::model::ModelMetadata;

use checkpoint::file::read::{parse_metadata, read_object};

pub use checkpoint::file::serve::CONFIG_OBJECT;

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

    /// The context the checkpoint the artifact was imported from declares
    /// ([`declared_context`] of the config it carries as [`CONFIG_OBJECT`]):
    /// `None` where the artifact is unreadable or its config states no
    /// length.
    #[must_use]
    pub fn declared_context(&self) -> Option<u32> {
        let checkpoint = parse_metadata(&self.path).ok()?;
        let config = read_object(&checkpoint, CONFIG_OBJECT).ok()??;
        declared_context(&config)
    }

    pub fn metadata(&self) -> Result<ModelMetadata> {
        let path = &self.path;
        let checkpoint =
            parse_metadata(path).map_err(|err| anyhow!("cannot read {}: {err}", path.display()))?;

        let config = read_object(&checkpoint, CONFIG_OBJECT)?.ok_or_else(|| {
            anyhow!(
                "artifact {} carries no {}; it was written when an artifact \
                     carried a resolved `pie.model/1` document instead of the \
                     checkpoint's own config. Re-import it with `ztensor import`",
                path.display(),
                CONFIG_OBJECT,
            )
        })?;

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
            config,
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

/// The context the checkpoint's config declares, as vLLM derives its
/// default `max_model_len`: the least of the length keys the (text) config
/// states, stretched by a rope scaling's factor where the scaling leaves the
/// stated length unscaled (linear, dynamic), a YaRN reaching at least its
/// original length times its factor. `None` where the config states no
/// length.
#[must_use]
pub fn declared_context(config: &[u8]) -> Option<u32> {
    const KEYS: [&str; 9] = [
        "max_position_embeddings",
        "n_positions",
        "max_seq_len",
        "seq_length",
        "model_max_length",
        "max_target_positions",
        "max_sequence_length",
        "max_seq_length",
        "seq_len",
    ];
    let config: serde_json::Value = serde_json::from_slice(config).ok()?;
    let text = config
        .get("text_config")
        .or_else(|| config.get("llm_config"))
        .or_else(|| config.get("language_config"))
        .filter(|text| text.is_object())
        .unwrap_or(&config);
    let length = |c: &serde_json::Value| {
        if let Some(stated) = c
            .get("model_max_length")
            .and_then(serde_json::Value::as_f64)
        {
            return Some(stated);
        }
        KEYS.iter()
            .filter_map(|key| c.get(*key).and_then(serde_json::Value::as_f64))
            .reduce(f64::min)
    };
    // A GGUF's own key-value block, carried when no config.json came beside
    // it, states the context as `<architecture>.context_length`.
    let gguf = || {
        let arch = config.get("general.architecture")?.as_str()?;
        config.get(format!("{arch}.context_length"))?.as_f64()
    };
    let stated = length(text).or_else(|| length(&config)).or_else(gguf)?;
    let mut context = stated;
    let scalings = ["rope_scaling", "rope_parameters"]
        .iter()
        .filter_map(|key| text.get(*key).or_else(|| config.get(*key)))
        .filter(|rope| !rope.is_null());
    for rope in scalings {
        // `rope_parameters` may be per layer type: `{ "full_attention": {...} }`.
        let each: Vec<&serde_json::Value> = if rope.get("rope_type").is_some()
            || rope.get("type").is_some()
            || rope.get("factor").is_some()
        {
            vec![rope]
        } else {
            rope.as_object()
                .map(|layers| layers.values().filter(|v| v.is_object()).collect())
                .unwrap_or_default()
        };
        let factor = each
            .iter()
            .filter(|rope| {
                let kind = rope
                    .get("rope_type")
                    .or_else(|| rope.get("type"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("default");
                !matches!(
                    kind,
                    "su" | "longrope"
                        | "llama3"
                        | "yarn"
                        | "deepseek_yarn"
                        | "deepseek_llama_scaling"
                )
            })
            .filter_map(|rope| rope.get("factor").and_then(serde_json::Value::as_f64))
            .next_back();
        if let Some(factor) = factor
            && config.get("model_type").and_then(serde_json::Value::as_str) != Some("gemma3")
        {
            context *= factor;
            break;
        }
        // A YaRN reaches its original length times its factor, which a
        // config that added the scaling by hand leaves its length short of.
        for rope in &each {
            if rope.get("rope_type").or_else(|| rope.get("type")) == Some(&"yarn".into())
                && let (Some(factor), Some(original)) = (
                    rope.get("factor").and_then(serde_json::Value::as_f64),
                    rope.get("original_max_position_embeddings")
                        .and_then(serde_json::Value::as_f64),
                )
            {
                context = context.max(original * factor);
            }
        }
    }
    whole(context)
}

fn whole(context: f64) -> Option<u32> {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a context is a positive token count well inside u32"
    )]
    (context.is_finite() && context >= 1.0).then(|| context.min(f64::from(u32::MAX)) as u32)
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
            import_hint(&path, arch)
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

/// The `ztensor import` that writes the artifact of the checkpoint at
/// `path` for `arch`, beside it.
fn import_hint(path: &Path, arch: Option<&runtime::arch::Arch>) -> String {
    let (file, args) = arch.map_or_else(
        || ("<family>.poem".to_string(), String::new()),
        |arch| (arch.file.clone(), arch.flags()),
    );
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
        an_artifact_declares_its_checkpoints_context();
    }

    /// vLLM's default `max_model_len`: the least length key, a linear or
    /// dynamic factor stretching it, YaRN's and llama3's left as stated
    /// (their configs state the stretched length), a text config read
    /// before the outer one.
    #[test]
    fn a_config_declares_its_context() {
        let qwen3 = br#"{"max_position_embeddings": 40960, "rope_scaling": null}"#;
        assert_eq!(declared_context(qwen3), Some(40960));
        let added = br#"{"max_position_embeddings": 40960, "rope_scaling":
            {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}"#;
        assert_eq!(declared_context(added), Some(131_072));
        let gptoss = br#"{"max_position_embeddings": 131072, "rope_scaling":
            {"rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 4096}}"#;
        assert_eq!(declared_context(gptoss), Some(131_072));
        let linear = br#"{"max_position_embeddings": 4096, "rope_scaling":
            {"type": "linear", "factor": 2.0}}"#;
        assert_eq!(declared_context(linear), Some(8192));
        let vl = br#"{"text_config": {"max_position_embeddings": 262144,
            "rope_parameters": {"rope_type": "default", "mrope_section": [11, 11, 10]}},
            "vision_config": {"max_position_embeddings": 1024}}"#;
        assert_eq!(declared_context(vl), Some(262_144));
        let gemma = br#"{"text_config": {"max_position_embeddings": 262144, "rope_parameters":
            {"full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25},
             "sliding_attention": {"rope_type": "default"}}}}"#;
        assert_eq!(declared_context(gemma), Some(262_144));
        let gguf = br#"{"general.architecture": "qwen35", "qwen35.context_length": 262144}"#;
        assert_eq!(declared_context(gguf), Some(262_144));
        assert_eq!(declared_context(br#"{"hidden_size": 8}"#), None);
    }

    /// An artifact declares the context of the checkpoint it was imported
    /// from, out of the config it carries: Qwen3.5's (its text config's
    /// 262144) and Qwen3's (40960), whose programs state none, so a load
    /// of either served 4096 tokens a sequence where the checkpoint itself
    /// served its release's context.
    fn an_artifact_declares_its_checkpoints_context() {
        let dir = tempfile::tempdir().unwrap();
        let qwen35 = br#"{"architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {"max_position_embeddings": 262144, "rope_parameters":
                {"rope_type": "default", "mrope_section": [11, 11, 10]}},
            "vision_config": {"num_position_embeddings": 2304}}"#;
        assert_eq!(
            artifact(dir.path(), qwen35, true).declared_context(),
            Some(262_144)
        );
        let qwen3 = br#"{"architectures": ["Qwen3ForCausalLM"],
            "max_position_embeddings": 40960, "rope_scaling": null}"#;
        assert_eq!(
            artifact(dir.path(), qwen3, true).declared_context(),
            Some(40960)
        );
        assert_eq!(artifact(dir.path(), b"{}", true).declared_context(), None);
        assert_eq!(
            Model::artifact(dir.path().join("absent.zt")).declared_context(),
            None
        );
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
        assert!(why.contains("--arch <family>.poem"), "{why}");
    }

    pub(crate) fn artifact(dir: &Path, config: &[u8], whole_tokenizer: bool) -> Model {
        let path = dir.join("model.zt");
        let canonical = tokenizer::Tokenizer::from_vocab(&["a".to_string(), "b".to_string()])
            .to_canonical()
            .unwrap();
        let mut writer = Writer::create(&path, &Default::default()).unwrap();
        writer
            .add_profiled(ztensor::vocab::CONFIG, CONFIG_OBJECT, config)
            .unwrap();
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
                &[1u8, 2, 3, 4],
            )
            .unwrap();
        writer.finish().unwrap();
        Model::artifact(path)
    }

    fn an_artifact_hands_over_its_compiled_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let config = br#"{"version":"pie.model/1","vocab_size":7,"num_hidden_layers":4}"#;
        let lifted = artifact(dir.path(), config, true).metadata().unwrap();

        assert_eq!(lifted.config, config);
        // Another artifact's cached state is another's to read.
        let other = tempfile::tempdir().unwrap();
        let other = artifact(other.path(), b"{}", true).metadata().unwrap();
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
        let lifted = artifact(dir.path(), config, false).metadata().unwrap();
        assert!(rebuilt(&lifted, "tokenizer").is_none());
        assert!(rebuilt(&lifted, "tokenizer_2").is_some());
    }
}
