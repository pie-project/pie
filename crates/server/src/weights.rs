use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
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
        })
    }
}

/// The context the checkpoint's config declares, as vLLM derives its
/// default `max_model_len`: the least of the length keys the (text) config
/// states, stretched by a rope scaling's factor where the scaling leaves the
/// stated length unscaled (linear, dynamic), a YaRN reaching at least its
/// original length times its factor; `stretch`, a YaRN factor and the native
/// length it stretches (the stated one unless given) the deployment turns at
/// instead of the config's, gives the stretched length. `None` where
/// the config states no length.
#[must_use]
pub fn declared_context(config: &[u8], stretch: Option<(f64, Option<f64>)>) -> Option<u32> {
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
    if stretch.is_some() {
        return stretched(stated, stretch);
    }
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
        if let Some(factor) = factor {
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

/// The context `stated`, a model's own, stretched by `stretch` as
/// [`declared_context`] stretches a config's.
#[must_use]
pub fn stretched(stated: f64, stretch: Option<(f64, Option<f64>)>) -> Option<u32> {
    match stretch {
        Some((factor, original)) => whole(original.unwrap_or(stated) * factor),
        None => whole(stated),
    }
}

fn whole(context: f64) -> Option<u32> {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a context is a positive token count well inside u32"
    )]
    (context.is_finite() && context >= 1.0).then(|| context.min(f64::from(u32::MAX)) as u32)
}

/// The config.json the artifact at `path` carries.
pub fn config_of(path: &Path) -> Result<Vec<u8>> {
    Model::artifact(path.to_path_buf())
        .metadata()
        .map(|m| m.config)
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
    // A directory's name is its whole (`Qwen3.5-4B`); a file's, its stem.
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

pub(crate) fn manifest_digest(path: &Path) -> Result<Option<[u8; 32]>> {
    let identity = checkpoint::file::zt::artifact_identity(path)
        .map_err(|err| anyhow!("reading the identity of {path:?}: {err}"))?;
    Ok(identity.map(|bytes| *blake3::hash(&bytes).as_bytes()))
}

pub(crate) fn model_artifact_digest(snapshot_dir: &Path, memo: &Path) -> Result<[u8; 32]> {
    if let Some(digest) = manifest_digest(snapshot_dir)? {
        return Ok(digest);
    }

    let components = snapshot_dir.components().collect::<Vec<_>>();
    for (idx, pair) in components.windows(2).enumerate() {
        if pair[0].as_os_str() == "snapshots" {
            let revision = pair[1].as_os_str().to_string_lossy();
            let is_git_sha = revision.len() == 40
                && revision
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
            if is_git_sha {
                let mut hasher = blake3::Hasher::new();
                if idx > 0 {
                    hasher.update(components[idx - 1].as_os_str().to_string_lossy().as_bytes());
                    hasher.update(&[0]);
                }
                hasher.update(revision.as_bytes());
                return Ok(*hasher.finalize().as_bytes());
            }
        }
    }
    content_digest(snapshot_dir, memo).map(|(digest, _)| digest)
}

/// The digest of every file under `snapshot_dir`, by name and content, and
/// how many files it read. Each file's own digest is memoized in `memo` by
/// its stats (path, length, modification time in nanoseconds, inode and
/// device): a file whose stats all match is not read again. The memo trusts
/// the file system's mtime: an edit in place that keeps a file's length and
/// mtime is not seen, which a memo may miss.
fn content_digest(snapshot_dir: &Path, memo: &Path) -> Result<([u8; 32], usize)> {
    fn collect_files(current: &Path, files: &mut Vec<std::path::PathBuf>) -> Result<()> {
        if current.is_file() {
            files.push(current.to_path_buf());
            return Ok(());
        }
        let mut entries = std::fs::read_dir(current)
            .with_context(|| format!("reading model artifact directory {current:?}"))?
            .collect::<std::io::Result<Vec<_>>>()?;
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let path = entry.path();
            let metadata = std::fs::symlink_metadata(&path)?;
            if metadata.file_type().is_symlink() {
                let target = std::fs::canonicalize(&path)?;
                if target.is_file() {
                    files.push(path);
                }
            } else if metadata.is_dir() {
                collect_files(&path, files)?;
            } else if metadata.is_file() {
                files.push(path);
            }
        }
        Ok(())
    }

    let mut files = Vec::new();
    collect_files(snapshot_dir, &mut files)?;
    files.sort();
    let mut known = Memo::read(memo);
    let mut read = 0;
    let mut hasher = blake3::Hasher::new();
    for path in files {
        let relative = path.strip_prefix(snapshot_dir).unwrap_or(&path);
        let stats = Stats::of(&path)?;
        let digest = match known.get(&stats) {
            Some(digest) => digest,
            None => {
                let mut file = std::fs::File::open(&path)
                    .with_context(|| format!("opening model artifact {path:?}"))?;
                let mut own = blake3::Hasher::new();
                std::io::copy(&mut file, &mut own)
                    .with_context(|| format!("reading model artifact {path:?}"))?;
                let digest = *own.finalize().as_bytes();
                known.put(stats, digest);
                read += 1;
                digest
            }
        };
        hasher.update(relative.to_string_lossy().as_bytes());
        hasher.update(&[0]);
        hasher.update(&digest);
    }
    if read > 0 {
        known.write(memo);
    }
    Ok((*hasher.finalize().as_bytes(), read))
}

/// What names one file's content without reading it, as far as the memo
/// trusts the file system.
#[derive(Clone, PartialEq, Eq)]
struct Stats(String);

impl Stats {
    fn of(path: &Path) -> Result<Stats> {
        let path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let meta =
            std::fs::metadata(&path).with_context(|| format!("stat model artifact {path:?}"))?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|at| at.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |since| since.as_nanos());
        #[cfg(unix)]
        let (ino, dev) = {
            use std::os::unix::fs::MetadataExt;
            (meta.ino(), meta.dev())
        };
        #[cfg(not(unix))]
        let (ino, dev) = (0u64, 0u64);
        Ok(Stats(format!(
            "{}\t{}\t{mtime}\t{ino}\t{dev}",
            path.display(),
            meta.len()
        )))
    }
}

/// The file digests a home has memoized, one line each: stats, then digest.
struct Memo(std::collections::BTreeMap<String, [u8; 32]>);

impl Memo {
    fn read(path: &Path) -> Memo {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        Memo(
            text.lines()
                .filter_map(|line| {
                    let (stats, hex) = line.rsplit_once('\t')?;
                    let digest = blake3::Hash::from_hex(hex).ok()?;
                    Some((stats.to_string(), *digest.as_bytes()))
                })
                .collect(),
        )
    }

    fn get(&self, stats: &Stats) -> Option<[u8; 32]> {
        self.0.get(&stats.0).copied()
    }

    fn put(&mut self, stats: Stats, digest: [u8; 32]) {
        self.0.insert(stats.0, digest);
    }

    /// Written whole beside and renamed over, so a reader never sees half;
    /// a memo that cannot be written costs the next boot a read, no more.
    fn write(&self, path: &Path) {
        let text: String = self
            .0
            .iter()
            .map(|(stats, digest)| format!("{stats}\t{}\n", blake3::Hash::from(*digest).to_hex()))
            .collect();
        let staged = path.with_extension(format!("{}.tmp", std::process::id()));
        let written = path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&staged, text))
            .and_then(|()| std::fs::rename(&staged, path));
        if let Err(error) = written {
            let _ = std::fs::remove_file(&staged);
            tracing::warn!(%error, memo = %path.display(), "could not memoize checkpoint digests");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizer::canonical::CanonicalTokenizer;

    use checkpoint::file::write::Writer;
    use checkpoint::types::{DType, Encoding, TensorDecl, TensorId};

    /// vLLM's default `max_model_len`: the least length key, a linear or
    /// dynamic factor stretching it, YaRN's and llama3's left as stated
    /// (their configs state the stretched length), a text config read
    /// before the outer one.
    #[test]
    fn a_config_declares_its_context() {
        let qwen3 = br#"{"max_position_embeddings": 40960, "rope_scaling": null}"#;
        assert_eq!(declared_context(qwen3, None), Some(40960));
        assert_eq!(declared_context(qwen3, Some((4.0, None))), Some(163_840));
        assert_eq!(
            declared_context(qwen3, Some((4.0, Some(32768.0)))),
            Some(131_072)
        );
        let added = br#"{"max_position_embeddings": 40960, "rope_scaling":
            {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}"#;
        assert_eq!(declared_context(added, None), Some(131_072));
        let gptoss = br#"{"max_position_embeddings": 131072, "rope_scaling":
            {"rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 4096}}"#;
        assert_eq!(declared_context(gptoss, None), Some(131_072));
        let linear = br#"{"max_position_embeddings": 4096, "rope_scaling":
            {"type": "linear", "factor": 2.0}}"#;
        assert_eq!(declared_context(linear, None), Some(8192));
        let vl = br#"{"text_config": {"max_position_embeddings": 262144,
            "rope_parameters": {"rope_type": "default", "mrope_section": [11, 11, 10]}},
            "vision_config": {"max_position_embeddings": 1024}}"#;
        assert_eq!(declared_context(vl, None), Some(262_144));
        let gemma = br#"{"text_config": {"max_position_embeddings": 262144, "rope_parameters":
            {"full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25},
             "sliding_attention": {"rope_type": "default"}}}}"#;
        assert_eq!(declared_context(gemma, None), Some(262_144));
        let gguf = br#"{"general.architecture": "qwen35", "qwen35.context_length": 262144}"#;
        assert_eq!(declared_context(gguf, None), Some(262_144));
        assert_eq!(declared_context(br#"{"hidden_size": 8}"#, None), None);
    }

    /// A config is read the same whatever family wrote it: one whose
    /// length its linear scaling already reaches (Gemma 3's) reads as
    /// stretched, which the program's stated context stands in for.
    #[test]
    fn a_stated_context_stands_in_for_the_config_s() {
        let gemma3 = br#"{"model_type": "gemma3", "text_config": {"model_type": "gemma3_text",
            "max_position_embeddings": 131072,
            "rope_scaling": {"rope_type": "linear", "factor": 8.0}}}"#;
        assert_eq!(declared_context(gemma3, None), Some(1_048_576));
        assert_eq!(stretched(131_072.0, None), Some(131_072));
        assert_eq!(stretched(131_072.0, Some((4.0, None))), Some(524_288));
        assert_eq!(
            stretched(131_072.0, Some((4.0, Some(32768.0)))),
            Some(131_072)
        );
    }

    #[test]
    fn weights_every_case() {
        an_artifact_path_resolves_to_itself();
        a_checkpoint_is_refused_with_the_import_that_converts_it();
        an_artifact_hands_over_its_compiled_metadata();
    }

    fn an_artifact_path_resolves_to_itself() {
        let dir = tempfile::tempdir().unwrap();
        let artifact = dir.path().join("model.zt");
        std::fs::write(&artifact, b"stand-in for an artifact").unwrap();
        assert_eq!(
            resolve(artifact.to_str().unwrap(), None).unwrap(),
            Model::artifact(artifact)
        );
    }

    fn a_checkpoint_is_refused_with_the_import_that_converts_it() {
        let dir = tempfile::tempdir().unwrap();
        let snapshot = dir.path().join("Qwen3.5-4B");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("config.json"), b"{}").unwrap();
        let gguf = dir.path().join("qwen35-4b.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        let arch = runtime::arch::Arch::new(
            "qwen35.poem",
            runtime::arch::parse_args(&["size=4b"]).unwrap(),
        );
        let why = resolve(snapshot.to_str().unwrap(), Some(&arch))
            .unwrap_err()
            .to_string();
        let command = format!(
            "`ztensor import --arch qwen35.poem -a size=4b {} -o {}`",
            snapshot.display(),
            dir.path().join("Qwen3.5-4B.zt").display()
        );
        assert!(why.contains("checkpoint directory"), "{why}");
        assert!(why.contains(&command), "{why}");
        let why = resolve(gguf.to_str().unwrap(), Some(&arch))
            .unwrap_err()
            .to_string();
        assert!(why.contains("checkpoint file"), "{why}");
        assert!(
            why.contains(&format!(
                "-o {}`",
                dir.path().join("qwen35-4b.zt").display()
            )),
            "{why}"
        );
        let why = resolve(dir.path().join("nowhere.zt").to_str().unwrap(), None)
            .unwrap_err()
            .to_string();
        assert!(why.contains("--arch <family>.poem"), "{why}");
    }

    fn artifact(dir: &Path, config: &[u8], whole_tokenizer: bool) -> Model {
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
