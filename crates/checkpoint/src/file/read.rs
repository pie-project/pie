use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::error::Error;
#[cfg(feature = "import")]
use crate::file::diffusers;
use crate::file::zt;
use crate::file::{Attributes, Metadata, TokenizerTables};

pub fn discover_safetensors_files(snapshot_dir: &Path) -> Result<Vec<PathBuf>, Error> {
    let single = snapshot_dir.join("model.safetensors");
    let index = snapshot_dir.join("model.safetensors.index.json");

    if single.is_file() {
        let copy = whole_copy(snapshot_dir);
        let mut files = with_sidecars(snapshot_dir, vec![single]);
        files.retain(|file| !copy.contains(file));
        return Ok(files);
    }

    if index.is_file() {
        let shards = indexed_shards(snapshot_dir, &index)?;
        // An index a converter copied over unchanged names the original's
        // shards (mlx-community's Qwen3-VL ships `-of-00004` names beside
        // two `-of-00002` files); the files present are the checkpoint then.
        if shards.iter().any(|s| !s.is_file()) {
            let named = named_safetensors_files(snapshot_dir);
            if !named.is_empty() {
                return Ok(named);
            }
        }
        return Ok(with_sidecars(snapshot_dir, shards));
    }

    let named = named_safetensors_files(snapshot_dir);
    if !named.is_empty() {
        return Ok(named);
    }

    Err(Error::Checkpoint(format!(
        "no weights in {}: they are its `.safetensors`, torch or GGUF files, or a diffusers \
         pipeline's, whose `model_index.json` lies beside its folders; where a folder of it holds \
         them, import that one",
        snapshot_dir.display()
    )))
}

/// How the name of a file listing a release's shards ends.
pub const INDEX: &str = ".index.json";

/// The shards `index` (a `model.safetensors.index.json`) names, in `snapshot_dir`.
pub fn indexed_shards(snapshot_dir: &Path, index: &Path) -> Result<Vec<PathBuf>, Error> {
    let text = std::fs::read_to_string(index)
        .map_err(|err| Error::Checkpoint(format!("cannot read {}: {err}", index.display())))?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|err| {
        Error::Checkpoint(format!("{} is not valid JSON: {err}", index.display()))
    })?;
    let weight_map = value
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| Error::Checkpoint(format!("{} missing 'weight_map'", index.display())))?;
    let mut shard_names = BTreeSet::new();
    for shard in weight_map.values() {
        let shard = shard.as_str().ok_or_else(|| {
            Error::Checkpoint(format!(
                "{} weight_map has a non-string shard",
                index.display()
            ))
        })?;
        shard_names.insert(shard.to_string());
    }
    Ok(shard_names
        .into_iter()
        .map(|s| snapshot_dir.join(s))
        .collect())
}

/// The torch files a release holding no other weights is read from: its
/// `pytorch_model.bin`, else the shards its index names, else the one torch
/// file it holds. Their tensors alone are read, no pickle run; `None` where
/// it holds no torch file.
#[cfg(feature = "import")]
pub fn torch_files(snapshot_dir: &Path) -> Result<Option<Vec<PathBuf>>, Error> {
    let single = snapshot_dir.join("pytorch_model.bin");
    if single.is_file() {
        return Ok(Some(vec![single]));
    }
    let index = snapshot_dir.join("pytorch_model.bin.index.json");
    if index.is_file() {
        return indexed_shards(snapshot_dir, &index).map(Some);
    }
    let Ok(entries) = std::fs::read_dir(snapshot_dir) else {
        return Ok(None);
    };
    let mut found: Vec<PathBuf> = (entries.flatten().map(|entry| entry.path()))
        .filter(|path| {
            let torch = |ext| ["pth", "pt", "bin"].iter().any(|t| ext == *t);
            path.is_file() && path.extension().is_some_and(torch)
        })
        .collect();
    if found.len() > 1 {
        found.sort();
        let names: Vec<String> = (found.iter().filter_map(|path| path.file_name()))
            .map(|name| format!("`{}`", name.to_string_lossy()))
            .collect();
        return Err(Error::Checkpoint(format!(
            "{} holds {} torch files and no other weights, and nothing says which are the \
             model's: {}",
            snapshot_dir.display(),
            names.len(),
            names.join(", ")
        )));
    }
    Ok((!found.is_empty()).then_some(found))
}

/// `paths`, containers of one folder, parted into the release's own weight
/// files (its `model.safetensors`, else the shards its index names, every
/// one among them; the index's too where it names `model.safetensors` as one) and the rest beside them; `None` where the folder states
/// no such files or `paths` hold nothing more.
pub(crate) fn release_and_beside(paths: &[PathBuf]) -> Option<(Vec<PathBuf>, Vec<PathBuf>)> {
    let dir = paths.first()?.parent()?;
    if paths.iter().any(|path| path.parent() != Some(dir)) {
        return None;
    }
    let single = dir.join("model.safetensors");
    let shards = indexed_shards(dir, &dir.join("model.safetensors.index.json"));
    let model = match shards {
        Ok(shards) if !single.is_file() || shards.contains(&single) => shards,
        _ if single.is_file() => vec![single],
        _ => return None,
    };
    if !model.iter().all(|file| paths.contains(file)) || model.len() == paths.len() {
        return None;
    }
    let beside = (paths.iter())
        .filter(|path| !model.contains(path))
        .cloned()
        .collect();
    Some((model, beside))
}

/// The shards a release's index names where it also ships the whole file
/// (`model.safetensors`): the same weights twice, read from the whole file.
/// An index that does not parse names no copy: the whole file is read as it
/// is read beside no index. Nor does one naming `model.safetensors` itself:
/// that file is one shard of several there, not the whole.
pub(crate) fn whole_copy(snapshot_dir: &Path) -> Vec<PathBuf> {
    let whole = snapshot_dir.join("model.safetensors");
    let index = snapshot_dir.join("model.safetensors.index.json");
    if !whole.is_file() || !index.is_file() {
        return Vec::new();
    }
    let mut shards = indexed_shards(snapshot_dir, &index).unwrap_or_default();
    if shards.contains(&whole) {
        shards.clear();
    }
    shards
}

/// `files` plus every other `.safetensors` beside them: a sidecar written next
/// to a published checkpoint (DeepSeek-V4.1's `engram_token_map.safetensors`)
/// is in no index, and the source the import reads lists the whole directory.
fn with_sidecars(snapshot_dir: &Path, mut files: Vec<PathBuf>) -> Vec<PathBuf> {
    for path in named_safetensors_files(snapshot_dir) {
        if !files.contains(&path) {
            files.push(path);
        }
    }
    files
}

/// The folders a release keeps its codec's weights in, beside the root's
/// safetensors and without a diffusers `model_index.json`: read as the
/// root's own.
pub(crate) const CODEC_FOLDERS: [&str; 2] = ["speech_tokenizer", "audio_tokenizer"];

fn named_safetensors_files(snapshot_dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let folders = CODEC_FOLDERS.map(|folder| snapshot_dir.join(folder));
    for dir in std::iter::once(snapshot_dir.to_path_buf()).chain(folders) {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut local: Vec<PathBuf> = entries
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.is_file()
                    && path
                        .extension()
                        .is_some_and(|extension| extension.eq_ignore_ascii_case("safetensors"))
            })
            .collect();
        local.sort();
        found.extend(local);
    }
    found
}

pub(crate) fn discover_gguf_files(snapshot_dir: &Path) -> Result<Option<Vec<PathBuf>>, Error> {
    let named = snapshot_dir.join("model.gguf");
    if named.is_file() {
        return Ok(Some(vec![named]));
    }
    match gguf_files(snapshot_dir).first() {
        Some(first) => gguf_shard_set(first).map(Some),
        None => Ok(None),
    }
}

/// The GGUF files of `dir`, by name.
pub(crate) fn gguf_files(dir: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let mut ggufs: Vec<PathBuf> = entries
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    ggufs.sort();
    ggufs
}

/// The parts of the split GGUF `path` is one of (`name-00001-of-00003.gguf`),
/// in order; `path` alone where its name is no part's.
///
/// # Errors
///
/// A part is not beside it.
pub fn gguf_shard_set(path: &Path) -> Result<Vec<PathBuf>, Error> {
    let Some((prefix, own, count)) = split_shard_name(path) else {
        return Ok(vec![path.to_path_buf()]);
    };
    let dir = path.parent().unwrap_or(Path::new("."));
    let mut shards = Vec::with_capacity(count as usize);
    for index in 1..=count {
        let shard = dir.join(format!("{prefix}-{index:05}-of-{count:05}.gguf"));
        if !shard.is_file() {
            return Err(Error::Checkpoint(format!(
                "{} is shard {own} of {count}, and shard {index} is not beside \
                 it ({} is missing); a split GGUF is one checkpoint, and \
                 importing the shards that happen to be present would write a \
                 model with holes",
                path.display(),
                shard.display()
            )));
        }
        shards.push(shard);
    }
    Ok(shards)
}

/// What the parts of the split GGUF `path` is one of are named by, the part it
/// is, and how many there are.
pub fn split_shard_name(path: &Path) -> Option<(String, u32, u32)> {
    if !path.extension()?.eq_ignore_ascii_case("gguf") {
        return None;
    }
    let stem = path.file_stem()?.to_str()?;
    let (head, count) = stem.rsplit_once("-of-")?;
    let (prefix, index) = head.rsplit_once('-')?;
    let count: u32 = count.parse().ok()?;
    let index: u32 = index.parse().ok()?;
    if count == 0 || index == 0 || index > count {
        return None;
    }
    Some((prefix.to_string(), index, count))
}

const ZT_NAMES: [&str; 2] = ["model.zt", "archive.zt"];

pub fn discover_zt_files(snapshot_dir: &Path) -> Vec<PathBuf> {
    if ztensor::memfs::is_mounted(snapshot_dir) {
        return vec![snapshot_dir.to_path_buf()];
    }
    if snapshot_dir.is_file()
        && snapshot_dir
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("zt"))
    {
        return vec![snapshot_dir.to_path_buf()];
    }
    if let Some(named) = ZT_NAMES
        .iter()
        .map(|name| snapshot_dir.join(name))
        .find(|named| named.is_file())
    {
        return vec![named];
    }
    specialized_zt_files(snapshot_dir)
}

pub fn discover_zt_file(snapshot_dir: &Path) -> Option<PathBuf> {
    let mut found = discover_zt_files(snapshot_dir);
    (found.len() == 1).then(|| found.remove(0))
}

fn specialized_zt_files(snapshot_dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(snapshot_dir) else {
        return Vec::new();
    };
    let mut found: Vec<PathBuf> = entries
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("zt"))
        })
        .collect();
    found.sort();
    found
}

/// The bytes of the object a profile names, of `name`; none where the
/// checkpoint holds no such object.
pub fn read_object(metadata: &Metadata, name: &str) -> Result<Option<Vec<u8>>, Error> {
    use std::io::{Read, Seek, SeekFrom};

    let Some(object) = metadata.profiled_object(name) else {
        return Ok(None);
    };
    let file = metadata
        .files
        .iter()
        .find(|file| file.id == object.file_id)
        .ok_or_else(|| {
            Error::Checkpoint(format!(
                "{} points at a file the checkpoint lacks",
                object.name
            ))
        })?;
    if let Some(mounted) = ztensor::memfs::chunks(&file.path) {
        return mounted
            .read(object.file_offset, object.span_bytes)
            .map(Some)
            .ok_or_else(|| {
                Error::Checkpoint(format!(
                    "cannot read {} from {}: outside its {} mounted bytes{}",
                    object.name,
                    file.path,
                    mounted.len(),
                    ztensor::memfs::read_failure(&file.path)
                ))
            });
    }
    let mut handle = std::fs::File::open(&file.path)
        .map_err(|err| Error::Checkpoint(format!("cannot open {}: {err}", file.path)))?;
    handle
        .seek(SeekFrom::Start(object.file_offset))
        .map_err(|err| Error::Checkpoint(format!("cannot seek in {}: {err}", file.path)))?;
    let mut bytes = vec![0u8; object.span_bytes as usize];
    handle.read_exact(&mut bytes).map_err(|err| {
        Error::Checkpoint(format!(
            "cannot read {} from {}: {err}",
            object.name, file.path
        ))
    })?;
    Ok(Some(bytes))
}

enum Discovered {
    One(PathBuf),
    Set(Vec<PathBuf>),
}

fn discover(snapshot_dir: &Path) -> Result<Discovered, Error> {
    if let Some(zt) = discover_zt_file(snapshot_dir) {
        return Ok(Discovered::One(zt));
    }
    let specialized = specialized_zt_files(snapshot_dir);
    if specialized.len() > 1 {
        return Err(Error::Checkpoint(format!(
            "{} holds {} serving artifacts and this load names none of them: {}. \
             Two artifacts of one model is what the naming is for — a different \
             backend, degree or precision — so `[model] weights` has to name the \
             file rather than the directory.",
            snapshot_dir.display(),
            specialized.len(),
            specialized
                .iter()
                .filter_map(|path| path.file_name())
                .map(|name| format!("`{}`", name.to_string_lossy()))
                .collect::<Vec<_>>()
                .join(", "),
        )));
    }
    if snapshot_dir.is_file() {
        return Ok(one_or_set(gguf_shard_set(snapshot_dir)?));
    }
    match discover_safetensors_files(snapshot_dir) {
        Ok(files) => Ok(Discovered::Set(files)),
        Err(safetensors_err) => match discover_gguf_files(snapshot_dir)? {
            Some(files) => Ok(one_or_set(files)),
            #[cfg(feature = "import")]
            None => torch_files(snapshot_dir)?
                .map(one_or_set)
                .ok_or(safetensors_err),
            #[cfg(not(feature = "import"))]
            None => Err(safetensors_err),
        },
    }
}

fn one_or_set(mut files: Vec<PathBuf>) -> Discovered {
    if files.len() == 1 {
        Discovered::One(files.remove(0))
    } else {
        Discovered::Set(files)
    }
}

pub fn parse_metadata(snapshot_dir: &Path) -> Result<Metadata, Error> {
    #[cfg(feature = "import")]
    if diffusers::is_pipeline(snapshot_dir) {
        return zt::describe(&diffusers::open(snapshot_dir)?);
    }
    match discover(snapshot_dir)? {
        Discovered::One(path) => zt::parse(&path),
        Discovered::Set(paths) => zt::parse_files(&paths),
    }
}

/// The metadata of the files `files` under `dir` alone: the checkpoint an
/// import naming the files it reads reads ([`crate::file::snapshot::open_files`]).
pub fn parse_metadata_files(dir: &Path, files: &[Vec<String>]) -> Result<Metadata, Error> {
    zt::describe(&crate::file::snapshot::open_files(dir, files)?)
}

pub fn parse_groups(snapshot_dir: &Path) -> Result<Vec<(String, Vec<String>)>, Error> {
    #[cfg(feature = "import")]
    if diffusers::is_pipeline(snapshot_dir) {
        return zt::describe_groups(&diffusers::open(snapshot_dir)?);
    }
    let paths = match discover(snapshot_dir)? {
        Discovered::One(path) => vec![path],
        Discovered::Set(paths) => paths,
    };
    let mut groups = Vec::new();
    for path in &paths {
        groups.extend(zt::parse_groups(path)?);
    }
    Ok(groups)
}

pub fn parse_attributes(snapshot_dir: &Path) -> Result<Attributes, Error> {
    #[cfg(feature = "import")]
    if diffusers::is_pipeline(snapshot_dir) {
        return Ok(Attributes::default());
    }
    match discover(snapshot_dir)? {
        Discovered::One(path) => zt::parse_attributes(&path),
        Discovered::Set(paths) => zt::parse_attributes_files(&paths),
    }
}

pub fn parse_tokenizer(snapshot_dir: &Path) -> Result<TokenizerTables, Error> {
    #[cfg(feature = "import")]
    if diffusers::is_pipeline(snapshot_dir) {
        return Ok(TokenizerTables::default());
    }
    let path = match discover(snapshot_dir)? {
        Discovered::One(path) => path,
        Discovered::Set(mut paths) => {
            paths.sort();
            paths.remove(0)
        }
    };
    zt::parse_tokenizer_tables(&path)
}

pub fn verify_declared_files(
    plan: &crate::plan::LoadPlan,
    snapshot_dir: &Path,
) -> Result<(), Error> {
    for file in &plan.files {
        let path = snapshot_dir.join(&file.path);
        let found = match ztensor::memfs::len(&path) {
            Some(mounted) => Ok(mounted),
            None => std::fs::metadata(&path).map(|meta| meta.len()),
        };
        match found {
            Ok(len) if len == file.size_bytes => {}
            Ok(len) => {
                return Err(Error::Checkpoint(format!(
                    "{} is {len} bytes on disk, the plan declares {}",
                    path.display(),
                    file.size_bytes
                )));
            }
            Err(err) => {
                return Err(Error::Checkpoint(format!("{}: {err}", path.display())));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(path: &Path) {
        std::fs::write(path, b"stand-in for an artifact").unwrap();
    }

    #[test]
    fn read_every_case() {
        a_directory_of_specializations_discovers_all_of_them();
        a_lone_specialization_is_the_answer_to_both_questions();
        a_fixed_name_wins_over_everything_beside_it();
        a_sidecar_beside_an_index_is_discovered();
    }

    fn a_sidecar_beside_an_index_is_discovered() {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("model-00001-of-00001.safetensors");
        let sidecar = dir.path().join("engram_token_map.safetensors");
        touch(&shard);
        touch(&sidecar);
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            br#"{"weight_map": {"a": "model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(
            discover_safetensors_files(dir.path()).unwrap(),
            vec![shard, sidecar]
        );
    }

    fn a_directory_of_specializations_discovers_all_of_them() {
        let dir = tempfile::tempdir().unwrap();
        let cuda = dir.path().join("glm.glm53-flash-u8g64-kv-bf16.cuda.zt");
        let vulkan = dir.path().join("glm.glm53-flash-u8g64-kv-bf16.vulkan.zt");
        touch(&cuda);
        touch(&vulkan);

        assert_eq!(discover_zt_files(dir.path()), vec![cuda, vulkan]);
        assert_eq!(
            discover_zt_file(dir.path()),
            None,
            "a caller that cannot say which one it means still gets a refusal"
        );
    }

    fn a_lone_specialization_is_the_answer_to_both_questions() {
        let dir = tempfile::tempdir().unwrap();
        let only = dir.path().join("glm.glm53-flash-u8g64-kv-bf16.cuda.zt");
        touch(&only);

        assert_eq!(discover_zt_files(dir.path()), vec![only.clone()]);
        assert_eq!(discover_zt_file(dir.path()), Some(only));
    }

    fn a_fixed_name_wins_over_everything_beside_it() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("archive.zt");
        touch(&archive);
        touch(&dir.path().join("glm.glm53-flash-u8g64-kv-bf16.cuda.zt"));
        assert_eq!(discover_zt_files(dir.path()), vec![archive.clone()]);

        let model = dir.path().join("model.zt");
        touch(&model);
        assert_eq!(discover_zt_files(dir.path()), vec![model]);
    }
}
