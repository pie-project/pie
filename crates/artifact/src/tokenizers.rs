//! A program's tokenizers at boot: each field of its state that holds a
//! [`TokenizerSpec`], read from the first candidate its `checkpoints(b, s)`
//! names (`b.read_tokenizer(s.tok, [...])`) that the checkpoint holds.
//!
//! A candidate is a file relative to the checkpoint's directory (the
//! directory itself, or the one a single checkpoint file sits in), or
//! [`tokenizer::GGUF_METADATA`]: the `tokenizer.ggml.*` tables of the
//! checkpoint's own GGUF file.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use tokenizer::canonical::CanonicalTokenizer;
use tokenizer::{Candidate, Source, Specials, Tokenizer, TokenizerSpec};

/// Every tokenizer `program` states, by its field's name, read against the
/// checkpoint at `weights` (a directory or one checkpoint file).
pub fn read_all(
    program: &poem::star::Program,
    weights: &Path,
) -> Result<BTreeMap<String, Arc<Tokenizer>>> {
    program
        .tokenizers()
        .iter()
        .map(|(field, (spec, candidates))| {
            let tokenizer = read(spec, candidates, weights)
                .with_context(|| format!("the tokenizer `s.{field}`"))?;
            Ok((field.clone(), Arc::new(tokenizer)))
        })
        .collect()
}

/// A tokenizer the model names, as a guest asks it.
pub struct Named {
    tokenizer: Arc<Tokenizer>,
    /// Each role the model gives a token of it, as its id.
    roles: BTreeMap<String, u32>,
    vocab: OnceLock<(Vec<u32>, Vec<Vec<u8>>)>,
}

impl Named {
    pub fn new<'a>(
        tokenizer: Arc<Tokenizer>,
        roles: impl IntoIterator<Item = (&'a String, &'a String)>,
    ) -> Result<Self, tokenizer::contract::Fault> {
        let roles = tokenizer::contract::roles(roles, &tokenizer)?;
        Ok(Named {
            tokenizer,
            roles,
            vocab: OnceLock::new(),
        })
    }

    #[must_use]
    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    #[must_use]
    pub fn decode(&self, tokens: &[u32]) -> String {
        self.tokenizer.decode(tokens, Specials::Keep)
    }

    /// Every token the vocabulary spells, each with its bytes.
    pub fn vocabs(&self) -> impl Iterator<Item = (u32, &[u8])> {
        let (ids, bytes) = self.vocab.get_or_init(|| {
            let each = 0..self.tokenizer.vocab_size() as u32;
            each.filter_map(|id| Some((id, self.tokenizer.id_to_text(id)?.into_owned())))
                .unzip()
        });
        ids.iter().copied().zip(bytes.iter().map(Vec::as_slice))
    }

    #[must_use]
    pub fn token_bytes(&self, tokens: &[u32]) -> Vec<Vec<u8>> {
        let text = |&id| self.tokenizer.id_to_text(id).unwrap_or_default();
        tokens.iter().map(|id| text(id).into_owned()).collect()
    }

    /// The id of the token the model gives `role`, if it gives one.
    #[must_use]
    pub fn role(&self, role: &str) -> Option<u32> {
        self.roles.get(role).copied()
    }
}

/// The one tokenizer of the model `model`, which has `named` and lacks
/// `missing`: none or several is refused, and one that is missing with why.
pub fn only<'a>(
    model: &str,
    named: &'a BTreeMap<String, Arc<Named>>,
    missing: &BTreeMap<String, String>,
) -> Result<&'a Arc<Named>> {
    match (named.len(), missing.len()) {
        (1, 0) => Ok(named.values().next().expect("one")),
        (0, 0) => bail!("`{model}` has no tokenizer (`tokenizer.list()` names a model's)"),
        (0, 1) => bail!(
            "`{model}` reads text with a tokenizer it was started without: {}",
            missing.values().next().expect("one")
        ),
        _ => bail!(
            "`{model}` has the tokenizers {:?}: ask for one by name (`tokenizer.get(name)`)",
            {
                let mut names: Vec<_> = named.keys().chain(missing.keys()).collect();
                names.sort();
                names
            }
        ),
    }
}

/// Whether the checkpoint at `weights` ships a tokenizer `program`'s
/// statement of its own refuses: its size, its split or a special it pins.
/// One shipping none is refused by no statement.
#[must_use]
pub fn refuses(program: &poem::star::Program, weights: &Path) -> bool {
    program
        .tokenizers()
        .values()
        .any(|(spec, candidates)| held(spec, candidates, weights).is_err())
}

/// The tokenizer `spec` states, read from the first of `candidates` the
/// checkpoint at `weights` holds.
pub fn read(spec: &TokenizerSpec, candidates: &[String], weights: &Path) -> Result<Tokenizer> {
    held(spec, candidates, weights)?.ok_or_else(|| {
        anyhow!(
            "the checkpoint at {} holds none of the tokenizer candidates {candidates:?}",
            weights.display()
        )
    })
}

/// [`read`], none where the checkpoint holds no candidate.
fn held(spec: &TokenizerSpec, candidates: &[String], weights: &Path) -> Result<Option<Tokenizer>> {
    (find(candidates, weights)?)
        .map(|place| place.read(spec))
        .transpose()
}

/// Where a checkpoint holds a tokenizer: the first candidate it has.
enum Place<'a> {
    File(PathBuf),
    VocabMerges {
        vocab: PathBuf,
        merges: PathBuf,
    },
    CharMap {
        file: PathBuf,
        key: &'a str,
    },
    GgufJson {
        gguf: PathBuf,
        key: &'a str,
        json: String,
    },
    Gguf {
        gguf: PathBuf,
        tables: checkpoint::file::TokenizerTables,
    },
}

/// The first of `candidates` the checkpoint at `weights` holds.
fn find<'a>(candidates: &'a [String], weights: &Path) -> Result<Option<Place<'a>>> {
    if candidates.is_empty() {
        bail!(
            "the model's `checkpoints(b, s)` names no candidate to read it from \
             (`b.read_tokenizer(s.tok, [...])`)"
        );
    }
    let dir = directory(weights);
    for text in candidates {
        let place = match Candidate::parse(text)? {
            Candidate::File(relative) => {
                let path = dir.join(relative);
                path.is_file().then_some(Place::File(path))
            }
            Candidate::VocabMerges { vocab, merges } => {
                let (vocab, merges) = (dir.join(vocab), dir.join(merges));
                (vocab.is_file() && merges.is_file())
                    .then_some(Place::VocabMerges { vocab, merges })
            }
            Candidate::CharMap { file, key } => {
                let file = dir.join(file);
                file.is_file().then_some(Place::CharMap { file, key })
            }
            Candidate::GgufJson(key) => match gguf_of(weights)? {
                Some(gguf) => {
                    let attributes = checkpoint::file::zt::parse_attributes(&gguf)
                        .map_err(|why| anyhow!("reading {}: {why}", gguf.display()))?;
                    let json = attributes.text(key).map(str::to_string);
                    json.map(|json| Place::GgufJson { gguf, key, json })
                }
                None => None,
            },
            Candidate::GgufMetadata => match gguf_of(weights)? {
                Some(gguf) => {
                    let tables = checkpoint::file::zt::parse_tokenizer_tables(&gguf)
                        .map_err(|why| anyhow!("reading {}: {why}", gguf.display()))?;
                    (!tables.is_empty()).then_some(Place::Gguf { gguf, tables })
                }
                None => None,
            },
        };
        if place.is_some() {
            return Ok(place);
        }
    }
    Ok(None)
}

impl Place<'_> {
    /// The tokenizer it holds, as `spec` states it.
    fn read(&self, spec: &TokenizerSpec) -> Result<Tokenizer> {
        match self {
            Place::File(path) => Tokenizer::from_spec_file(spec, path),
            Place::VocabMerges { vocab, merges } => Tokenizer::from_spec_pair(spec, vocab, merges),
            Place::CharMap { file, key } => Tokenizer::from_spec_char_map(spec, file, key),
            Place::GgufJson { gguf, key, json } => {
                Tokenizer::from_spec(spec, Source::HfJson(json.as_bytes()))
                    .with_context(|| format!("reading {}'s {key}", gguf.display()))
            }
            Place::Gguf { gguf, tables } => Tokenizer::from_spec(
                spec,
                Source::Gguf(tokenizer::loader::gguf::Tables {
                    model: &tables.model,
                    pre: tables.pre.as_deref(),
                    tokens: &tables.tokens,
                    token_types: &tables.token_types,
                    merges: &tables.merges,
                }),
            )
            .with_context(|| format!("reading {}'s tokenizer.ggml tables", gguf.display())),
        }
    }

    /// What tells `tokenizer`, read from here, from another: the bytes of a
    /// `tokenizer.json`, else what an artifact would carry of it.
    fn identity(&self, tokenizer: &Tokenizer) -> Result<Vec<u8>> {
        if let Place::File(path) = self
            && path
                .file_name()
                .is_some_and(|name| name == "tokenizer.json")
        {
            return std::fs::read(path).with_context(|| format!("reading {}", path.display()));
        }
        objects_of(tokenizer)
    }
}

/// What an artifact would carry of `tokenizer`.
fn objects_of(tokenizer: &Tokenizer) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for (name, object) in tokenizer.to_canonical()?.objects() {
        frame(&mut bytes, name.as_bytes());
        frame(&mut bytes, object);
    }
    Ok(bytes)
}

/// Appends `part` to `bytes` behind its length.
fn frame(bytes: &mut Vec<u8>, part: &[u8]) {
    bytes.extend((part.len() as u64).to_le_bytes());
    bytes.extend(part);
}

/// Where the candidates of the checkpoint at `weights` are relative to.
fn directory(weights: &Path) -> &Path {
    if weights.is_dir() {
        weights
    } else {
        weights.parent().unwrap_or(Path::new("."))
    }
}

/// A program's tokenizers as it boots with them.
pub struct Stated {
    pub named: BTreeMap<String, Arc<Named>>,
    /// Why each of the others is not had. The model runs on token ids all
    /// the same, and what reads text is refused with it.
    pub missing: BTreeMap<String, String>,
    /// What tells them from another release's, of the same model.
    pub identity: Vec<u8>,
}

/// The tokenizers `program` states: those an artifact carries as `objects`,
/// or those the release at `weights` holds. One that neither has is missing;
/// one it has and `program`'s statement refuses is an error.
pub fn stated(
    program: &poem::star::Program,
    objects: Option<&[(String, Vec<u8>)]>,
    weights: &Path,
) -> Result<Stated> {
    let artifact = objects.is_some()
        || checkpoint::file::snapshot::open(weights)
            .ok()
            .and_then(|src| checkpoint::file::formats::artifact_formats(&src).ok())
            .flatten()
            .is_some();
    let mut stated = Stated {
        named: BTreeMap::new(),
        missing: BTreeMap::new(),
        identity: Vec::new(),
    };
    let several = program.tokenizers().len() > 1;
    for (field, (spec, candidates)) in program.tokenizers() {
        let of = || format!("the tokenizer `s.{field}`");
        let files = candidates.join(" or ");
        let (tokenizer, identity) = if artifact {
            let Some(canonical) = carried(program, field, objects.unwrap_or_default()) else {
                let why = format!(
                    "this artifact carries no tokenizer `{field}`: import it again from a \
                     release that holds {files}"
                );
                stated.missing.insert(field.clone(), why);
                continue;
            };
            let tokenizer = Tokenizer::from_canonical(&canonical)
                .and_then(|tokenizer| tokenizer.with_text(&spec.text, &spec.roles))
                .with_context(of)?;
            (spec.verify(&tokenizer)).with_context(|| format!("{} this artifact carries", of()))?;
            (tokenizer, Vec::new())
        } else {
            let Some(place) = find(candidates, weights).with_context(of)? else {
                let why = format!(
                    "{} does not hold the tokenizer `{field}`: it is read from {files}",
                    directory(weights).display()
                );
                stated.missing.insert(field.clone(), why);
                continue;
            };
            let tokenizer = place.read(spec).with_context(of)?;
            let identity = place.identity(&tokenizer).with_context(of)?;
            (tokenizer, identity)
        };
        if several {
            frame(&mut stated.identity, field.as_bytes());
            frame(&mut stated.identity, &identity);
        } else {
            stated.identity = identity;
        }
        let named = Named::new(Arc::new(tokenizer), &spec.roles)
            .map_err(|fault| anyhow!("{}: {fault}", of()))?;
        stated.named.insert(field.clone(), Arc::new(named));
    }
    Ok(stated)
}

/// The tokenizers an artifact of `program` carries, each with the name its
/// objects go under, read from the release at `weights`: all of them, or an
/// error naming the files.
pub fn compiled(
    program: &poem::star::Program,
    weights: &Path,
) -> Result<Vec<(String, CanonicalTokenizer)>> {
    let several = program.tokenizers().len() > 1;
    read_all(program, weights)?
        .into_iter()
        .map(|(field, tokenizer)| {
            let canonical = tokenizer
                .to_canonical()
                .with_context(|| format!("writing the tokenizer `s.{field}`"))?;
            let name = if several { field } else { ONLY.to_string() };
            Ok((name, canonical))
        })
        .collect()
}

/// The name the objects of an artifact's only tokenizer go under, whatever
/// its field's.
const ONLY: &str = "tokenizer";

/// The tokenizer `field` of `program` among an artifact's `objects`.
fn carried(
    program: &poem::star::Program,
    field: &str,
    objects: &[(String, Vec<u8>)],
) -> Option<CanonicalTokenizer> {
    let under = |prefix| {
        CanonicalTokenizer::from_objects_under(prefix, |name| {
            let (_, bytes) = objects.iter().find(|(have, _)| have == name)?;
            Some(bytes.clone())
        })
        .ok()
    };
    let stated = program.tokenizers();
    // An artifact written when only one was carried has the first there.
    let first = stated.keys().next().is_some_and(|first| first == field);
    let named = (stated.len() > 1).then(|| under(field)).flatten();
    named.or_else(|| {
        (stated.len() == 1 || (first && !stated.contains_key(ONLY)))
            .then(|| under(ONLY))
            .flatten()
    })
}

/// The tokenizer of a model that states none, as [`unstated`] finds it.
pub struct Unstated {
    /// It, and the file it was read from; none where nothing holds one.
    pub found: Option<(Tokenizer, PathBuf)>,
    /// Why a GGUF's own was passed over, where it has one.
    pub unread: Option<String>,
}

impl Unstated {
    /// What tells it from another: its file's bytes, or, out of a GGUF,
    /// what an artifact would carry of it.
    pub fn identity(&self) -> Result<Vec<u8>> {
        let Some((tokenizer, from)) = &self.found else {
            return Ok(b"none".to_vec());
        };
        if is_gguf(from)? {
            return objects_of(tokenizer);
        }
        std::fs::read(from).with_context(|| format!("reading {}", from.display()))
    }
}

/// The tokenizer of the checkpoint at `weights` (a directory or one
/// checkpoint file), where the model states none: what an import compiles
/// and a checkpoint served as it is reads.
///
/// A release's folder holds it in a file, else in its GGUF. A lone GGUF
/// holds its own: the folder it lies in may hold other models' files, so a
/// file there is taken only where the GGUF has none that can be read.
pub fn unstated(weights: &Path) -> Result<Unstated> {
    let lone = weights.is_file();
    let mut unread = None;
    if lone && !is_gguf(weights)? {
        return Ok(Unstated {
            found: None,
            unread,
        });
    }
    let beside = || -> Result<Option<(Tokenizer, PathBuf)>> {
        let Some(path) = file_of(directory(weights)) else {
            return Ok(None);
        };
        let tokenizer = Tokenizer::from_file(&path)
            .with_context(|| format!("cannot compile {}", path.display()))?;
        Ok(Some((tokenizer, path)))
    };
    let mut own = || -> Result<Option<(Tokenizer, PathBuf)>> {
        let Some(gguf) = gguf_weights(weights)? else {
            return Ok(None);
        };
        match own_of(&gguf) {
            Ok(own) => Ok(own.map(|tokenizer| (tokenizer, gguf))),
            Err(why) => {
                unread = Some(format!(
                    "the tokenizer {} holds cannot be read: {why:#}",
                    gguf.display()
                ));
                Ok(None)
            }
        }
    };
    let found = if lone {
        match own()? {
            Some(own) => Some(own),
            None => beside()?,
        }
    } else {
        match beside()? {
            Some(file) => Some(file),
            None => own()?,
        }
    };
    Ok(Unstated { found, unread })
}

/// The GGUF key under which one keeps its release's `tokenizer.json` whole.
const WHOLE_JSON: &str = "tokenizer.huggingface.json";

/// The tokenizer `gguf` holds, if it holds one: its release's
/// `tokenizer.json` whole, else its tables, which state no split and so are
/// read only as a model states them.
fn own_of(gguf: &Path) -> Result<Option<Tokenizer>> {
    let attributes = checkpoint::file::zt::parse_attributes(gguf)?;
    let tokenizer = match attributes.text(WHOLE_JSON) {
        Some(json) => tokenizer::loader::huggingface::from_slice(json.as_bytes())
            .with_context(|| format!("reading its {WHOLE_JSON}"))?,
        None => {
            let tables = checkpoint::file::zt::parse_tokenizer_tables(gguf)?;
            if tables.is_empty() {
                return Ok(None);
            }
            tokenizer::loader::gguf::from_tables(&tokenizer::loader::gguf::Tables {
                model: &tables.model,
                pre: tables.pre.as_deref(),
                tokens: &tables.tokens,
                token_types: &tables.token_types,
                merges: &tables.merges,
            })?
        }
    };
    // One no artifact can carry is none to a served checkpoint either.
    tokenizer.to_canonical()?;
    Ok(Some(tokenizer))
}

/// The GGUF the checkpoint at `weights` is, if it is one: a folder of
/// safetensors that a GGUF lies in is not.
fn gguf_weights(weights: &Path) -> Result<Option<PathBuf>> {
    let safetensors = weights.is_dir()
        && checkpoint::file::read::discover_safetensors_files(weights)
            .is_ok_and(|files| !files.is_empty());
    if safetensors {
        return Ok(None);
    }
    gguf_of(weights)
}

/// The tokenizer file of the release in `dir`.
fn file_of(dir: &Path) -> Option<PathBuf> {
    [dir.to_path_buf(), dir.join("tokenizer")]
        .iter()
        .flat_map(|dir| ["tokenizer.json", "tiktoken.model"].map(|file| dir.join(file)))
        .find(|path| path.is_file())
}

/// Whether [`unstated`] has anything to read at `weights`, told without
/// reading it.
pub fn may_hold(weights: &Path) -> bool {
    gguf_weights(weights).is_ok_and(|gguf| gguf.is_some())
        || (weights.is_dir() && file_of(weights).is_some())
}

/// Where a tokenizer missing from `weights` is to be put.
#[must_use]
pub fn wanted(weights: &Path) -> String {
    format!(
        "put the release's tokenizer.json or tiktoken.model in {}",
        directory(weights).display()
    )
}

/// The GGUF file whose metadata `weights` carries: `weights` itself when it
/// is one, else the first (by name) `.gguf` of the directory, where a split
/// GGUF's first shard keeps the metadata.
fn gguf_of(weights: &Path) -> Result<Option<PathBuf>> {
    if weights.is_file() {
        return Ok(is_gguf(weights)?.then(|| weights.to_path_buf()));
    }
    if !weights.is_dir() {
        return Ok(None);
    }
    let mut ggufs = Vec::new();
    for entry in
        std::fs::read_dir(weights).with_context(|| format!("listing {}", weights.display()))?
    {
        let path = entry?.path();
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            && path.is_file()
            && is_gguf(&path)?
        {
            ggufs.push(path);
        }
    }
    ggufs.sort();
    Ok(ggufs.into_iter().next())
}

fn is_gguf(path: &Path) -> Result<bool> {
    let mut magic = [0u8; 4];
    let mut file =
        std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    Ok(file.read_exact(&mut magic).is_ok() && &magic == b"GGUF")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizer::Kind;

    const SPLIT: &str = r"\p{L}+|\p{N}|\s+|[^\s\p{L}\p{N}]+";

    fn mapped(byte: u8) -> String {
        // GPT-2's byte-to-character alphabet.
        let direct = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        if direct(byte) {
            return char::from(byte).to_string();
        }
        let shifted = (0..byte).filter(|b| !direct(*b)).count() as u32;
        char::from_u32(256 + shifted).unwrap().to_string()
    }

    /// A byte-level vocabulary: 256 bytes, `ab`, `abc`, then `<|end|>`.
    fn tokens() -> (Vec<String>, Vec<String>) {
        let mut tokens: Vec<String> = (0u8..=255).map(mapped).collect();
        tokens.extend(["ab".into(), "abc".into()]);
        (tokens, vec!["a b".into(), "ab c".into()])
    }

    fn spec() -> TokenizerSpec {
        TokenizerSpec {
            kind: Kind::ByteBpe {
                split: Some(SPLIT.into()),
                prefer_whole_token: false,
                nfc: false,
                collapse_whitespace: false,
                lowercase: false,
                end_of_word: None,
            },
            vocab: 259,
            specials: BTreeMap::from([("<|end|>".to_string(), 258)]),
            roles: BTreeMap::new(),
            text: std::collections::BTreeSet::new(),
            offset: 0,
        }
    }

    fn tokenizer_json() -> Vec<u8> {
        let (tokens, merges) = tokens();
        let vocab: serde_json::Map<String, serde_json::Value> = tokens
            .iter()
            .enumerate()
            .map(|(id, t)| (t.clone(), serde_json::json!(id)))
            .collect();
        serde_json::to_vec(&serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 258, "content": "<|end|>", "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": SPLIT}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false,
                "byte_fallback": false, "vocab": vocab, "merges": merges}
        }))
        .unwrap()
    }

    /// A GGUF v3 with no tensors and the vocabulary as its tokenizer tables
    /// (`model` its `tokenizer.ggml.model`), or with none when `model` is
    /// `None`.
    fn gguf(model: Option<&str>) -> Vec<u8> {
        fn string(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        }
        fn kv_strings(out: &mut Vec<u8>, key: &str, items: &[String]) {
            string(out, key);
            out.extend(9u32.to_le_bytes());
            out.extend(8u32.to_le_bytes());
            out.extend((items.len() as u64).to_le_bytes());
            for item in items {
                string(out, item);
            }
        }
        let (mut tokens, merges) = tokens();
        tokens.extend(["<|end|>".into(), "[PAD259]".into()]);
        let mut types = vec![1i32; 258];
        types.extend([3, 5]);

        let mut kvs = Vec::new();
        let mut count = 1u64;
        string(&mut kvs, "general.architecture");
        kvs.extend(8u32.to_le_bytes());
        string(&mut kvs, "test");
        if let Some(model) = model {
            count += 5;
            string(&mut kvs, "tokenizer.ggml.model");
            kvs.extend(8u32.to_le_bytes());
            string(&mut kvs, model);
            string(&mut kvs, "tokenizer.ggml.pre");
            kvs.extend(8u32.to_le_bytes());
            string(&mut kvs, "whatever-it-names");
            kv_strings(&mut kvs, "tokenizer.ggml.tokens", &tokens);
            kv_strings(&mut kvs, "tokenizer.ggml.merges", &merges);
            string(&mut kvs, "tokenizer.ggml.token_type");
            kvs.extend(9u32.to_le_bytes());
            kvs.extend(5u32.to_le_bytes());
            kvs.extend((types.len() as u64).to_le_bytes());
            for t in &types {
                kvs.extend(t.to_le_bytes());
            }
        }
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(kvs);
        out.resize(out.len().div_ceil(32) * 32, 0);
        out
    }

    /// A GGUF v3 with no tensors whose metadata holds `json` as a string
    /// under `key`.
    fn gguf_holding(key: &str, json: &[u8]) -> Vec<u8> {
        fn string(out: &mut Vec<u8>, s: &[u8]) {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s);
        }
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend(2u64.to_le_bytes());
        string(&mut out, b"general.architecture");
        out.extend(8u32.to_le_bytes());
        string(&mut out, b"test");
        string(&mut out, key.as_bytes());
        out.extend(8u32.to_le_bytes());
        string(&mut out, json);
        out.resize(out.len().div_ceil(32) * 32, 0);
        out
    }

    fn candidates(list: &[&str]) -> Vec<String> {
        list.iter().map(|c| c.to_string()).collect()
    }

    #[test]
    fn a_gguf_checkpoint_reads_its_tokenizer_from_its_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model-q4.gguf");
        std::fs::write(&file, gguf(Some("gpt2"))).unwrap();
        let want = ["tokenizer.json", tokenizer::GGUF_METADATA];

        // The file itself, or the directory holding it.
        for weights in [file.as_path(), dir.path()] {
            let t = read(&spec(), &candidates(&want), weights).unwrap_or_else(|e| panic!("{e:#}"));
            assert_eq!(t.encode("abc ab<|end|>"), vec![257, 32, 256, 258]);
            assert_eq!(t.decode(&[257, 258], Specials::Skip), "abc");
        }

        // A tokenizer.json beside it is read first when named first, and
        // reads alike.
        std::fs::write(dir.path().join("tokenizer.json"), tokenizer_json()).unwrap();
        let json = read(&spec(), &candidates(&want), &file).unwrap();
        let gguf = read(&spec(), &candidates(&want[1..]), &file).unwrap();
        for text in ["abc ab<|end|>", "cab  ba 12!", ""] {
            assert_eq!(json.encode(text), gguf.encode(text), "{text:?}");
        }
    }

    #[test]
    fn a_candidate_the_checkpoint_does_not_hold_is_passed_over() {
        let dir = tempfile::tempdir().unwrap();
        let st = dir.path().join("model.safetensors");
        std::fs::write(&st, b"not a gguf").unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), tokenizer_json()).unwrap();
        // Not a GGUF: the metadata candidate is passed over.
        let order = candidates(&[tokenizer::GGUF_METADATA, "tokenizer.json"]);
        read(&spec(), &order, &st).unwrap();
        // A GGUF without tokenizer tables is passed over as well.
        let bare = dir.path().join("bare.gguf");
        std::fs::write(&bare, gguf(None)).unwrap();
        read(&spec(), &order, &bare).unwrap();

        let why = format!(
            "{:#}",
            read(&spec(), &candidates(&[tokenizer::GGUF_METADATA]), &bare)
                .err()
                .expect("refused")
        );
        assert!(
            why.contains("holds none of the tokenizer candidates"),
            "{why}"
        );
        let why = format!("{:#}", read(&spec(), &[], &bare).err().expect("refused"));
        assert!(why.contains("names no candidate"), "{why}");
    }

    #[test]
    fn a_gguf_of_another_tokenizer_model_is_refused_not_passed_over() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("m.gguf");
        std::fs::write(&file, gguf(Some("llama"))).unwrap();
        let why = format!(
            "{:#}",
            read(&spec(), &candidates(&[tokenizer::GGUF_METADATA]), &file)
                .err()
                .expect("refused")
        );
        assert!(why.contains("byte-level BPE (`gpt2`)"), "{why}");
    }

    /// A released GGUF and the tokenizer.json of the same model: every text
    /// encodes to the same ids through both sources. `PIE_GGUF_TOKENIZER_CHECK`
    /// names `<file.gguf>:<tokenizer.json>`.
    #[test]
    #[ignore = "reads a released GGUF named by PIE_GGUF_TOKENIZER_CHECK"]
    fn a_released_gguf_encodes_as_its_tokenizer_json() {
        let named = std::env::var("PIE_GGUF_TOKENIZER_CHECK").expect("set the variable");
        let (gguf, json) = named.split_once(':').expect("<file.gguf>:<tokenizer.json>");
        let json_bytes = std::fs::read(json).unwrap();
        let from_json = tokenizer::loader::huggingface::from_slice(&json_bytes).unwrap();
        let specials: BTreeMap<String, u32> = from_json
            .special_tokens()
            .map(|(id, bytes)| (String::from_utf8(bytes.to_vec()).unwrap(), id))
            .collect();
        // The spec the model file would state: the file's split, and NFC
        // where the file normalizes.
        let spec_of = |nfc| TokenizerSpec {
            kind: Kind::ByteBpe {
                split: from_json.split_regex().map(Into::into),
                prefer_whole_token: false,
                nfc,
                collapse_whitespace: false,
                lowercase: false,
                end_of_word: None,
            },
            vocab: from_json.vocab_size() as u32,
            specials: specials.clone(),
            roles: BTreeMap::new(),
            text: std::collections::BTreeSet::new(),
            offset: 0,
        };
        let (spec, from_json) = [true, false]
            .into_iter()
            .find_map(|nfc| {
                let spec = spec_of(nfc);
                Tokenizer::from_spec(&spec, Source::HfJson(&json_bytes))
                    .ok()
                    .map(|t| (spec, t))
            })
            .expect("the tokenizer.json is byte-level BPE with one split");
        let from_gguf = read(
            &spec,
            &candidates(&[tokenizer::GGUF_METADATA]),
            Path::new(gguf),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(from_gguf.vocab_size(), from_json.vocab_size());

        let texts = released_texts();
        let (mut ids, mut differ) = (0usize, Vec::new());
        for text in &texts {
            let (a, b) = (from_json.encode(text), from_gguf.encode(text));
            ids += a.len();
            if a != b {
                differ.push(text.clone());
            }
            assert_eq!(
                from_gguf.decode(&b, Specials::Keep),
                from_json.decode(&a, Specials::Keep)
            );
        }
        let skip_differs = (0..from_json.vocab_size() as u32)
            .filter(|id| {
                from_json.decode(&[*id], Specials::Skip) != from_gguf.decode(&[*id], Specials::Skip)
            })
            .collect::<Vec<_>>();
        eprintln!(
            "{} texts, {ids} ids, {} differ; ids decoded apart with specials skipped: {:?}",
            texts.len(),
            differ.len(),
            skip_differs
                .iter()
                .map(
                    |id| String::from_utf8_lossy(&from_json.id_to_token(*id).unwrap_or_default())
                        .into_owned()
                )
                .collect::<Vec<_>>()
        );
        assert!(differ.is_empty(), "{differ:?}");
    }

    /// The Qwen 3.5 program's tokenizer, read through boot's resolution from
    /// each directory `PIE_QWEN35_TOKENIZERS` names (`:`-separated), each
    /// holding a released tokenizer.json: the official one spells the spec's
    /// 248070 ids, a repack may append added tokens past them.
    #[test]
    #[ignore = "reads released tokenizer.json files named by PIE_QWEN35_TOKENIZERS"]
    fn qwen35_reads_its_released_tokenizers_and_their_repacks() {
        let dirs = std::env::var("PIE_QWEN35_TOKENIZERS").expect("set the variable");
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let program = poem_compiler::catalog::open_spelled(
            &poem::star::Source::dir(models),
            "qwen35(size=d0p8b).poem",
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let (spec, _) = &program.tokenizers()["tokenizer"];
        assert_eq!(spec.vocab, 248070);
        let mut read_ones = Vec::new();
        for dir in dirs.split(':') {
            let all = read_all(&program, Path::new(dir)).unwrap_or_else(|e| panic!("{dir}: {e:#}"));
            let t = Arc::clone(&all["tokenizer"]);
            eprintln!("{dir}: {} ids", t.vocab_size());
            read_ones.push(t);
        }
        let texts = released_texts();
        for t in &read_ones[1..] {
            for text in &texts {
                assert_eq!(t.encode(text), read_ones[0].encode(text), "{text:?}");
            }
        }
    }

    #[test]
    fn a_lone_gguf_s_own_tokenizer_comes_before_the_file_beside_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let file = dir.path().join("tokenizer.json");
        let from = |weights: &Path| {
            let read = unstated(weights).unwrap_or_else(|e| panic!("{e:#}"));
            (read.found.map(|(_, from)| from), read.unread.is_some())
        };
        // None of its own, and none beside it; then the file beside it.
        std::fs::write(&path, gguf_holding("general.name", b"tiny")).unwrap();
        assert_eq!(from(&path), (None, false));
        assert!(wanted(&path).contains(&dir.path().display().to_string()));
        std::fs::write(&file, tokenizer_json()).unwrap();
        assert_eq!(from(&path), (Some(file.clone()), false));
        // One that cannot be read is passed over, and said to be.
        std::fs::write(&path, gguf(Some("gpt2"))).unwrap();
        assert_eq!(from(&path), (Some(file.clone()), true));
        // Its own: the file may be another model's. A folder named as the
        // release is one release's, and its file comes first.
        std::fs::write(&path, gguf_holding(WHOLE_JSON, &tokenizer_json())).unwrap();
        assert_eq!(from(&path), (Some(path.clone()), false));
        assert_eq!(from(dir.path()), (Some(file.clone()), false));
        std::fs::remove_file(&file).unwrap();
        assert_eq!(from(dir.path()), (Some(path), false));
        // A GGUF that lies in a folder of safetensors is not its weights.
        std::fs::write(dir.path().join("model.safetensors"), b"").unwrap();
        assert_eq!(from(dir.path()), (None, false));
    }

    /// Texts and the ids transformers' `CLIPTokenizer` (5.27.1) spells them
    /// at (`add_special_tokens = False`) over SDXL's `tokenizer_2`.
    const CLIP_G_IDS: &[(&str, &[u32])] = &[
        ("Hello, world!", &[3306, 267, 1002, 0]),
        ("!!", &[0, 0]),
        ("wow !! ok", &[2781, 0, 0, 2481]),
        ("a!b", &[320, 0, 321]),
        ("what?!", &[768, 286, 0]),
        ("?!?", &[286, 0, 286]),
        ("...!", &[678, 0]),
        ("hi!\n", &[1883, 0]),
        ("  !  x", &[0, 343]),
        (
            "Hello World!!! 안녕!",
            &[3306, 1002, 0, 0, 0, 16071, 230, 167, 227, 499, 0],
        ),
        ("!'s", &[0, 568]),
        ("no marks", &[871, 5466]),
    ];

    #[test]
    #[ignore = "reads SDXL base 1.0's tokenizer folders from the directory SDXL_DIR names"]
    fn clip_g_spells_its_padding_where_a_prompt_says_it() {
        let dir = std::env::var("SDXL_DIR").expect("SDXL_DIR names the release");
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        for entry in ["sdxl(size=base_1p0)", "sd35(size=medium)"] {
            let source = poem::star::Source::dir(&models);
            let program = poem_compiler::catalog::open_spelled(&source, entry)
                .unwrap_or_else(|e| panic!("{e:#}"));
            let (spec, candidates) = &program.tokenizers()["tokenizer_2"];
            let released = read(spec, candidates, Path::new(&dir)).unwrap();
            // As an artifact carries it, too.
            let baked = Tokenizer::from_canonical(&released.to_canonical().unwrap()).unwrap();
            for tokenizer in [&released, &baked] {
                for (text, ids) in CLIP_G_IDS {
                    assert_eq!(tokenizer.encode(text), *ids, "{entry}: {text:?}");
                    let said = tokenizer.encode_marked(&[(tokenizer::Mark::Data, *text)]);
                    assert_eq!(said, *ids, "{entry}, as a prompt: {text:?}");
                }
            }
        }
    }

    /// A few hundred texts: prose in many scripts, code, whitespace runs,
    /// numbers, chat markup, and their combinations.
    fn released_texts() -> Vec<String> {
        let seeds = [
            "Hello, world!",
            "The quick brown fox jumps over the lazy dog.",
            "It's what they'd've done; we're sure you'll see I'm right.",
            "día café naïve résumé über façade Ångström",
            "e\u{301}cole n\u{303}andu A\u{30a} (decomposed accents)",
            "日本語のテキストを分割します。東京は大きい。",
            "中文测试：今天天气很好，我们去公园散步吧。",
            "한국어 문장을 토큰화합니다. 안녕하세요!",
            "مرحبا بالعالم، كيف حالك اليوم؟",
            "שלום עולם, מה שלומך?",
            "Привет, мир! Как дела? Ёжик в тумане.",
            "Γειά σου Κόσμε· αβγδε ΑΒΓΔΕ",
            "नमस्ते दुनिया, आप कैसे हैं?",
            "สวัสดีชาวโลก ภาษาไทยไม่มีช่องว่าง",
            "Tiếng Việt có dấu: Xin chào thế giới",
            "emoji 🌍🎵👨\u{200D}👩\u{200D}👧\u{200D}👦 🇯🇵 ✨ ❤️",
            "fn main() {\n    let x: Vec<u32> = (0..10).map(|i| i * i).collect();\n    println!(\"{x:?}\");\n}",
            "def f(a, b=2, *args, **kw):\n\treturn {'a': a, \"b\": [b, *args]}\n",
            "#include <stdio.h>\nint main(void){printf(\"%d\\n\", 42);return 0;}",
            "SELECT id, name FROM users WHERE age >= 18 ORDER BY name DESC;",
            "<div class=\"x\">&nbsp;<a href='/p?q=1&r=2'>link</a></div>",
            "{\"name\": \"test\", \"values\": [1, 2, 3], \"nested\": {\"k\": null}}",
            "3.14159265358979323846 1e-10 2.5e+03 -0.001 +42 0xDEADBEEF 1,000,000",
            "2024-12-14T15:50:00Z 192.168.0.1 user@example.com https://example.com/a_b",
            "    four spaces\n\n\n\ttab\t\ttabs   \r\n  trailing   ",
            "a\u{00A0}b\u{2003}c\u{3000}d\u{200B}e",
            "\n\n\n",
            "          ",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "!!!???...---___===+++",
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
            "<|endoftext|>text after end<|endoftext|>",
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
            "<|fim_prefix|>def add(a, b):\n<|fim_suffix|>\n<|fim_middle|>    return a + b",
            "<|vision_start|><|image_pad|><|vision_end|>describe",
            "<|im_start <|im_end| |im_start|> partial markers",
            "MiXeD CaSe WoRdS and ALLCAPS and lowercase",
            "don't DON'T Don'T 'quoted' \"double\"",
        ];
        let mut texts: Vec<String> = seeds.iter().map(|s| s.to_string()).collect();
        for (i, a) in seeds.iter().enumerate() {
            for b in seeds.iter().skip(i + 1).step_by(5) {
                texts.push(format!("{a} {b}"));
                texts.push(format!("{a}\n\n{b}"));
            }
            texts.push(a.repeat(3));
            texts.push(format!("  {a}  "));
        }
        texts
    }

    #[test]
    fn a_tokenizer_json_under_a_gguf_key_reads_as_the_file_does() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.gguf");
        std::fs::write(
            &file,
            gguf_holding("test.tokenizer.json", &tokenizer_json()),
        )
        .unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), tokenizer_json()).unwrap();
        let held = read(
            &spec(),
            &candidates(&["gguf-json:test.tokenizer.json"]),
            &file,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let json = read(&spec(), &candidates(&["tokenizer.json"]), &file).unwrap();
        for text in ["abc ab<|end|>", "cab  ba 12!", ""] {
            assert_eq!(held.encode(text), json.encode(text), "{text:?}");
        }
        // A key the metadata does not hold is passed over, and so is a
        // checkpoint that is no GGUF.
        let order = candidates(&["gguf-json:other.tokenizer.json", "tokenizer.json"]);
        read(&spec(), &order, &file).unwrap();
        let st = dir.path().join("model.safetensors");
        std::fs::write(&st, b"not a gguf").unwrap();
        read(&spec(), &order, &st).unwrap();
        let why = format!(
            "{:#}",
            read(
                &spec(),
                &candidates(&["gguf-json:other.tokenizer.json"]),
                &file
            )
            .err()
            .expect("refused")
        );
        assert!(
            why.contains("holds none of the tokenizer candidates"),
            "{why}"
        );
        assert!(Candidate::parse("gguf-json:").is_err());
    }

    /// `PIE_GGUF_JSON_CHECK` names a released `tokenizer.json`: held under a
    /// GGUF key, it spells every text as the file does.
    #[test]
    #[ignore = "reads the tokenizer.json `PIE_GGUF_JSON_CHECK` names"]
    fn a_released_tokenizer_json_under_a_gguf_key_reads_as_the_file_does() {
        let named = std::env::var("PIE_GGUF_JSON_CHECK").expect("PIE_GGUF_JSON_CHECK");
        let bytes = std::fs::read(&named).unwrap();
        let from_file = Tokenizer::from_file(Path::new(&named)).unwrap();
        let spec = TokenizerSpec {
            kind: Kind::ByteBpe {
                split: None,
                prefer_whole_token: false,
                nfc: false,
                collapse_whitespace: false,
                lowercase: false,
                end_of_word: None,
            },
            vocab: from_file.vocab_size() as u32,
            specials: BTreeMap::new(),
            roles: BTreeMap::new(),
            text: std::collections::BTreeSet::new(),
            offset: 0,
        };
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.gguf");
        std::fs::write(&file, gguf_holding("arch.tokenizer.json", &bytes)).unwrap();
        let held = read(
            &spec,
            &candidates(&["gguf-json:arch.tokenizer.json"]),
            &file,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(held.vocab_size(), from_file.vocab_size());
        for text in released_texts() {
            assert_eq!(held.encode(&text), from_file.encode(&text), "{text:?}");
        }
    }

    /// Each release's one file, read as an entry states it and as it states
    /// itself, over every text above and every added token it holds. What the
    /// statement alone knows (text tokens, an offset) is the only difference.
    #[test]
    #[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
    fn a_release_s_tokenizer_reads_as_stated_as_it_does_unstated() {
        let root = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
        let within = |dir: &Path| {
            let mut each: Vec<PathBuf> = (std::fs::read_dir(dir).unwrap())
                .map(|entry| entry.unwrap().path())
                .filter(|path| path.is_dir())
                .collect();
            each.sort();
            each
        };
        let releases: Vec<PathBuf> = (within(Path::new(&root)).iter())
            .flat_map(|repo| within(repo))
            .collect();
        let mut statements: Vec<(String, TokenizerSpec, Vec<String>)> = Vec::new();
        for stem in crate::catalog::entries() {
            let program =
                crate::catalog::open_spec(&stem).unwrap_or_else(|why| panic!("{}", why.0));
            for (spec, candidates) in program.tokenizers().values() {
                let known =
                    (statements.iter()).any(|(_, have, from)| have == spec && from == candidates);
                if !known {
                    statements.push((stem.to_string(), spec.clone(), candidates.clone()));
                }
            }
        }
        let (mut read, mut unread, mut differs) = (0, Vec::new(), Vec::new());
        for release in &releases {
            let name = release.strip_prefix(&root).unwrap().display().to_string();
            let file = ["tokenizer.json", "tiktoken.model"]
                .map(|file| release.join(file))
                .into_iter()
                .find(|file| file.is_file());
            let Some(file) = file else { continue };
            let unstated = Tokenizer::from_file(&file);
            let mut stated = 0;
            for (entry, spec, candidates) in &statements {
                // Another family's, told without reading the file again.
                let foreign =
                    spec.offset == 0 && unstated.as_ref().is_ok_and(|t| spec.verify(t).is_err());
                if foreign {
                    continue;
                }
                let Ok(Some(tokenizer)) = held(spec, candidates, release) else {
                    continue;
                };
                stated += 1;
                // Kimi K3's ranks, which state no pipeline of their own.
                let Ok(unstated) = &unstated else {
                    println!("{name}: read as `{entry}` states it alone");
                    continue;
                };
                let mut texts = released_texts();
                for token in unstated.added_tokens() {
                    let t = &token.content;
                    texts.extend([
                        t.clone(),
                        format!("a{t}b"),
                        format!(" {t} "),
                        format!("한{t}🌍"),
                    ]);
                }
                texts.extend((1..200).step_by(13).map(|n| format!("a{}b", " ".repeat(n))));
                texts.extend(["  leading", " 안녕", "\t\tx", " \n \n "].map(str::to_string));
                let found: Vec<_> = (texts.iter())
                    .filter(|text| tokenizer.encode(text) != unstated.encode(text))
                    .collect();
                if let Some(text) = found.first() {
                    differs.push(format!(
                        "{name}: `{entry}` spells {} of {} texts otherwise: {text:?} is {:?}, \
                         unstated {:?}",
                        found.len(),
                        texts.len(),
                        tokenizer.encode(text),
                        unstated.encode(text)
                    ));
                }
            }
            match stated {
                0 => unread.push(name),
                _ => read += 1,
            }
        }
        println!("{read} releases read as stated; no entry states {unread:#?}");
        assert!(read > 0, "no release under {root}");
        assert!(differs.is_empty(), "{}", differs.join("\n"));
    }

    /// A program whose one tokenizer states `vocab` ids and pins `<|end|>`
    /// at `end`, read from `tokenizer.json`.
    fn program(vocab: u32, end: u32) -> poem::star::Program {
        let entry = format!(
            "def read(b, s):\n    b.read_tokenizer(s.tok, [\"tokenizer.json\"])\n\
             def model():\n    return program(struct(tok = tokenizer.byte_bpe(split = {SPLIT:?}, vocab = {vocab}, \
             specials = {{\"<|end|>\": {end}}})), lambda s, inputs: None, checkpoints = read)\n"
        );
        let source = poem::star::Source::files([("entry.poem", entry.as_str())]).unwrap();
        poem_compiler::catalog::open_spelled(&source, "entry.poem")
            .unwrap_or_else(|e| panic!("{e:#}"))
    }

    #[test]
    fn a_program_is_ruled_out_by_a_tokenizer_its_statement_refuses() {
        let dir = std::env::temp_dir().join(format!("pie-tok-refuses-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Shipping none refuses none.
        assert!(!refuses(&program(300, 258), &dir));
        std::fs::write(dir.join("tokenizer.json"), tokenizer_json()).unwrap();
        assert!(!refuses(&program(259, 258), &dir));
        assert!(refuses(&program(300, 258), &dir), "a larger vocabulary");
        assert!(refuses(&program(259, 257), &dir), "a special elsewhere");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_folder_tokenizer_it_cannot_read_stops_boot_and_names_the_file() {
        // A file the release holds is read: one that is not a tokenizer, or
        // is another's, stops boot with the field, the file and the cause.
        // Only one the release lacks lets the model start on token ids.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("tokenizer.json");
        let why = |program: &poem::star::Program| match stated(program, None, dir.path()) {
            Ok(_) => panic!("a tokenizer it cannot read starts"),
            Err(why) => format!("{why:#}"),
        };
        std::fs::write(&file, b"{not json").unwrap();
        let broken = why(&program(259, 258));
        assert!(broken.contains("`s.tok`"), "{broken}");
        assert!(broken.contains(&file.display().to_string()), "{broken}");
        assert!(broken.contains("parsing tokenizer JSON"), "{broken}");
        std::fs::write(&file, tokenizer_json()).unwrap();
        let another = why(&program(300, 258));
        assert!(another.contains(&file.display().to_string()), "{another}");
        assert!(another.contains("300-token vocabulary"), "{another}");
        std::fs::remove_file(&file).unwrap();
        let started = stated(&program(259, 258), None, dir.path()).unwrap();
        assert!(started.missing.contains_key("tok"), "{:?}", started.missing);
    }

    #[test]
    fn a_program_s_tokenizers_are_asked_for_by_name() {
        // Two named, with the role `end` on another token in each.
        let entry = format!(
            "def read(b, s):\n    b.read_tokenizer(s.tokenizer, [\"tokenizer.json\"])\n    \
             b.read_tokenizer(s.tokenizer_2, [\"tokenizer_2/tokenizer.json\"])\n\
             def tok(end):\n    return tokenizer.byte_bpe(split = {SPLIT:?}, vocab = 259, \
             specials = {{\"<|end|>\": 258}}, roles = {{\"end\": end}})\n\
             def model():\n    return program(struct(tokenizer = tok(\"<|end|>\"), tokenizer_2 = tok(\"a\")), \
             lambda s, inputs: None, checkpoints = read)\n"
        );
        let source = poem::star::Source::files([("entry.poem", entry.as_str())]).unwrap();
        let program = poem_compiler::catalog::open_spelled(&source, "entry.poem")
            .unwrap_or_else(|e| panic!("{e:#}"));
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("tokenizer_2")).unwrap();
        for file in ["tokenizer.json", "tokenizer_2/tokenizer.json"] {
            std::fs::write(dir.path().join(file), tokenizer_json()).unwrap();
        }
        let release = stated(&program, None, dir.path()).unwrap_or_else(|e| panic!("{e:#}"));
        assert!(release.missing.is_empty(), "{:?}", release.missing);
        let named = release.named;
        assert_eq!(
            named.keys().collect::<Vec<_>>(),
            ["tokenizer", "tokenizer_2"]
        );
        assert_eq!(named["tokenizer"].role("end"), Some(258));
        let a = named["tokenizer_2"].tokenizer().encode("a");
        assert_eq!(named["tokenizer_2"].role("end"), Some(a[0]));
        assert_eq!(named["tokenizer"].role("pad"), None);

        // An artifact carries both, and needs no folder of the release's.
        let artifact = tempfile::tempdir().unwrap();
        let objects: Vec<(String, Vec<u8>)> = compiled(&program, dir.path())
            .unwrap_or_else(|e| panic!("{e:#}"))
            .iter()
            .flat_map(|(prefix, canonical)| canonical.objects_under(prefix))
            .collect();
        let boot = |objects: &[(String, Vec<u8>)]| {
            stated(&program, Some(objects), &artifact.path().join("model.zt"))
                .unwrap_or_else(|e| panic!("{e:#}"))
        };
        let carried = boot(&objects);
        assert!(carried.missing.is_empty(), "{:?}", carried.missing);
        assert_eq!(carried.named["tokenizer_2"].role("end"), Some(a[0]));
        assert_eq!(carried.named["tokenizer"].role("end"), Some(258));

        // One that carries its first tokenizer alone: the other is
        // missing, and asking for it says how to have it.
        let partial: Vec<_> = objects
            .into_iter()
            .filter(|(name, _)| name.starts_with("tokenizer/"))
            .collect();
        let carried = boot(&partial);
        assert_eq!(carried.named.keys().collect::<Vec<_>>(), ["tokenizer"]);
        let why = &carried.missing["tokenizer_2"];
        assert!(why.contains("tokenizer_2/tokenizer.json"), "{why}");
        assert!(why.contains("import"), "{why}");

        // A release without its file starts too, and what reads text is
        // refused with the file's name; an import is refused at once.
        let bare = tempfile::tempdir().unwrap();
        let one = self::program(259, 258);
        let started = stated(&one, None, bare.path()).unwrap_or_else(|e| panic!("{e:#}"));
        let why = only("m", &started.named, &started.missing).err();
        let why = why.expect("a missing one").to_string();
        assert!(why.contains("it is read from tokenizer.json"), "{why}");
        assert!(compiled(&one, bare.path()).is_err());
        // Its only tokenizer goes under the names every artifact had, and
        // its release is told apart by the file's bytes.
        std::fs::write(bare.path().join("tokenizer.json"), tokenizer_json()).unwrap();
        assert_eq!(compiled(&one, bare.path()).unwrap()[0].0, "tokenizer");
        let read = stated(&one, None, bare.path()).unwrap();
        assert_eq!(read.identity, tokenizer_json());

        // Asked without a name, several are refused with their names, and so
        // are none.
        let none = BTreeMap::new();
        let why = only("m", &named, &none).err().expect("several").to_string();
        assert!(why.contains(r#"["tokenizer", "tokenizer_2"]"#), "{why}");
        assert!(why.contains("tokenizer.get(name)"), "{why}");
        let why = only("m", &BTreeMap::new(), &none)
            .err()
            .expect("none")
            .to_string();
        assert!(why.contains("has no tokenizer"), "{why}");
        let one = BTreeMap::from([("tokenizer".to_string(), named["tokenizer"].clone())]);
        assert!(only("m", &one, &none).is_ok());
    }
}
