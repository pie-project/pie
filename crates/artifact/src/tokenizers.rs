//! A program's tokenizers at boot: each field of its state that holds a
//! [`TokenizerSpec`], read from the first candidate its `checkpoints(b, s)`
//! names (`b.read_tokenizer(s.tok, [...])`) that the checkpoint holds.
//!
//! A candidate is a file relative to the checkpoint's directory (the
//! directory itself, or the one a single checkpoint file sits in),
//! [`tokenizer::GGUF_METADATA`]: the `tokenizer.ggml.*` tables of the
//! checkpoint's own GGUF file, or a file pie ships beside its importers
//! ([`tokenizer::SHIPPED`]), for a release that holds its weights alone.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use tokenizer::canonical::CanonicalTokenizer;
use tokenizer::{Candidate, Source, Specials, Tokenizer, TokenizerSpec};

/// Every tokenizer `program` states, by its field's name, read against the
/// checkpoint at `weights` (a directory or one checkpoint file), or, for a
/// field `outside` names, against the file it gives.
fn read_all(
    program: &poem::star::Program,
    weights: &Path,
    outside: &BTreeMap<String, PathBuf>,
) -> Result<BTreeMap<String, Arc<Tokenizer>>> {
    program
        .tokenizers()
        .iter()
        .map(|(field, (spec, candidates))| {
            let of = || format!("the tokenizer `s.{field}`");
            let tokenizer = match outside.get(field) {
                Some(file) => Some(Place::File(file.clone()).read(spec)),
                None => held(spec, candidates, weights).transpose(),
            };
            let tokenizer = tokenizer.transpose().with_context(of)?;
            let tokenizer = tokenizer.ok_or_else(|| {
                anyhow!("{}: {}", of(), lacking(program, field, candidates, weights))
            })?;
            Ok((field.clone(), Arc::new(tokenizer)))
        })
        .collect()
}

/// That the checkpoint at `weights` holds none of the `candidates` the
/// tokenizer `field` of `program` is read from, and the release that does,
/// where the importer says which.
fn lacking(
    program: &poem::star::Program,
    field: &str,
    candidates: &[String],
    weights: &Path,
) -> String {
    let files = candidates.join(" or ");
    let of = (candidates.first()).and_then(|path| program.elsewhere(field, path));
    let of = of.map_or(String::new(), |of| {
        format!(", which is `{}` of {} at {}", of.file, of.repo, of.commit)
    });
    let tokenizer = match field {
        "tokenizer" => "its tokenizer".to_string(),
        _ => format!("the tokenizer `{field}`"),
    };
    format!(
        "{} does not hold {tokenizer}: it is read from {files}{of}",
        directory(weights).display()
    )
}

/// A tokenizer the model names, as a guest asks it.
pub struct Named {
    tokenizer: Arc<Tokenizer>,
    /// Each role the model gives a token of it, as its id.
    roles: BTreeMap<String, u32>,
    /// The padding and the token of what no piece spells, where they are
    /// special: a model may draw one, and a text says nothing by it.
    mute: Vec<u32>,
    vocab: OnceLock<(Vec<u32>, Vec<Vec<u8>>)>,
}

impl Named {
    pub fn new<'a>(
        tokenizer: Arc<Tokenizer>,
        roles: impl IntoIterator<Item = (&'a String, &'a String)>,
    ) -> Result<Self, tokenizer::contract::Fault> {
        let mut roles = tokenizer::contract::roles(roles, &tokenizer)?;
        if let Some(unk) = tokenizer.unk_id() {
            roles.entry("unk".to_string()).or_insert(unk);
        }
        let mute = (["pad", "unk"].iter())
            .filter_map(|role| roles.get(*role).copied())
            .filter(|id| tokenizer.special_token_ids().contains(id))
            .collect();
        Ok(Named {
            tokenizer,
            roles,
            mute,
            vocab: OnceLock::new(),
        })
    }

    #[must_use]
    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// The text of `tokens`, its markers written out and its mute ones not.
    #[must_use]
    pub fn decode(&self, tokens: &[u32]) -> String {
        let said: Vec<u32> = (tokens.iter().copied())
            .filter(|id| !self.mute.contains(id))
            .collect();
        self.tokenizer.decode(&said, Specials::Keep)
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

    /// The id of the token the model gives `role`, if it gives one; `unk`,
    /// where it states none, the one its tokenizer holds for it.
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
        let shipped: Vec<String> = shipped_dirs()
            .map(|dir| dir.display().to_string())
            .collect();
        let looked = if !candidates.iter().any(|c| c.starts_with(tokenizer::SHIPPED)) {
            String::new()
        } else if shipped.is_empty() {
            "; this pie has no importers, so it ships none".to_string()
        } else {
            format!("; pie ships none of them under {}", shipped.join(", "))
        };
        anyhow!(
            "the checkpoint at {} holds none of the tokenizer candidates {candidates:?}{looked}",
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

/// The tokenizers of `program` the checkpoint at `weights` holds none of the
/// candidates of, by their fields, each with the first of those.
pub fn lacked(program: &poem::star::Program, weights: &Path) -> Result<Vec<(String, String)>> {
    let mut lacked = Vec::new();
    for (field, (_, candidates)) in program.tokenizers() {
        if let Some(first) = candidates.first()
            && find(candidates, weights)?.is_none()
        {
            lacked.push((field.clone(), first.clone()));
        }
    }
    Ok(lacked)
}

/// Where a checkpoint holds a tokenizer: the first candidate it has.
enum Place<'a> {
    File(PathBuf),
    Shifted(PathBuf),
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
    // A pair the release holds one file of: no shipped file stands in for it.
    let mut half: Option<(PathBuf, PathBuf)> = None;
    for text in candidates {
        let candidate = Candidate::parse(text)?;
        if let (
            Candidate::ShippedFile(_) | Candidate::ShippedVocabMerges { .. },
            Some((has, lacks)),
        ) = (&candidate, &half)
        {
            bail!(
                "the release holds {} and not {}, which is read with it; pie's own \
                 ({text:?}) is read for a release that holds neither",
                has.display(),
                lacks.display()
            );
        }
        let place = match candidate {
            Candidate::File(relative) => {
                let path = dir.join(relative);
                path.is_file().then_some(Place::File(path))
            }
            Candidate::Shifted(relative) => {
                let path = dir.join(relative);
                path.is_file().then_some(Place::Shifted(path))
            }
            Candidate::VocabMerges { vocab, merges } => {
                let (vocab, merges) = (dir.join(vocab), dir.join(merges));
                match (vocab.is_file(), merges.is_file()) {
                    (true, true) => Some(Place::VocabMerges { vocab, merges }),
                    (true, false) => {
                        half.get_or_insert((vocab, merges));
                        None
                    }
                    (false, true) => {
                        half.get_or_insert((merges, vocab));
                        None
                    }
                    (false, false) => None,
                }
            }
            Candidate::CharMap { file, key } => {
                let file = dir.join(file);
                file.is_file().then_some(Place::CharMap { file, key })
            }
            Candidate::ShippedFile(relative) => shipped_dirs()
                .map(|dir| dir.join(relative))
                .find(|path| path.is_file())
                .map(Place::File),
            Candidate::ShippedVocabMerges { vocab, merges } => shipped_dirs()
                .map(|dir| (dir.join(vocab), dir.join(merges)))
                .find(|(vocab, merges)| vocab.is_file() && merges.is_file())
                .map(|(vocab, merges)| Place::VocabMerges { vocab, merges }),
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
            Place::Shifted(path) => Tokenizer::from_spec_file(&spec.at_the_models_ids()?, path),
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
                    scores: &tables.scores,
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

/// Where the files a `shipped:` candidate names are relative to: the
/// `tokenizers/` of each directory of importers.
fn shipped_dirs() -> impl Iterator<Item = PathBuf> {
    crate::catalog::importers()
        .into_iter()
        .map(|importers| importers.join("tokenizers"))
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
    let artifact = objects.is_some() || checkpoint::file::serve::is_artifact(weights);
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
                let why = lacking(program, field, candidates, weights);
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
    outside: &BTreeMap<String, PathBuf>,
) -> Result<Vec<(String, CanonicalTokenizer)>> {
    let several = program.tokenizers().len() > 1;
    read_all(program, weights, outside)?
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
    let prefix = match program.tokenizers().len() {
        1 => ONLY,
        _ => field,
    };
    CanonicalTokenizer::from_objects_under(prefix, |name| {
        let (_, bytes) = objects.iter().find(|(have, _)| have == name)?;
        Some(bytes.clone())
    })
    .ok()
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
                scores: &tables.scores,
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
        .flat_map(|dir| {
            ["tokenizer.json", "tekken.json", "tiktoken.model"].map(|file| dir.join(file))
        })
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
        "put the release's tokenizer.json, tekken.json or tiktoken.model in {}",
        directory(weights).display()
    )
}

/// The GGUF file whose metadata `weights` carries: `weights` itself when it
/// is one (the first part of it, where it is split), else the first (by name) `.gguf` of the directory, where a split
/// GGUF's first shard keeps the metadata.
fn gguf_of(weights: &Path) -> Result<Option<PathBuf>> {
    if weights.is_file() {
        if !is_gguf(weights)? {
            return Ok(None);
        }
        let parts = checkpoint::file::read::gguf_shard_set(weights)?;
        return Ok(parts.into_iter().next());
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
            shown: std::collections::BTreeSet::new(),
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
    fn a_release_of_weights_alone_reads_the_tokenizers_pie_ships() {
        // SDXL's single file holds no tokenizer. Its importer names CLIP's
        // vocabulary, shipped beside the importers, after the release's own.
        let _catalog = crate::catalog::tests::catalog();
        let program = crate::catalog::open_spec("sdxl").unwrap_or_else(|e| panic!("{e}"));
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("sdxl.safetensors");
        let shipped = stated(&program, None, &weights).unwrap_or_else(|e| panic!("{e:#}"));
        assert!(shipped.missing.is_empty(), "{:?}", shipped.missing);
        for field in ["tokenizer", "tokenizer_2"] {
            let ids = shipped.named[field].tokenizer().encode("a photo of a cat");
            assert_eq!(ids, [320, 1125, 539, 320, 2368], "{field}");
        }

        // A release's own files are read where it holds them: alike where
        // they are CLIP's, and no shipped file stands in for one it cannot read.
        let clip = shipped_dirs().next().unwrap().join("clip");
        let own = dir.path().join("tokenizer");
        for folder in ["tokenizer", "tokenizer_2"] {
            std::fs::create_dir(dir.path().join(folder)).unwrap();
            for file in ["vocab.json", "merges.txt"] {
                std::fs::copy(clip.join(file), dir.path().join(folder).join(file)).unwrap();
            }
        }
        let held = stated(&program, None, &weights).unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(held.identity, shipped.identity);
        let refused = || match stated(&program, None, &weights) {
            Ok(_) => panic!("a release's own vocabulary it cannot read starts"),
            Err(why) => format!("{why:#}"),
        };
        std::fs::write(own.join("vocab.json"), b"{not json").unwrap();
        let unread = refused();
        assert!(unread.contains(&own.display().to_string()), "{unread}");

        // Nor for a pair it holds one file of.
        std::fs::remove_file(own.join("merges.txt")).unwrap();
        let half = refused();
        assert!(half.contains("and not"), "{half}");
        assert!(half.contains("merges.txt"), "{half}");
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
        let objects: Vec<(String, Vec<u8>)> = compiled(&program, dir.path(), &BTreeMap::new())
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

        // One written when only the first was carried has it under
        // `tokenizer`: no field takes it, and each says to import again.
        let entry = (entry
            .replace("s.tokenizer", "s.text")
            .replace("s.text_2", "s.audio"))
        .replace("struct(tokenizer = ", "struct(text = ")
        .replace("tokenizer_2 = tok", "audio = tok");
        let source = poem::star::Source::files([("entry.poem", entry.as_str())]).unwrap();
        let renamed = poem_compiler::catalog::open_spelled(&source, "entry.poem")
            .unwrap_or_else(|e| panic!("{e:#}"));
        let old = stated(&renamed, Some(&partial), &artifact.path().join("model.zt"))
            .unwrap_or_else(|e| panic!("{e:#}"));
        assert!(old.named.is_empty());
        for field in ["text", "audio"] {
            let why = &old.missing[field];
            assert!(
                why.contains(&format!("no tokenizer `{field}`: import it again")),
                "{why}"
            );
        }

        // A release without its file starts too, and what reads text is
        // refused with the file's name; an import is refused at once.
        let bare = tempfile::tempdir().unwrap();
        let one = self::program(259, 258);
        let started = stated(&one, None, bare.path()).unwrap_or_else(|e| panic!("{e:#}"));
        let why = only("m", &started.named, &started.missing).err();
        let why = why.expect("a missing one").to_string();
        assert!(why.contains("it is read from tokenizer.json"), "{why}");
        assert!(compiled(&one, bare.path(), &BTreeMap::new()).is_err());
        // Its only tokenizer goes under one name, whatever its field's, and
        // its release is told apart by the file's bytes.
        std::fs::write(bare.path().join("tokenizer.json"), tokenizer_json()).unwrap();
        assert_eq!(
            compiled(&one, bare.path(), &BTreeMap::new()).unwrap()[0].0,
            "tokenizer"
        );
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
