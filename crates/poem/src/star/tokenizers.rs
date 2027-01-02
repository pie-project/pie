//! A model's tokenizers as resources: `tokenizer.byte_bpe(...)` and its
//! siblings build a [`tokenizer::TokenizerSpec`], each field of a program's
//! state that holds one is a tokenizer the model names, and
//! `b.read_tokenizer(s.tok, [paths])` in `checkpoints(b, s)` states where its
//! vocabulary is read from: candidates tried in order, each a path relative to
//! the checkpoint's directory or `"gguf:tokenizer.ggml"`, the tokenizer tables
//! of the checkpoint's own GGUF metadata.

use std::collections::BTreeMap;
use std::fmt;

use allocative::Allocative;
use either::Either;
use starlark::any::ProvidesStaticType;
use starlark::environment::{GlobalsBuilder, Methods, MethodsBuilder, MethodsStatic};
use starlark::starlark_simple_value;
use starlark::values::UnpackValue;
use starlark::values::dict::UnpackDictEntries;
use starlark::values::list_or_tuple::UnpackListOrTuple;
use starlark::values::none::NoneOr;
use starlark::values::{FrozenValue, NoSerialize, StarlarkValue, Value, ValueLike};
use starlark_derive::{starlark_module, starlark_value};
use tokenizer::{Kind, Prepend, Split, TokenizerSpec};

/// A tokenizer a model states: what `tokenizer.byte_bpe(...)` and its
/// siblings return.
#[derive(Debug, Clone, PartialEq, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct SpecValue(#[allocative(skip)] pub(crate) TokenizerSpec);

starlark_simple_value!(SpecValue);

impl fmt::Display for SpecValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match &self.0.kind {
            Kind::ByteBpe { .. } => "byte_bpe",
            Kind::CharBpe { .. } => "char_bpe",
            Kind::Unigram { .. } => "unigram",
            Kind::WordPiece { .. } => "wordpiece",
            Kind::SentencePieceBpe { .. } => "sentencepiece_bpe",
        };
        write!(f, "tokenizer.{kind}(vocab = {})", self.0.vocab)
    }
}

#[starlark_value(type = "tokenizer_spec")]
impl<'v> StarlarkValue<'v> for SpecValue {}

/// The `tokenizer` global: the namespace of the tokenizer kinds.
#[derive(Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct Namespace;

starlark_simple_value!(Namespace);

impl fmt::Display for Namespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("tokenizer")
    }
}

#[starlark_value(type = "tokenizer")]
impl<'v> StarlarkValue<'v> for Namespace {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("tokenizer", kinds);
        Some(RES.methods())
    }
}

/// The tokens a tokenizer gives roles: each a token, or the tokens in order a
/// role is spelled by.
type Roles = UnpackDictEntries<String, Either<String, UnpackListOrTuple<String>>>;

/// `roles` by name, the tokens of one spelled by several under `start`,
/// `start.1` and so on.
fn named(roles: Roles) -> BTreeMap<String, String> {
    let spelled = |(role, tokens): (String, Either<String, UnpackListOrTuple<String>>)| {
        let tokens = tokens.either(|one| vec![one], |several| several.items);
        (tokens.into_iter().enumerate()).map(move |(at, token)| match at {
            0 => (role.clone(), token),
            at => (format!("{role}.{at}"), token),
        })
    };
    roles.entries.into_iter().flat_map(spelled).collect()
}

fn spec(
    vocab: u32,
    specials: UnpackDictEntries<String, u32>,
    roles: Roles,
    text: UnpackListOrTuple<String>,
    kind: Kind,
) -> SpecValue {
    SpecValue(TokenizerSpec {
        kind,
        vocab,
        specials: specials.entries.into_iter().collect(),
        roles: named(roles),
        text: text.items.into_iter().collect(),
        shown: Default::default(),
        offset: 0,
    })
}

/// `spec`, its ids `offset` higher than the source's.
fn shifted(spec: SpecValue, offset: u32) -> SpecValue {
    SpecValue(TokenizerSpec { offset, ..spec.0 })
}

const METASPACE: &str = "\u{2581}";

/// A split as a model states it: one regex, or a list of them applied in
/// turn.
fn split_of(split: NoneOr<Value<'_>>) -> anyhow::Result<Option<Split>> {
    let Some(split) = split.into_option() else {
        return Ok(None);
    };
    if let Some(one) = split.unpack_str() {
        return Ok(Some(Split::One(one.to_string())));
    }
    let steps = UnpackListOrTuple::<String>::unpack_value(split)
        .ok()
        .flatten()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "a split is a regex or a list of them, not {}",
                split.get_type()
            )
        })?;
    anyhow::ensure!(!steps.items.is_empty(), "a split states at least one regex");
    Ok(Some(Split::from(steps.items)))
}

#[starlark_module]
fn kinds(builder: &mut MethodsBuilder) {
    /// Byte-level BPE (GPT-2, tiktoken, CLIP's with `lowercase`,
    /// `collapse_whitespace`, `nfc` and `end_of_word = "</w>"`). `split` is
    /// one regex, or a list of them applied in turn as a file's sequence of
    /// splits does.
    /// `offset` (here, `char_bpe` and `sentencepiece_bpe`): how much higher
    /// the model's ids are than the source's, each id below it a special
    /// `specials` states.
    /// `text` (in every kind): the added tokens that are ordinary text to the
    /// release, matched in what a request says; any other is a marker, which
    /// only a template spells.
    /// `shown`: the added tokens its release flags no special, which a GGUF
    /// calls control all the same.
    fn byte_bpe<'v>(
        #[starlark(this)] _this: Value<'v>,
        #[starlark(require = named)] vocab: u32,
        #[starlark(require = named, default = NoneOr::None)] split: NoneOr<Value<'v>>,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        specials: UnpackDictEntries<String, u32>,
        #[starlark(require = named, default = UnpackDictEntries::default())] roles: Roles,
        #[starlark(require = named, default = UnpackListOrTuple::default())]
        text: UnpackListOrTuple<String>,
        #[starlark(require = named, default = UnpackListOrTuple::default())]
        shown: UnpackListOrTuple<String>,
        #[starlark(require = named, default = false)] prefer_whole_token: bool,
        #[starlark(require = named, default = false)] nfc: bool,
        #[starlark(require = named, default = false)] collapse_whitespace: bool,
        #[starlark(require = named, default = false)] lowercase: bool,
        #[starlark(require = named, default = NoneOr::None)] end_of_word: NoneOr<String>,
        #[starlark(require = named, default = 0)] offset: u32,
    ) -> anyhow::Result<SpecValue> {
        let mut spec = shifted(
            spec(
                vocab,
                specials,
                roles,
                text,
                Kind::ByteBpe {
                    split: split_of(split)?,
                    prefer_whole_token,
                    nfc,
                    collapse_whitespace,
                    lowercase,
                    end_of_word: end_of_word.into_option(),
                },
            ),
            offset,
        );
        spec.0.shown = shown.items.into_iter().collect();
        Ok(spec)
    }

    /// BPE over characters, split on whitespace; `space_as` the token each
    /// space of the text is spelled as, where the release spells it so.
    fn char_bpe<'v>(
        #[starlark(this)] _this: Value<'v>,
        #[starlark(require = named)] vocab: u32,
        #[starlark(require = named, default = NoneOr::None)] split: NoneOr<Value<'v>>,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        specials: UnpackDictEntries<String, u32>,
        #[starlark(require = named, default = UnpackDictEntries::default())] roles: Roles,
        #[starlark(require = named, default = UnpackListOrTuple::default())]
        text: UnpackListOrTuple<String>,
        #[starlark(require = named, default = NoneOr::None)] unk_id: NoneOr<u32>,
        #[starlark(require = named, default = NoneOr::None)] space_as: NoneOr<String>,
        #[starlark(require = named, default = 0)] offset: u32,
    ) -> anyhow::Result<SpecValue> {
        Ok(shifted(
            spec(
                vocab,
                specials,
                roles,
                text,
                Kind::CharBpe {
                    split: split_of(split)?,
                    unk_id: unk_id.into_option(),
                    space_as: space_as.into_option(),
                },
            ),
            offset,
        ))
    }

    /// A unigram language model (SentencePiece's, T5's).
    fn unigram<'v>(
        #[starlark(this)] _this: Value<'v>,
        #[starlark(require = named)] vocab: u32,
        #[starlark(require = named)] prepend_always: bool,
        #[starlark(require = named)] unk_id: u32,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        specials: UnpackDictEntries<String, u32>,
        #[starlark(require = named, default = UnpackDictEntries::default())] roles: Roles,
        #[starlark(require = named, default = UnpackListOrTuple::default())]
        text: UnpackListOrTuple<String>,
        #[starlark(require = named, default = METASPACE.to_owned())] replacement: String,
        #[starlark(require = named, default = false)] byte_fallback: bool,
    ) -> anyhow::Result<SpecValue> {
        Ok(spec(
            vocab,
            specials,
            roles,
            text,
            Kind::Unigram {
                replacement,
                prepend_always,
                unk_id,
                byte_fallback,
            },
        ))
    }

    /// WordPiece (BERT's).
    fn wordpiece<'v>(
        #[starlark(this)] _this: Value<'v>,
        #[starlark(require = named)] vocab: u32,
        #[starlark(require = named)] unk_id: u32,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        specials: UnpackDictEntries<String, u32>,
        #[starlark(require = named, default = UnpackDictEntries::default())] roles: Roles,
        #[starlark(require = named, default = UnpackListOrTuple::default())]
        text: UnpackListOrTuple<String>,
        #[starlark(require = named, default = "##".to_owned())] prefix: String,
        #[starlark(require = named, default = false)] lowercase: bool,
    ) -> anyhow::Result<SpecValue> {
        Ok(spec(
            vocab,
            specials,
            roles,
            text,
            Kind::WordPiece {
                prefix,
                unk_id,
                lowercase,
            },
        ))
    }

    /// SentencePiece-style BPE: spaces as a marker, bytes it cannot spell as
    /// `<0xNN>` pieces. `prepend` is `"none"`, `"always"` or `"first"`;
    /// unstated, the release's `tokenizer.json` states it.
    /// `split_cjk`, whether a piece of two CJK characters or more encodes as
    /// its characters' pieces.
    fn sentencepiece_bpe<'v>(
        #[starlark(this)] _this: Value<'v>,
        #[starlark(require = named)] vocab: u32,
        #[starlark(require = named, default = NoneOr::None)] prepend: NoneOr<String>,
        #[starlark(require = named)] unk_id: u32,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        specials: UnpackDictEntries<String, u32>,
        #[starlark(require = named, default = UnpackDictEntries::default())] roles: Roles,
        #[starlark(require = named, default = UnpackListOrTuple::default())]
        text: UnpackListOrTuple<String>,
        #[starlark(require = named, default = METASPACE.to_owned())] replacement: String,
        #[starlark(require = named, default = false)] split_cjk: bool,
        #[starlark(require = named, default = 0)] offset: u32,
    ) -> anyhow::Result<SpecValue> {
        let prepend = match prepend.into_option().as_deref() {
            None => None,
            Some("none") => Some(Prepend::None),
            Some("always") => Some(Prepend::Always),
            Some("first") => Some(Prepend::First),
            Some(other) => anyhow::bail!(
                "`tokenizer.sentencepiece_bpe(prepend = {other:?})`: `prepend` is \"none\", \
                 \"always\" or \"first\""
            ),
        };
        Ok(shifted(
            spec(
                vocab,
                specials,
                roles,
                text,
                Kind::SentencePieceBpe {
                    replacement,
                    prepend,
                    unk_id,
                    split_cjk,
                },
            ),
            offset,
        ))
    }
}

pub(crate) fn globals(builder: &mut GlobalsBuilder) {
    builder.set("tokenizer", Namespace);
}

/// The read of the tokenizer `field` from `paths`, `field` one of `fields`,
/// recorded in `importing`, with where it lies if a release holds none.
pub(crate) fn record(
    importing: &mut Importing,
    field: Value<'_>,
    paths: Vec<String>,
    elsewhere: Option<String>,
) -> anyhow::Result<()> {
    let Importing { fields, read, .. } = importing;
    if field.downcast_ref::<SpecValue>().is_none() {
        anyhow::bail!(
            "`b.read_tokenizer(field, paths)`: `field` is a tokenizer of the state, not {}",
            field.get_type()
        );
    }
    let name = fields
        .iter()
        .find(|(_, held)| held.to_value().ptr_eq(field))
        .map(|(name, _)| name.clone())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "`b.read_tokenizer`: the tokenizer is no field of the model's state; a model's \
                 tokenizers are the fields of `s` that hold one"
            )
        })?;
    if paths.is_empty() {
        anyhow::bail!("`b.read_tokenizer(s.{name}, paths)`: name at least one path");
    }
    for path in &paths {
        tokenizer::Candidate::parse(path)
            .map_err(|why| anyhow::anyhow!("`b.read_tokenizer(s.{name}, paths)`: {why}"))?;
    }
    if read.contains_key(&name) {
        anyhow::bail!("`b.read_tokenizer`: `s.{name}` is read twice");
    }
    read.insert(name.clone(), paths);
    if let Some(elsewhere) = elsewhere {
        let first = importing.read[&name][0].clone();
        lies(&elsewhere, &first).map_err(|why| anyhow::anyhow!("`b.read_tokenizer`: {why}"))?;
        importing.elsewhere.insert(name, elsewhere);
    }
    Ok(())
}

/// A file another release holds, as an importer names it for what its own
/// does not (`elsewhere = "org/repo@commit"`, or `"org/repo@commit:file"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Elsewhere<'a> {
    pub repo: &'a str,
    /// The commit it is read at, whatever the release holds since.
    pub commit: &'a str,
    /// Its path there.
    pub file: &'a str,
    /// The file beside it that is read with it: a vocabulary's merges.
    pub with: Option<&'a str>,
}

/// The file `elsewhere` names, or its vocabulary and merges (`vocab.json+merges.txt`),
/// which an import reads at `path`; none where it names no release at a
/// commit, or `path` ends otherwise than the file.
pub(crate) fn held_at<'a>(elsewhere: &'a str, path: &'a str) -> Option<Elsewhere<'a>> {
    let (release, file) = elsewhere.split_once(':').unwrap_or((elsewhere, path));
    let (repo, commit) = release.split_once('@')?;
    // (each is an argument of a command: none may read as a flag)
    let named = |part: &str| {
        !part.is_empty() && !part.starts_with('-') && !part.contains(char::is_whitespace)
    };
    let (org, name) = repo.split_once('/')?;
    let ends = |at: &str| at.is_empty() || at.ends_with('/');
    // (a vocabulary is JSON: a `+` in any other file's name is its own)
    let pair = |at: &'a str| {
        at.split_once('+')
            .filter(|(vocab, _)| vocab.ends_with(".json"))
    };
    let (file, with, path) = match (pair(file), pair(path)) {
        (None, None) => (file, None, path),
        (Some((vocab, merges)), Some((path, beside))) => {
            let folder = |at: &'a str| at.rsplit_once('/').map_or("", |(folder, _)| folder);
            let paired = folder(vocab) == folder(merges) && named(merges);
            let lie = path.strip_suffix(vocab)? == beside.strip_suffix(merges)?;
            (vocab, (paired && lie).then_some(Some(merges))?, path)
        }
        _ => return None,
    };
    let whole = named(org) && named(name) && !name.contains('/') && named(file);
    let pinned = commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit());
    (whole && pinned && path.strip_suffix(file).is_some_and(ends)).then_some(Elsewhere {
        repo,
        commit,
        file,
        with,
    })
}

/// Refuses an `elsewhere` that names no release holding what lies at `path`.
pub(crate) fn lies(elsewhere: &str, path: &str) -> Result<(), String> {
    held_at(elsewhere, path).map(|_| ()).ok_or_else(|| {
        format!(
            "`elsewhere` is `org/repo@commit`, the commit its 40 digits, or \
             `org/repo@commit:file` read at `{path}`, not `{elsewhere}`"
        )
    })
}

/// The tokenizers of the program being imported, and where each is read
/// from: what a checkpoint's reads (`b`) record while `checkpoints(b, s)` runs.
pub(crate) struct Importing {
    pub(crate) fields: Vec<(String, FrozenValue)>,
    pub(crate) read: BTreeMap<String, Vec<String>>,
    /// The checkpoint's files the import reads (`b.read_files([...])`),
    /// where it names them, each by the names it may lie under.
    pub(crate) files: Option<Vec<Vec<String>>>,
    /// Whether a checkpoint holding none of them is read whole.
    pub(crate) or_whole: bool,
    /// The files a release holds beside them that no import reads, and why.
    pub(crate) refused: BTreeMap<String, String>,
    /// Where each lies that a release does not hold.
    pub(crate) elsewhere: BTreeMap<String, String>,
    /// What of a release the program is served without, in words, and where
    /// it lies there (`b.leaves_out(what, [...])`).
    pub(crate) left_out: Vec<(String, Vec<String>)>,
}

thread_local! {
    pub(crate) static IMPORTING: std::cell::RefCell<Option<Importing>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_release_elsewhere_is_named_at_a_commit() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let held = |elsewhere: &str, path| {
            held_at(elsewhere, path).map(|of| format!("{} {} {}", of.repo, of.commit, of.file))
        };
        assert_eq!(
            held(&format!("org/repo@{commit}:a.json"), "beside/a.json"),
            Some(format!("org/repo {commit} a.json"))
        );
        let pair = format!("org/repo@{commit}:vocab.json+merges.txt");
        let of = held_at(&pair, "beside/vocab.json+beside/merges.txt").unwrap();
        assert_eq!((of.file, of.with), ("vocab.json", Some("merges.txt")));
        for apart in [
            "a/vocab.json+b/merges.txt",
            "vocab.json",
            "a.json+merges.txt",
        ] {
            assert_eq!(held_at(&pair, apart), None, "{apart}");
        }
        for refused in ["org/repo", "org/repo:a.json", "org/repo@main:a.json"] {
            assert_eq!(held(refused, "a.json"), None, "{refused}");
        }
    }
}
