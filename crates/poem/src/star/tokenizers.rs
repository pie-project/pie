//! A model's tokenizers as resources: `tokenizer.byte_bpe(...)` and its
//! siblings build a [`tokenizer::TokenizerSpec`], each field of a program's
//! state that holds one is a tokenizer the model names, and
//! `b.read_tokenizer(s.tok, [paths])` in `checkpoints(b, s)` states where its
//! vocabulary is read from: candidates tried in order, each a path relative to
//! the checkpoint's directory or `"gguf:tokenizer.ggml"`, the tokenizer tables
//! of the checkpoint's own GGUF metadata.
//!
//! The `tokenizer` global is still callable as the older
//! `tokenizer(markers = ..., pinned = ..., parts = ...)` of a package's specs.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::LazyLock;

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::{Globals, GlobalsBuilder, Methods, MethodsBuilder, MethodsStatic};
use starlark::eval::{Arguments, Evaluator};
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

/// The `tokenizer` global: callable as the older constructor, and the
/// namespace of the tokenizer kinds.
#[derive(Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct Namespace;

starlark_simple_value!(Namespace);

impl fmt::Display for Namespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("tokenizer")
    }
}

/// The older constructor the namespace answers a call with.
static LEGACY: LazyLock<Globals> = LazyLock::new(|| {
    GlobalsBuilder::new()
        .with(crate::star::manifest::legacy_tokenizer)
        .build()
});

#[starlark_value(type = "tokenizer")]
impl<'v> StarlarkValue<'v> for Namespace {
    fn invoke(
        &self,
        _me: Value<'v>,
        args: &Arguments<'v, '_>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<Value<'v>> {
        args.no_positional_args(eval.heap())?;
        let named = args.names_map()?;
        let named: Vec<(&str, Value<'v>)> = named.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let legacy = LEGACY
            .iter()
            .find_map(|(name, value)| (name == "tokenizer").then_some(value))
            .expect("the older constructor is registered")
            .to_value();
        eval.eval_function(legacy, &[], &named)
    }

    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("tokenizer", kinds);
        Some(RES.methods())
    }
}

fn spec(
    vocab: u32,
    specials: UnpackDictEntries<String, u32>,
    roles: UnpackDictEntries<String, String>,
    text: UnpackListOrTuple<String>,
    kind: Kind,
) -> SpecValue {
    SpecValue(TokenizerSpec {
        kind,
        vocab,
        specials: specials.entries.into_iter().collect(),
        roles: roles.entries.into_iter().collect(),
        text: text.items.into_iter().collect(),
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
    fn byte_bpe<'v>(
        #[starlark(this)] _this: Value<'v>,
        #[starlark(require = named)] vocab: u32,
        #[starlark(require = named, default = NoneOr::None)] split: NoneOr<Value<'v>>,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        specials: UnpackDictEntries<String, u32>,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        roles: UnpackDictEntries<String, String>,
        #[starlark(require = named, default = UnpackListOrTuple::default())]
        text: UnpackListOrTuple<String>,
        #[starlark(require = named, default = false)] prefer_whole_token: bool,
        #[starlark(require = named, default = false)] nfc: bool,
        #[starlark(require = named, default = false)] collapse_whitespace: bool,
        #[starlark(require = named, default = false)] lowercase: bool,
        #[starlark(require = named, default = NoneOr::None)] end_of_word: NoneOr<String>,
        #[starlark(require = named, default = 0)] offset: u32,
    ) -> anyhow::Result<SpecValue> {
        Ok(shifted(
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
        ))
    }

    /// BPE over characters, split on whitespace; `space_as` the token each
    /// space of the text is spelled as, where the release spells it so.
    fn char_bpe<'v>(
        #[starlark(this)] _this: Value<'v>,
        #[starlark(require = named)] vocab: u32,
        #[starlark(require = named, default = NoneOr::None)] split: NoneOr<Value<'v>>,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        specials: UnpackDictEntries<String, u32>,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        roles: UnpackDictEntries<String, String>,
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
        #[starlark(require = named, default = UnpackDictEntries::default())]
        roles: UnpackDictEntries<String, String>,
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
        #[starlark(require = named, default = UnpackDictEntries::default())]
        roles: UnpackDictEntries<String, String>,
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
        #[starlark(require = named, default = UnpackDictEntries::default())]
        roles: UnpackDictEntries<String, String>,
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
/// recorded in `read`.
pub(crate) fn record(
    fields: &[(String, FrozenValue)],
    read: &mut BTreeMap<String, Vec<String>>,
    field: Value<'_>,
    paths: Vec<String>,
) -> anyhow::Result<()> {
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
    read.insert(name, paths);
    Ok(())
}

/// The tokenizers of the program being imported, and where each is read
/// from: what a checkpoint's reads (`b`) record while `checkpoints(b, s)` runs.
pub(crate) struct Importing {
    pub(crate) fields: Vec<(String, FrozenValue)>,
    pub(crate) read: BTreeMap<String, Vec<String>>,
}

thread_local! {
    pub(crate) static IMPORTING: std::cell::RefCell<Option<Importing>> =
        const { std::cell::RefCell::new(None) };
}
