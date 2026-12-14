//! A model's tokenizers as resources: `tokenizer.byte_bpe(...)` and its
//! siblings build a [`tokenizer::TokenizerSpec`], each field of a program's
//! state that holds one is a tokenizer the model names, and
//! `b.read_tokenizer(s.tok, [paths])` in `checkpoints(b, s)` states where its
//! vocabulary is read from.
//!
//! The `tokenizer` global is still callable as the older
//! `tokenizer(markers = ..., pinned = ..., parts = ...)` of a package's specs.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{LazyLock, Mutex};

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::{Globals, GlobalsBuilder, Methods, MethodsBuilder, MethodsStatic};
use starlark::eval::{Arguments, Evaluator};
use starlark::starlark_simple_value;
use starlark::values::dict::UnpackDictEntries;
use starlark::values::list::UnpackList;
use starlark::values::none::NoneOr;
use starlark::values::{FrozenValue, NoSerialize, StarlarkValue, Value, ValueLike};
use starlark_derive::{starlark_module, starlark_value};
use tokenizer::{Kind, Prepend, TokenizerSpec};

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

fn spec(vocab: u32, specials: UnpackDictEntries<String, u32>, kind: Kind) -> SpecValue {
    SpecValue(TokenizerSpec {
        kind,
        vocab,
        specials: specials.entries.into_iter().collect(),
    })
}

const METASPACE: &str = "\u{2581}";

#[starlark_module]
fn kinds(builder: &mut MethodsBuilder) {
    /// Byte-level BPE (GPT-2, tiktoken, CLIP's with `lowercase`,
    /// `collapse_whitespace`, `nfc` and `end_of_word = "</w>"`).
    fn byte_bpe<'v>(
        #[starlark(this)] _this: Value<'v>,
        #[starlark(require = named)] vocab: u32,
        #[starlark(require = named, default = NoneOr::None)] split: NoneOr<String>,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        specials: UnpackDictEntries<String, u32>,
        #[starlark(require = named, default = false)] prefer_whole_token: bool,
        #[starlark(require = named, default = false)] nfc: bool,
        #[starlark(require = named, default = false)] collapse_whitespace: bool,
        #[starlark(require = named, default = false)] lowercase: bool,
        #[starlark(require = named, default = NoneOr::None)] end_of_word: NoneOr<String>,
    ) -> anyhow::Result<SpecValue> {
        Ok(spec(
            vocab,
            specials,
            Kind::ByteBpe {
                split: split.into_option(),
                prefer_whole_token,
                nfc,
                collapse_whitespace,
                lowercase,
                end_of_word: end_of_word.into_option(),
            },
        ))
    }

    /// BPE over characters, split on whitespace.
    fn char_bpe<'v>(
        #[starlark(this)] _this: Value<'v>,
        #[starlark(require = named)] vocab: u32,
        #[starlark(require = named, default = NoneOr::None)] split: NoneOr<String>,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        specials: UnpackDictEntries<String, u32>,
        #[starlark(require = named, default = NoneOr::None)] unk_id: NoneOr<u32>,
    ) -> anyhow::Result<SpecValue> {
        Ok(spec(
            vocab,
            specials,
            Kind::CharBpe {
                split: split.into_option(),
                unk_id: unk_id.into_option(),
            },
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
        #[starlark(require = named, default = METASPACE.to_owned())] replacement: String,
    ) -> anyhow::Result<SpecValue> {
        Ok(spec(
            vocab,
            specials,
            Kind::Unigram {
                replacement,
                prepend_always,
                unk_id,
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
        #[starlark(require = named, default = "##".to_owned())] prefix: String,
        #[starlark(require = named, default = false)] lowercase: bool,
    ) -> anyhow::Result<SpecValue> {
        Ok(spec(
            vocab,
            specials,
            Kind::WordPiece {
                prefix,
                unk_id,
                lowercase,
            },
        ))
    }

    /// SentencePiece-style BPE: spaces as a marker, bytes it cannot spell as
    /// `<0xNN>` pieces. `prepend` is `"none"`, `"always"` or `"first"`.
    fn sentencepiece_bpe<'v>(
        #[starlark(this)] _this: Value<'v>,
        #[starlark(require = named)] vocab: u32,
        #[starlark(require = named)] prepend: String,
        #[starlark(require = named)] unk_id: u32,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        specials: UnpackDictEntries<String, u32>,
        #[starlark(require = named, default = METASPACE.to_owned())] replacement: String,
    ) -> anyhow::Result<SpecValue> {
        let prepend = match prepend.as_str() {
            "none" => Prepend::None,
            "always" => Prepend::Always,
            "first" => Prepend::First,
            other => anyhow::bail!(
                "`tokenizer.sentencepiece_bpe(prepend = {other:?})`: `prepend` is \"none\", \
                 \"always\" or \"first\""
            ),
        };
        Ok(spec(
            vocab,
            specials,
            Kind::SentencePieceBpe {
                replacement,
                prepend,
                unk_id,
            },
        ))
    }
}

pub(crate) fn globals(builder: &mut GlobalsBuilder) {
    builder.set("tokenizer", Namespace);
}

/// The `b` a program's `checkpoints(b, s)` is called with while its
/// tokenizers are read: it records where each is read from.
#[derive(Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct Reads {
    /// The state's fields that hold a tokenizer, by name.
    #[allocative(skip)]
    fields: Vec<(String, FrozenValue)>,
    #[allocative(skip)]
    read: Mutex<BTreeMap<String, Vec<String>>>,
    /// The checkpoint tensors each part's weights are read from: a name, or
    /// a prefix (`true`) a bank's experts share.
    #[allocative(skip)]
    parts: Mutex<BTreeMap<String, Vec<(String, bool)>>>,
}

starlark_simple_value!(Reads);

impl fmt::Display for Reads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("checkpoint_builder")
    }
}

impl Reads {
    pub(crate) fn new(fields: Vec<(String, FrozenValue)>) -> Reads {
        Reads {
            fields,
            read: Mutex::new(BTreeMap::new()),
            parts: Mutex::new(BTreeMap::new()),
        }
    }

    /// The tensors each part reads, taken out.
    pub(crate) fn take_parts(&self) -> BTreeMap<String, Vec<(String, bool)>> {
        std::mem::take(&mut *self.parts.lock().expect("the part reads are not poisoned"))
    }

    /// What was read, taken out.
    pub(crate) fn take(&self) -> BTreeMap<String, Vec<String>> {
        std::mem::take(
            &mut *self
                .read
                .lock()
                .expect("the tokenizer reads are not poisoned"),
        )
    }
}

#[starlark_value(type = "checkpoint_builder")]
impl<'v> StarlarkValue<'v> for Reads {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("checkpoint_builder", reads_methods);
        Some(RES.methods())
    }
}

#[starlark_module]
fn reads_methods(builder: &mut MethodsBuilder) {
    /// Whether this builder reads weights: not while only a model's
    /// tokenizers are named.
    #[starlark(attribute)]
    fn reads_weights<'v>(this: Value<'v>) -> anyhow::Result<bool> {
        let _ = this;
        Ok(false)
    }

    /// Note that the part `part` (a field of the state) reads the checkpoint's
    /// tensors `names` (a name, or lists of them), or, `prefix`, the tensors
    /// they begin.
    fn reads_part<'v>(
        #[starlark(this)] this: Value<'v>,
        #[starlark(require = pos)] part: String,
        #[starlark(require = pos)] names: Value<'v>,
        #[starlark(require = named, default = false)] prefix: bool,
    ) -> anyhow::Result<starlark::values::none::NoneType> {
        fn flat(v: Value<'_>, out: &mut Vec<String>) -> anyhow::Result<()> {
            if let Some(s) = v.unpack_str() {
                out.push(s.to_string());
                return Ok(());
            }
            let items = starlark::values::list::ListRef::from_value(v)
                .map(|l| l.iter().collect::<Vec<_>>())
                .or_else(|| {
                    starlark::values::tuple::TupleRef::from_value(v)
                        .map(|t| t.iter().collect::<Vec<_>>())
                })
                .ok_or_else(|| {
                    anyhow::anyhow!("a part reads tensors by name, not {}", v.get_type())
                })?;
            for item in items {
                flat(item, out)?;
            }
            Ok(())
        }
        let reads = this
            .downcast_ref::<Reads>()
            .expect("`reads_part` is a method of the builder");
        let mut names_read = Vec::new();
        flat(names, &mut names_read)?;
        reads
            .parts
            .lock()
            .expect("the part reads are not poisoned")
            .entry(part)
            .or_default()
            .extend(names_read.into_iter().map(|n| (n, prefix)));
        Ok(starlark::values::none::NoneType)
    }

    /// Read the tokenizer `field` (a field of the state) from the first of
    /// `paths` the checkpoint holds.
    fn read_tokenizer<'v>(
        #[starlark(this)] this: Value<'v>,
        #[starlark(require = pos)] field: Value<'v>,
        #[starlark(require = pos)] paths: UnpackList<String>,
    ) -> anyhow::Result<starlark::values::none::NoneType> {
        let reads = this
            .downcast_ref::<Reads>()
            .expect("`read_tokenizer` is a method of the builder");
        let mut read = reads
            .read
            .lock()
            .expect("the tokenizer reads are not poisoned");
        record(&reads.fields, &mut read, field, paths.items)?;
        Ok(starlark::values::none::NoneType)
    }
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
