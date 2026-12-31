//! A tokenizer as plain data: the pipeline parameters a model file states,
//! the id count, and the specials pinned at an id. The bytes of the
//! vocabulary come separately, as a [`Source`].
//!
//! A self-describing source (a Hugging Face `tokenizer.json`) states its own
//! pipeline, and the spec is checked against it. A rank file or a GGUF table
//! states none, so the spec supplies the pipeline. Either way the vocabulary
//! count and every pinned special are verified before the tokenizer is
//! returned.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::loader::{
    char_map, gguf, huggingface, sentencepiece, tekken, tiktoken, vocab_list, vocab_merges,
};
use crate::{BpeMode, DummyPrefix, Pipeline, Splitter, Tokenizer};

/// What a model states about one of its tokenizers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerSpec {
    pub kind: Kind,
    /// Every id the tokenizer spells: base vocabulary plus added and reserved
    /// tokens. Not the embedding's row count, which may be padded past it.
    pub vocab: u32,
    /// Tokens that must exist at exactly this id.
    #[serde(default)]
    pub specials: BTreeMap<String, u32>,
    /// Roles the model gives single tokens (`"pad"` → `"<|endoftext|>"`):
    /// an open set the host gives no meaning to, resolved to ids at load
    /// ([`crate::contract::roles`]) and answered to a guest by name. One of
    /// several tokens names the later ones `start.1`, `start.2`.
    #[serde(default)]
    pub roles: BTreeMap<String, String>,
    /// The added tokens that are ordinary text to the release (`"<b>"`,
    /// `"python"`), so a request's text spells them as its tokenizer does.
    /// One not stated is a marker, which only a template spells
    /// ([`crate::Mark`]); whitespace needs no stating. No token of a role
    /// may be, but `pad`'s.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub text: BTreeSet<String>,
    /// The added tokens its release flags no special (`"<|fim_prefix|>"`),
    /// so that an answer shows them. Read from a GGUF alone, whose token
    /// types cannot say: its converter calls every `<|...|>` control.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub shown: BTreeSet<String>,
    /// How much higher the model's ids are than the source's: a source
    /// id `i` is the model's `i + offset`. Each id below it is one of
    /// `specials`, a token the source does not hold. The kind's ids
    /// (`unk_id`) are the source's. A source stated as already shifted
    /// ([`SHIFTED`]) is read by [`TokenizerSpec::at_the_models_ids`].
    #[serde(default, skip_serializing_if = "is_zero")]
    pub offset: u32,
}

fn is_zero(offset: &u32) -> bool {
    *offset == 0
}

/// The pipeline family and the parameters it needs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Kind {
    /// Byte-level BPE.
    ByteBpe {
        /// The pre-tokenizer's split. Required for sources that do not
        /// state one (rank files, GGUF); for a `tokenizer.json`, `None` takes
        /// the file's and `Some` must equal its splitters, step by step.
        #[serde(default)]
        split: Option<Split>,
        /// Match whole vocabulary entries before merging (tiktoken-style).
        #[serde(default)]
        prefer_whole_token: bool,
        /// NFC-normalize the text first.
        #[serde(default)]
        nfc: bool,
        /// Collapse every whitespace run to one space.
        #[serde(default)]
        collapse_whitespace: bool,
        #[serde(default)]
        lowercase: bool,
        /// A suffix the last piece of each word carries, such as `</w>`.
        #[serde(default)]
        end_of_word: Option<String>,
    },
    /// BPE over characters (not bytes), split on whitespace.
    CharBpe {
        #[serde(default)]
        split: Option<Split>,
        #[serde(default)]
        unk_id: Option<u32>,
        /// The token each space of the text is spelled as (`"[SPACE]"`),
        /// which decodes to a space: what a release that replaces spaces
        /// before it encodes states outside its tokenizer file.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        space_as: Option<String>,
    },
    Unigram {
        #[serde(default = "metaspace")]
        replacement: String,
        prepend_always: bool,
        unk_id: u32,
        /// A character no piece spells is spelled as the `<0xNN>` pieces of
        /// its bytes, not as `unk`.
        #[serde(default)]
        byte_fallback: bool,
    },
    WordPiece {
        #[serde(default = "continuing_prefix")]
        prefix: String,
        unk_id: u32,
        #[serde(default)]
        lowercase: bool,
    },
    /// SentencePiece-style BPE: spaces become a marker, unknown bytes fall
    /// back to `<0xNN>` pieces.
    SentencePieceBpe {
        #[serde(default = "metaspace")]
        replacement: String,
        /// Where a marker goes in front of the text: `None` takes the
        /// file's, `Some` must equal it.
        #[serde(default)]
        prepend: Option<Prepend>,
        unk_id: u32,
        /// Whether a piece of two CJK characters or more encodes as its
        /// characters' pieces: what a release masking multi-character
        /// Chinese pieces (VoxCPM's) does after its tokenizer file encodes.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        split_cjk: bool,
    },
}

/// How a pre-tokenizer splits text: one regex, or several applied in turn
/// (each to the pieces the one before it left), as a `tokenizer.json` whose
/// pre-tokenizer is a sequence of splits states them. One regex is written
/// as a plain string.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Split {
    One(String),
    Steps(Vec<String>),
}

impl Split {
    /// Its regexes, in the order they are applied.
    #[must_use]
    pub fn steps(&self) -> Vec<&str> {
        match self {
            Self::One(one) => vec![one.as_str()],
            Self::Steps(steps) => steps.iter().map(String::as_str).collect(),
        }
    }

    /// Its regex, where it is one.
    #[must_use]
    pub fn one(&self) -> Option<&str> {
        match self.steps()[..] {
            [one] => Some(one),
            _ => None,
        }
    }
}

impl From<&str> for Split {
    fn from(one: &str) -> Self {
        Self::One(one.to_string())
    }
}

impl From<String> for Split {
    fn from(one: String) -> Self {
        Self::One(one)
    }
}

impl From<Vec<String>> for Split {
    fn from(steps: Vec<String>) -> Self {
        match <[String; 1]>::try_from(steps) {
            Ok([one]) => Self::One(one),
            Err(steps) => Self::Steps(steps),
        }
    }
}

/// Where a SentencePiece BPE puts the marker before the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Prepend {
    None,
    Always,
    First,
}

fn metaspace() -> String {
    "\u{2581}".to_string()
}

fn continuing_prefix() -> String {
    "##".to_string()
}

/// The bytes a tokenizer's vocabulary comes from.
#[derive(Clone, Copy, Debug)]
pub enum Source<'a> {
    /// A Hugging Face `tokenizer.json`.
    HfJson(&'a [u8]),
    /// A Hugging Face tokenizer whose one older split may be replaced by the spec's.
    HfJsonResplit { json: &'a [u8], older: &'a str },
    /// A tiktoken rank file (`*.tiktoken`, `tiktoken.model`), and the
    /// `tokenizer_config.json` beside it when there is one: its
    /// `added_tokens_decoder` names the reserved ids and marks which are
    /// special.
    Tiktoken {
        ranks: &'a [u8],
        config: Option<&'a [u8]>,
    },
    /// A Tekken file (`tekken.json`): it states its split and its
    /// specials, which sit below its ranks.
    Tekken(&'a [u8]),
    /// A SentencePiece model (`tokenizer.model`): it states its pieces and
    /// how a text is normalized.
    SentencePiece(&'a [u8]),
    /// The tokenizer tables of a GGUF file.
    Gguf(gguf::Tables<'a>),
    /// A vocabulary list (`vocab.txt`): one token a line, its id the line's
    /// number. It states no pipeline; the spec's kind supplies one.
    VocabList(&'a [u8]),
    /// A BPE vocabulary and its merges as two files, GPT-2's slow-tokenizer
    /// pair: `vocab` a JSON map of byte-level token to id, `merges` one
    /// `left right` merge a line, and the `tokenizer_config.json` beside
    /// them when there is one: its `added_tokens_decoder` names the added
    /// tokens. It states no pipeline; the spec's kind supplies one.
    VocabMerges {
        vocab: &'a [u8],
        merges: &'a [u8],
        config: Option<&'a [u8]>,
    },
    /// A character map: the JSON object of single characters to ids held
    /// under `key` of the JSON `file` (a model config's `"vocab"`). It
    /// states no pipeline and no id count; the spec's kind supplies the one
    /// and its `vocab` the other.
    CharMap { file: &'a [u8], key: &'a str },
}

/// The candidate that names a GGUF checkpoint's own tokenizer tables: the
/// `tokenizer.ggml.*` metadata keys of the checkpoint file, not a file beside
/// it.
pub const GGUF_METADATA: &str = "gguf:tokenizer.ggml";

/// The prefix of a candidate that names a GGUF metadata key holding a
/// Hugging Face `tokenizer.json` as a string: `gguf-json:<key>`.
pub const GGUF_JSON: &str = "gguf-json:";

/// The prefix of a candidate that names a file whose ids are the model's
/// already, where the spec states its other sources' ids `offset` below
/// them: `shifted:<file>`.
pub const SHIFTED: &str = "shifted:";

/// The prefix of a candidate `resplit:<file>:<split>` ([`Candidate::Resplit`]).
pub const RESPLIT: &str = "resplit:";

/// One of the places `b.read_tokenizer(s.tok, [candidates])` names, tried in
/// order: the first that exists is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Candidate<'a> {
    /// A file, relative to the checkpoint's directory (`tokenizer.json`,
    /// `tiktoken.model`, `tokenizer_2/tokenizer.json`).
    File(&'a str),
    /// A file that spells the model's ids itself, the spec's offset already
    /// taken: `shifted:<file>` ([`SHIFTED`]).
    Shifted(&'a str),
    /// A file stating the spec's split or exactly `split`, read with the
    /// spec's ([`RESPLIT`]); the file ends at the first `:`, as a split may hold one.
    Resplit { file: &'a str, split: &'a str },
    /// The checkpoint's GGUF metadata ([`GGUF_METADATA`]). It exists when
    /// the checkpoint is a GGUF that carries `tokenizer.ggml.tokens`.
    GgufMetadata,
    /// A `tokenizer.json` held as a string under a key of the checkpoint's
    /// GGUF metadata, spelled `gguf-json:<key>` ([`GGUF_JSON`]). It exists
    /// when the checkpoint is a GGUF whose metadata holds the key; it is
    /// read as a `tokenizer.json` file is.
    GgufJson(&'a str),
    /// Two files read together, spelled `<vocab>+<merges>`
    /// (`vocab.json+merges.txt`): a BPE vocabulary and its merges
    /// ([`Source::VocabMerges`]), each relative to the checkpoint's
    /// directory. It exists when both do.
    VocabMerges { vocab: &'a str, merges: &'a str },
    /// A character map under a key of a JSON file, spelled `<file>#<key>`
    /// (`config.json#vocab`): the file relative to the checkpoint's
    /// directory, the key one of its top-level keys ([`Source::CharMap`]).
    /// It exists when the file does.
    CharMap { file: &'a str, key: &'a str },
}

impl<'a> Candidate<'a> {
    /// The candidate `text` spells. A `gguf:` prefix names GGUF metadata and
    /// takes exactly [`GGUF_METADATA`]; anything else is a relative path.
    pub fn parse(text: &'a str) -> Result<Self> {
        if text == GGUF_METADATA {
            return Ok(Self::GgufMetadata);
        }
        if let Some(key) = text.strip_prefix(GGUF_JSON) {
            ensure!(
                !key.is_empty(),
                "the tokenizer candidate {text:?} names no GGUF metadata key"
            );
            return Ok(Self::GgufJson(key));
        }
        if let Some(file) = text.strip_prefix(SHIFTED) {
            return Ok(Self::Shifted(Self::relative(file, text)?));
        }
        if let Some(rest) = text.strip_prefix(RESPLIT) {
            let Some((file, split)) = rest.split_once(':').filter(|(_, s)| !s.is_empty()) else {
                bail!("the tokenizer candidate {text:?} names no split: `{RESPLIT}<file>:<split>`");
            };
            let file = Self::relative(file, text)?;
            return Ok(Self::Resplit { file, split });
        }
        ensure!(
            !text.starts_with("gguf:"),
            "the tokenizer candidate {text:?} names GGUF metadata other than \
             {GGUF_METADATA:?}, the only GGUF tables a tokenizer is read from"
        );
        if let Some((file, key)) = text.split_once('#') {
            ensure!(
                !key.is_empty() && !key.contains('#'),
                "the tokenizer candidate {text:?} names no single key; `<file>#<key>` names \
                 a character map under a key of a JSON file"
            );
            return Ok(Self::CharMap {
                file: Self::relative(file, text)?,
                key,
            });
        }
        if let Some((vocab, merges)) = text.split_once('+') {
            ensure!(
                !merges.contains('+'),
                "the tokenizer candidate {text:?} names more than two files; \
                 `<vocab>+<merges>` names a vocabulary and its merges"
            );
            return Ok(Self::VocabMerges {
                vocab: Self::relative(vocab, text)?,
                merges: Self::relative(merges, text)?,
            });
        }
        Ok(Self::File(Self::relative(text, text)?))
    }

    /// `path`, one file `text` names, checked to lie inside the checkpoint's
    /// directory.
    fn relative(path: &'a str, text: &str) -> Result<&'a str> {
        ensure!(
            !path.is_empty(),
            "the tokenizer candidate {text:?} names no file"
        );
        let p = Path::new(path);
        ensure!(
            p.is_relative()
                && !p
                    .components()
                    .any(|c| matches!(c, std::path::Component::ParentDir)),
            "the tokenizer candidate {text:?} is not a path inside the checkpoint's directory"
        );
        Ok(path)
    }
}

impl Kind {
    fn name(&self) -> &'static str {
        match self {
            Self::ByteBpe { .. } => "byte_bpe",
            Self::CharBpe { .. } => "char_bpe",
            Self::Unigram { .. } => "unigram",
            Self::WordPiece { .. } => "wordpiece",
            Self::SentencePieceBpe { .. } => "sentencepiece_bpe",
        }
    }

    /// The pipeline a source that states none is read with.
    pub(crate) fn byte_level_pipeline(&self, source: &str) -> Result<Pipeline> {
        let Self::ByteBpe {
            split,
            prefer_whole_token,
            nfc,
            collapse_whitespace,
            lowercase,
            end_of_word,
        } = self
        else {
            bail!(
                "a {source} holds a byte-level BPE vocabulary, and the spec states a `{}` tokenizer",
                self.name()
            );
        };
        let split = split.as_ref().with_context(|| {
            format!("a {source} does not state its split regex, so the spec must")
        })?;
        ensure!(
            end_of_word.is_none(),
            "a {source} has no end-of-word suffix; the spec states one"
        );
        let splitters = split
            .steps()
            .into_iter()
            .map(|step| {
                Ok(Splitter {
                    regex: fancy_regex::Regex::new(step)
                        .with_context(|| format!("compiling the spec's split regex {step:?}"))?,
                    keep_gaps: true,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Pipeline::ByteLevelRegex {
            nfc: *nfc,
            collapse_whitespace: *collapse_whitespace,
            lowercase: *lowercase,
            splitters,
            bpe_mode: if *prefer_whole_token {
                BpeMode::PreferWholeToken
            } else {
                BpeMode::Merge
            },
            end_of_word_suffix: None,
        })
    }

    /// The pipeline a SentencePiece BPE vocabulary, which states none, is
    /// read with: where a marker goes in front of the text is the spec's.
    pub(crate) fn sentencepiece_pipeline(&self, source: &str) -> Result<Pipeline> {
        let Self::SentencePieceBpe {
            replacement,
            prepend,
            unk_id,
            ..
        } = self
        else {
            bail!(
                "a {source} holds a SentencePiece BPE vocabulary, and the spec states a `{}` \
                 tokenizer",
                self.name()
            );
        };
        let dummy_prefix = match prepend {
            None => bail!(
                "a {source} does not state where a marker goes before a text, so the spec must \
                 (`prepend`)"
            ),
            Some(Prepend::None) => DummyPrefix::None,
            Some(Prepend::First) => DummyPrefix::FirstSegment,
            Some(Prepend::Always) => DummyPrefix::EverySegment,
        };
        Ok(Pipeline::ByteFallbackReplace {
            normalizer_from: " ".to_string(),
            normalizer_to: replacement.clone(),
            unk_token_id: Some(*unk_id),
            strip_decoder_marker: !matches!(dummy_prefix, DummyPrefix::None),
            dummy_prefix,
            normalizers: Vec::new(),
            split_markers: false,
            split_cjk: false,
            squeeze_spaces: false,
        })
    }

    /// The pipeline a vocabulary list, which states none, is read with:
    /// characters looked up one by one (a list states no merges), after the
    /// split the spec states, if any.
    pub(crate) fn char_level_pipeline(&self, source: &str) -> Result<Pipeline> {
        let Self::CharBpe { split, unk_id, .. } = self else {
            bail!(
                "a {source} is read character by character, and the spec states a `{}` tokenizer",
                self.name()
            );
        };
        let splitters = match split {
            None => Vec::new(),
            Some(split) => kept_matches(split)?,
        };
        Ok(Pipeline::CharBpe {
            join_with_space: !splitters.is_empty(),
            splitters,
            unk_token_id: *unk_id,
            space_id: None,
        })
    }

    /// The pipeline a vocabulary and merges pair, which states none, is read
    /// with: the spec's byte-level BPE, its split regex required. GPT-2's
    /// and CLIP's own readers keep each match of the split and drop the
    /// text between (`re.findall`), so the gaps are dropped here too.
    pub(crate) fn pair_pipeline(&self, source: &str) -> Result<Pipeline> {
        let Self::ByteBpe {
            split,
            prefer_whole_token,
            nfc,
            collapse_whitespace,
            lowercase,
            end_of_word,
        } = self
        else {
            bail!(
                "a {source} holds a byte-level BPE vocabulary, and the spec states a `{}` tokenizer",
                self.name()
            );
        };
        let split = split.as_ref().with_context(|| {
            format!("a {source} does not state its split regex, so the spec must")
        })?;
        Ok(Pipeline::ByteLevelRegex {
            nfc: *nfc,
            collapse_whitespace: *collapse_whitespace,
            lowercase: *lowercase,
            splitters: kept_matches(split)?,
            bpe_mode: if *prefer_whole_token {
                BpeMode::PreferWholeToken
            } else {
                BpeMode::Merge
            },
            end_of_word_suffix: end_of_word.clone(),
        })
    }

    /// `tokenizer` read from a source, with what the spec states beyond
    /// it: the token a char BPE spells a space as, and whether a
    /// SentencePiece BPE splits its CJK pieces.
    fn amend(&self, mut tokenizer: Tokenizer) -> Result<Tokenizer> {
        if let Self::CharBpe {
            space_as: Some(space),
            ..
        } = self
        {
            let id = tokenizer.token_to_id(space).with_context(|| {
                format!(
                    "the spec spells a space as {space:?}, and the tokenizer spells no such token"
                )
            })?;
            match &mut tokenizer.pipeline {
                Pipeline::CharBpe {
                    space_id,
                    join_with_space,
                    ..
                } => {
                    *space_id = Some(id);
                    // The spaces are the release's own tokens, not a join.
                    *join_with_space = false;
                }
                other => bail!(
                    "the spec spells a space as {space:?}, which a `char_bpe` does, and the \
                     source is a `{}`",
                    other.family()
                ),
            }
        }
        if let Self::SentencePieceBpe {
            split_cjk: true, ..
        } = self
        {
            match &mut tokenizer.pipeline {
                Pipeline::ByteFallbackReplace { split_cjk, .. } => *split_cjk = true,
                other => bail!(
                    "the spec splits CJK pieces, which a `sentencepiece_bpe` does, and the \
                     source is a `{}`",
                    other.family()
                ),
            }
            tokenizer.cjk_splits = crate::cjk_splits(&tokenizer.bpe, &tokenizer.pipeline);
        }
        Ok(tokenizer)
    }

    /// Whether a pipeline a source stated is the one this kind describes.
    fn check(&self, pipeline: &Pipeline) -> Result<()> {
        fn same<T: PartialEq + std::fmt::Debug>(field: &str, spec: &T, file: &T) -> Result<()> {
            ensure!(
                spec == file,
                "the spec states {field} = {spec:?} and the tokenizer file states {file:?}"
            );
            Ok(())
        }
        fn same_split(spec: Option<&Split>, splitters: &[Splitter]) -> Result<()> {
            let Some(want) = spec else {
                return Ok(());
            };
            let want = want.steps();
            let found: Vec<&str> = splitters.iter().map(|s| s.regex.as_str()).collect();
            ensure!(
                want.len() == found.len(),
                "the spec splits in {} steps and the tokenizer file in {}",
                want.len(),
                found.len()
            );
            for (step, (want, found)) in want.iter().zip(&found).enumerate() {
                // A `tokenizer.json`'s step is compiled as its file's dialect
                // reads it; a spec may state it as the file does.
                ensure!(
                    want == found || crate::loader::oniguruma::as_fancy(want) == *found,
                    "the spec's split step {step} is {want:?} and the tokenizer file's {found:?}"
                );
            }
            Ok(())
        }

        match (self, pipeline) {
            (
                Self::ByteBpe {
                    split,
                    prefer_whole_token,
                    nfc,
                    collapse_whitespace,
                    lowercase,
                    end_of_word,
                },
                Pipeline::ByteLevelRegex {
                    nfc: file_nfc,
                    collapse_whitespace: file_collapse,
                    lowercase: file_lowercase,
                    splitters,
                    bpe_mode,
                    end_of_word_suffix,
                },
            ) => {
                same_split(split.as_ref(), splitters)?;
                same(
                    "prefer_whole_token",
                    prefer_whole_token,
                    &bpe_mode.prefer_whole_token(),
                )?;
                same("nfc", nfc, file_nfc)?;
                same("collapse_whitespace", collapse_whitespace, file_collapse)?;
                same("lowercase", lowercase, file_lowercase)?;
                same("end_of_word", end_of_word, end_of_word_suffix)
            }
            (
                Self::CharBpe { split, unk_id, .. },
                Pipeline::CharBpe {
                    splitters,
                    unk_token_id,
                    ..
                },
            ) => {
                same_split(split.as_ref(), splitters)?;
                same("unk_id", unk_id, unk_token_id)
            }
            (
                Self::Unigram {
                    replacement,
                    prepend_always,
                    unk_id,
                    byte_fallback,
                },
                Pipeline::Unigram {
                    scores,
                    replacement: file_replacement,
                    prepend_always: file_prepend,
                    ..
                },
            ) => {
                same("replacement", replacement, file_replacement)?;
                same("prepend_always", prepend_always, file_prepend)?;
                same("unk_id", unk_id, &scores.unk_id())?;
                same("byte_fallback", byte_fallback, &scores.byte_fallback())
            }
            (
                Self::WordPiece {
                    prefix,
                    unk_id,
                    lowercase,
                },
                Pipeline::WordPiece {
                    prefix: file_prefix,
                    unk_id: file_unk,
                    lowercase: file_lowercase,
                    ..
                },
            ) => {
                same("prefix", prefix, file_prefix)?;
                same("unk_id", unk_id, file_unk)?;
                same("lowercase", lowercase, file_lowercase)
            }
            (
                Self::SentencePieceBpe {
                    replacement,
                    prepend,
                    unk_id,
                    ..
                },
                Pipeline::ByteFallbackReplace {
                    normalizer_from,
                    normalizer_to,
                    unk_token_id,
                    dummy_prefix,
                    ..
                },
            ) => {
                same("the replaced text", &" ", &normalizer_from.as_str())?;
                same("replacement", replacement, normalizer_to)?;
                if let Some(prepend) = prepend {
                    let file_prepend = match dummy_prefix {
                        DummyPrefix::None => Prepend::None,
                        DummyPrefix::EverySegment | DummyPrefix::EveryUnmarkedSegment => {
                            Prepend::Always
                        }
                        DummyPrefix::FirstSegment | DummyPrefix::Input => Prepend::First,
                    };
                    same("prepend", prepend, &file_prepend)?;
                }
                same("unk_id", &Some(*unk_id), unk_token_id)
            }
            (kind, pipeline) => bail!(
                "the spec states a `{}` tokenizer and the tokenizer file holds a {} pipeline",
                kind.name(),
                pipeline.family()
            ),
        }
    }
}

impl TokenizerSpec {
    /// The spec of a source at the model's ids already: every special, those
    /// below the offset among them, is one the source spells at its id.
    pub fn at_the_models_ids(&self) -> Result<TokenizerSpec> {
        ensure!(
            self.offset > 0,
            "the source is stated as already shifted (`{SHIFTED}`) and the spec states no offset"
        );
        Ok(TokenizerSpec {
            offset: 0,
            ..self.clone()
        })
    }

    /// The spec as its source states the ids, `offset` below the model's:
    /// its count less the shift, and only the specials at or past it.
    fn as_its_source_states(&self) -> Result<TokenizerSpec> {
        let vocab = self.vocab.checked_sub(self.offset).with_context(|| {
            format!(
                "the spec shifts the source's ids by {} past its {}-token vocabulary",
                self.offset, self.vocab
            )
        })?;
        Ok(TokenizerSpec {
            kind: self.kind.clone(),
            vocab,
            specials: self
                .specials
                .iter()
                .filter(|(_, id)| **id >= self.offset)
                .map(|(token, id)| (token.clone(), id - self.offset))
                .collect(),
            roles: self.roles.clone(),
            text: self.text.clone(),
            shown: self.shown.clone(),
            offset: 0,
        })
    }

    /// The vocabulary count and every pinned special.
    ///
    /// A source may spell more ids than the spec states, but only as added
    /// tokens past them (a repack that appends tokens the model never
    /// names): each id from the spec's count on must be an added token. They
    /// are read as the source spells them and hold no role the spec states.
    pub fn verify(&self, tokenizer: &Tokenizer) -> Result<()> {
        let found = tokenizer.vocab_size();
        let stated = self.vocab as usize;
        ensure!(
            found >= stated,
            "the spec states a {stated}-token vocabulary and the tokenizer spells {found}"
        );
        if found > stated {
            let added: std::collections::HashSet<u32> =
                tokenizer.added_tokens.iter().map(|t| t.id).collect();
            if let Some(id) = (self.vocab..found as u32).find(|id| !added.contains(id)) {
                bail!(
                    "the spec states a {stated}-token vocabulary and the tokenizer spells \
                     {found}; past the spec's ids only added tokens may follow, and id {id} \
                     ({:?}) is of the base vocabulary",
                    String::from_utf8_lossy(&tokenizer.id_to_token(id).unwrap_or_default())
                );
            }
        }
        for (token, &want) in &self.specials {
            match tokenizer.token_to_id(token) {
                Some(id) if id == want => {}
                Some(id) => {
                    bail!("the spec pins {token:?} at id {want} and the tokenizer holds it at {id}")
                }
                None => bail!(
                    "the spec pins {token:?} at id {want} and the tokenizer spells no such token"
                ),
            }
        }
        Ok(())
    }
}

impl Tokenizer {
    /// A tokenizer read from `source` the way `spec` states, and verified
    /// against it.
    pub fn from_spec(spec: &TokenizerSpec, source: Source<'_>) -> Result<Self> {
        ensure!(
            spec.offset == 0 || !matches!(source, Source::Tekken(_)),
            "a tekken.json places its specials below its ranks itself; the spec states no offset"
        );
        let unshifted;
        let source_spec = if spec.offset > 0 {
            unshifted = spec.as_its_source_states()?;
            &unshifted
        } else {
            spec
        };
        let tokenizer = Self::from_source(source_spec, source)?;
        let tokenizer = if spec.offset > 0 {
            tokenizer.offset_by(spec.offset, &spec.specials)?
        } else {
            tokenizer
        };
        let tokenizer = spec.kind.amend(tokenizer)?;
        spec.verify(&tokenizer)?;
        tokenizer.with_text(&spec.text, &spec.roles)
    }

    /// The tokenizer `source` holds, read with `spec`'s kind and checked
    /// against the ids it states.
    fn from_source(spec: &TokenizerSpec, source: Source<'_>) -> Result<Self> {
        Ok(match source {
            Source::HfJson(json) | Source::HfJsonResplit { json, .. } => {
                let mut tokenizer = huggingface::from_slice(json)?;
                if let Source::HfJsonResplit { older, .. } = source
                    && let Kind::ByteBpe {
                        split: Some(want), ..
                    } = &spec.kind
                    && let Some(want) = want.one()
                    && let Pipeline::ByteLevelRegex { splitters, .. } = &mut tokenizer.pipeline
                    && let [splitter] = splitters.as_mut_slice()
                    && (splitter.regex.as_str() == older
                        || crate::loader::oniguruma::as_fancy(older) == splitter.regex.as_str())
                {
                    splitter.regex =
                        fancy_regex::Regex::new(&crate::loader::oniguruma::as_fancy(want))?;
                }
                spec.kind.check(&tokenizer.pipeline)?;
                tokenizer
            }
            Source::Tiktoken { ranks, config } => {
                let ranks = std::str::from_utf8(ranks).context("a tiktoken rank file is text")?;
                tiktoken::from_spec(spec, ranks, config)?
            }
            Source::Tekken(json) => {
                let tokenizer = tekken::from_slice(json)?;
                ensure!(
                    tokenizer.vocab_size() == spec.vocab as usize,
                    "the spec states a {}-token vocabulary and the tekken.json {} (its \
                     default_vocab_size)",
                    spec.vocab,
                    tokenizer.vocab_size()
                );
                spec.kind.check(&tokenizer.pipeline)?;
                tokenizer
            }
            Source::SentencePiece(model) => {
                let tokenizer = sentencepiece::from_slice(model)?;
                spec.kind.check(&tokenizer.pipeline)?;
                tokenizer
            }
            Source::Gguf(tables) => gguf::from_spec(spec, &tables)?,
            Source::VocabList(bytes) => {
                let text = std::str::from_utf8(bytes).context("a vocabulary list is text")?;
                vocab_list::from_spec(spec, text)?
            }
            Source::VocabMerges {
                vocab,
                merges,
                config,
            } => {
                let merges = std::str::from_utf8(merges).context("a merges list is text")?;
                vocab_merges::from_spec(spec, vocab, merges, config)?
            }
            Source::CharMap { file, key } => char_map::from_spec(spec, file, key)?,
        })
    }

    /// [`Tokenizer::from_spec`] over a file: a tiktoken rank file (with the
    /// `tokenizer_config.json` beside it, if any), a `tekken.json` or a
    /// SentencePiece model (`*.model`) by its name, otherwise a `tokenizer.json`.
    pub fn from_spec_file(spec: &TokenizerSpec, path: &Path) -> Result<Self> {
        let read = |path: &Path| {
            std::fs::read(path).with_context(|| format!("reading {}", path.display()))
        };
        let bytes = read(path)?;
        let tokenizer = if crate::loader::is_tiktoken_path(path) {
            let config_path = path.with_file_name("tokenizer_config.json");
            let config = if config_path.exists() {
                Some(read(&config_path)?)
            } else {
                None
            };
            Self::from_spec(
                spec,
                Source::Tiktoken {
                    ranks: &bytes,
                    config: config.as_deref(),
                },
            )
        } else if tekken::is_tekken_path(path) {
            Self::from_spec(spec, Source::Tekken(&bytes))
        } else if sentencepiece::is_sentencepiece_path(path) {
            Self::from_spec(spec, Source::SentencePiece(&bytes))
        } else if vocab_list::is_vocab_list_path(path) {
            Self::from_spec(spec, Source::VocabList(&bytes))
        } else {
            Self::from_spec(spec, Source::HfJson(&bytes))
        };
        tokenizer.with_context(|| format!("reading {}", path.display()))
    }

    /// [`Tokenizer::from_spec`] over the character map under `key` of the
    /// JSON file at `path` ([`Source::CharMap`]).
    pub fn from_spec_char_map(spec: &TokenizerSpec, path: &Path, key: &str) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_spec(spec, Source::CharMap { file: &bytes, key })
            .with_context(|| format!("reading {}#{key}", path.display()))
    }

    /// [`Tokenizer::from_spec`] over a vocabulary and merges pair
    /// ([`Source::VocabMerges`]) read from `vocab` and `merges`, with the
    /// `tokenizer_config.json` beside `vocab`, if any.
    pub fn from_spec_pair(spec: &TokenizerSpec, vocab: &Path, merges: &Path) -> Result<Self> {
        let read = |path: &Path| {
            std::fs::read(path).with_context(|| format!("reading {}", path.display()))
        };
        let (vocab_bytes, merges_bytes) = (read(vocab)?, read(merges)?);
        let config_path = vocab.with_file_name("tokenizer_config.json");
        let config = if config_path.is_file() {
            Some(read(&config_path)?)
        } else {
            None
        };
        Self::from_spec(
            spec,
            Source::VocabMerges {
                vocab: &vocab_bytes,
                merges: &merges_bytes,
                config: config.as_deref(),
            },
        )
        .with_context(|| format!("reading {} and {}", vocab.display(), merges.display()))
    }
}

/// A splitter a step of `split`, each keeping its matches and dropping the
/// text between (`re.findall`).
fn kept_matches(split: &Split) -> Result<Vec<Splitter>> {
    split
        .steps()
        .into_iter()
        .map(|step| {
            Ok(Splitter {
                regex: fancy_regex::Regex::new(step)
                    .with_context(|| format!("compiling the spec's split regex {step:?}"))?,
                keep_gaps: false,
            })
        })
        .collect()
}
