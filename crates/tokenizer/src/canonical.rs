use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::bpe::BpeTable;
use crate::{AddedToken, BpeMode, DummyPrefix, Pipeline, Splitter, Tokenizer};

pub const VERSION: &str = "pie.tokenizer/1";

pub const NO_TOKEN: u32 = u32::MAX;

pub const VOCAB_BYTES: &str = "tokenizer/vocab_bytes";
pub const VOCAB_OFFSETS: &str = "tokenizer/vocab_offsets";
pub const MERGE_TABLE: &str = "tokenizer/merge_table";
pub const BYTE_FALLBACK: &str = "tokenizer/byte_fallback";
pub const DESCRIPTOR: &str = "tokenizer/descriptor";
pub const UNIGRAM_SCORES: &str = "tokenizer/unigram_scores";

pub const OBJECTS: [&str; 5] = [
    BYTE_FALLBACK,
    DESCRIPTOR,
    MERGE_TABLE,
    VOCAB_BYTES,
    VOCAB_OFFSETS,
];

pub const OPTIONAL_OBJECTS: [&str; 1] = [UNIGRAM_SCORES];

/// The object `name` of the tokenizer that goes by `prefix`.
#[must_use]
pub fn under(prefix: &str, name: &str) -> String {
    format!("{prefix}/{}", name.trim_start_matches("tokenizer/"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalTokenizer {
    pub byte_fallback: Vec<u8>,
    pub descriptor: Vec<u8>,
    pub merge_table: Vec<u8>,
    pub unigram_scores: Option<Vec<u8>>,
    pub vocab_bytes: Vec<u8>,
    pub vocab_offsets: Vec<u8>,
}

impl CanonicalTokenizer {
    pub fn objects(&self) -> Vec<(&'static str, &[u8])> {
        let mut out: Vec<(&'static str, &[u8])> = vec![
            (BYTE_FALLBACK, &self.byte_fallback),
            (DESCRIPTOR, &self.descriptor),
            (MERGE_TABLE, &self.merge_table),
        ];
        if let Some(scores) = &self.unigram_scores {
            out.push((UNIGRAM_SCORES, scores));
        }
        out.push((VOCAB_BYTES, &self.vocab_bytes));
        out.push((VOCAB_OFFSETS, &self.vocab_offsets));
        out
    }

    pub fn from_objects(mut read: impl FnMut(&str) -> Option<Vec<u8>>) -> Result<Self> {
        let mut fetch = |name: &str| -> Result<Vec<u8>> {
            read(name).with_context(|| format!("the artifact has no '{name}' object"))
        };
        let byte_fallback = fetch(BYTE_FALLBACK)?;
        let descriptor = fetch(DESCRIPTOR)?;
        let merge_table = fetch(MERGE_TABLE)?;
        let vocab_bytes = fetch(VOCAB_BYTES)?;
        let vocab_offsets = fetch(VOCAB_OFFSETS)?;
        Ok(Self {
            byte_fallback,
            descriptor,
            merge_table,
            unigram_scores: read(UNIGRAM_SCORES),
            vocab_bytes,
            vocab_offsets,
        })
    }

    /// [`Self::objects`], each under `prefix` in place of `tokenizer`: the
    /// names one of several tokenizers of an artifact goes by.
    #[must_use]
    pub fn objects_under(&self, prefix: &str) -> Vec<(String, Vec<u8>)> {
        (self.objects().into_iter())
            .map(|(name, bytes)| (under(prefix, name), bytes.to_vec()))
            .collect()
    }

    /// [`Self::from_objects`] of those [`Self::objects_under`] names.
    pub fn from_objects_under(
        prefix: &str,
        mut read: impl FnMut(&str) -> Option<Vec<u8>>,
    ) -> Result<Self> {
        Self::from_objects(|name| read(&under(prefix, name)))
    }

    pub fn byte_size(&self) -> usize {
        self.objects().iter().map(|(_, bytes)| bytes.len()).sum()
    }
}

#[derive(Serialize, Deserialize, Debug, PartialEq, Eq)]
struct Descriptor {
    version: String,
    pipeline: PipelineDescriptor,
    added_tokens: Vec<AddedTokenDescriptor>,
    /// The added tokens matched after the normalizer, by id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    normalized_tokens: Vec<u32>,
}

#[derive(Serialize, Deserialize, Debug, PartialEq, Eq)]
#[serde(untagged)]
enum SplitterDescriptor {
    Isolated(String),
    Explicit { pattern: String, keep_gaps: bool },
}

impl SplitterDescriptor {
    fn pattern(&self) -> &str {
        match self {
            Self::Isolated(p) => p,
            Self::Explicit { pattern, .. } => pattern,
        }
    }

    fn keep_gaps(&self) -> bool {
        match self {
            Self::Isolated(_) => true,
            Self::Explicit { keep_gaps, .. } => *keep_gaps,
        }
    }
}

#[derive(Serialize, Deserialize, Debug, PartialEq, Eq, Default, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum DummyPrefixDescriptor {
    #[default]
    None,
    EverySegment,
    EveryUnmarkedSegment,
    FirstSegment,
}

#[derive(Serialize, Deserialize, Debug, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum PipelineDescriptor {
    ByteLevelRegex {
        nfc: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        collapse_whitespace: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        lowercase: bool,
        splitters: Vec<SplitterDescriptor>,
        prefer_whole_token: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        end_of_word_suffix: Option<String>,
    },
    CharBpe {
        splitters: Vec<SplitterDescriptor>,
        unk_token_id: Option<u32>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        join_with_space: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        space_id: Option<u32>,
    },
    ByteFallbackReplace {
        normalizer_from: String,
        normalizer_to: String,
        unk_token_id: Option<u32>,
        #[serde(default)]
        dummy_prefix: DummyPrefixDescriptor,
        #[serde(default)]
        strip_decoder_marker: bool,
        /// The normalizer's steps before spaces become markers; an artifact
        /// baked before they were kept ran none.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        normalizers: Vec<crate::normalize::StepDescriptor>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        split_markers: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        split_cjk: bool,
    },
    Unigram {
        replacement: String,
        prepend_always: bool,
        unk_id: u32,
        /// The normalizer's steps; an artifact baked before they were kept
        /// stated none and collapsed space runs.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        normalizers: Option<Vec<crate::normalize::StepDescriptor>>,
        /// `whole`, `metaspace` or `whitespace` ([`crate::UnigramSplit`]);
        /// an artifact baked before it was kept walked the text whole.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        split: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        byte_fallback: bool,
    },
    WordPiece {
        prefix: String,
        unk_id: u32,
        max_input_chars: usize,
        clean_text: bool,
        handle_chinese_chars: bool,
        strip_accents: bool,
        lowercase: bool,
        cleanup: bool,
    },
    RawChar,
}

#[derive(Serialize, Deserialize, Debug, PartialEq, Eq)]
struct AddedTokenDescriptor {
    id: u32,
    content: String,
    special: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    /// Whether the model states it as text; an artifact baked before it was
    /// kept states none.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    text: bool,
}

impl Tokenizer {
    pub fn to_canonical(&self) -> Result<CanonicalTokenizer> {
        ensure!(
            self.bpe.encode_map_is_derivable(),
            "this tokenizer's encode map cannot be recovered from its vocabulary, so \
             serializing it would change how it tokenizes; this happens when an added \
             token overwrote an id whose original bytes are still encodable"
        );

        let decode = self.bpe.decode_table();
        let mut vocab_bytes = Vec::new();
        let mut vocab_offsets = Vec::with_capacity((decode.len() + 1) * 4);
        vocab_offsets.extend_from_slice(&0u32.to_le_bytes());
        for (id, bytes) in decode.iter().enumerate() {
            let bytes = bytes.as_deref().with_context(|| {
                format!("token id {id} carries no bytes; a vocabulary with a hole in it has no canonical form")
            })?;
            vocab_bytes.extend_from_slice(bytes);
            let end = u32::try_from(vocab_bytes.len())
                .context("the concatenated vocabulary exceeds 4 GiB")?;
            vocab_offsets.extend_from_slice(&end.to_le_bytes());
        }

        let quads = self.bpe.merge_quads();
        let mut merge_table = Vec::with_capacity(quads.len() * 16);
        for (left, right, rank, merged) in quads {
            for value in [left, right, rank, merged] {
                merge_table.extend_from_slice(&value.to_le_bytes());
            }
        }

        let mut byte_fallback = Vec::with_capacity(256 * 4);
        for entry in self.bpe.byte_fallback_table() {
            byte_fallback.extend_from_slice(&entry.unwrap_or(NO_TOKEN).to_le_bytes());
        }

        let descriptor = Descriptor {
            version: VERSION.to_string(),
            pipeline: describe_pipeline(&self.pipeline),
            added_tokens: self.added_token_descriptors(),
            normalized_tokens: self.matched_after_normalizer(),
        };
        let descriptor = serde_json::to_vec(&descriptor).context("encoding the descriptor")?;

        let unigram_scores = match &self.pipeline {
            Pipeline::Unigram { scores, .. } => {
                let by_id = scores.scores_by_id(decode.len());
                let mut bytes = Vec::with_capacity(by_id.len() * 4);
                for score in by_id {
                    bytes.extend_from_slice(&score.to_le_bytes());
                }
                Some(bytes)
            }
            _ => None,
        };

        Ok(CanonicalTokenizer {
            byte_fallback,
            descriptor,
            merge_table,
            unigram_scores,
            vocab_bytes,
            vocab_offsets,
        })
    }

    fn added_token_descriptors(&self) -> Vec<AddedTokenDescriptor> {
        self.added_tokens
            .iter()
            .map(|token| AddedTokenDescriptor {
                id: token.id,
                content: self
                    .bpe
                    .id_to_bytes(token.id)
                    .map(String::from_utf8_lossy)
                    .unwrap_or_default()
                    .into_owned(),
                special: self.special_token_ids.binary_search(&token.id).is_ok(),
                lstrip: token.lstrip,
                rstrip: token.rstrip,
                text: token.text,
            })
            .collect()
    }
}

fn describe_pipeline(pipeline: &Pipeline) -> PipelineDescriptor {
    match pipeline {
        Pipeline::Unigram {
            replacement,
            prepend_always,
            scores,
            normalizers,
            split,
        } => PipelineDescriptor::Unigram {
            replacement: replacement.clone(),
            prepend_always: *prepend_always,
            unk_id: scores.unk_id(),
            normalizers: Some(
                normalizers
                    .iter()
                    .map(crate::normalize::Step::describe)
                    .collect(),
            ),
            split: Some(
                match split {
                    crate::UnigramSplit::Whole => "whole",
                    crate::UnigramSplit::Metaspace => "metaspace",
                    crate::UnigramSplit::Whitespace => "whitespace",
                    crate::UnigramSplit::Words => "words",
                }
                .to_string(),
            ),
            byte_fallback: scores.byte_fallback(),
        },
        Pipeline::WordPiece {
            prefix,
            unk_id,
            max_input_chars,
            clean_text,
            handle_chinese_chars,
            strip_accents,
            lowercase,
            cleanup,
        } => PipelineDescriptor::WordPiece {
            prefix: prefix.clone(),
            unk_id: *unk_id,
            max_input_chars: *max_input_chars,
            clean_text: *clean_text,
            handle_chinese_chars: *handle_chinese_chars,
            strip_accents: *strip_accents,
            lowercase: *lowercase,
            cleanup: *cleanup,
        },
        Pipeline::ByteLevelRegex {
            nfc,
            collapse_whitespace,
            lowercase,
            splitters,
            bpe_mode,
            end_of_word_suffix,
        } => PipelineDescriptor::ByteLevelRegex {
            nfc: *nfc,
            collapse_whitespace: *collapse_whitespace,
            lowercase: *lowercase,
            splitters: describe_splitters(splitters),
            prefer_whole_token: *bpe_mode == BpeMode::PreferWholeToken,
            end_of_word_suffix: end_of_word_suffix.clone(),
        },
        Pipeline::CharBpe {
            splitters,
            unk_token_id,
            join_with_space,
            space_id,
        } => PipelineDescriptor::CharBpe {
            splitters: describe_splitters(splitters),
            unk_token_id: *unk_token_id,
            join_with_space: *join_with_space,
            space_id: *space_id,
        },
        Pipeline::ByteFallbackReplace {
            normalizer_from,
            normalizer_to,
            unk_token_id,
            dummy_prefix,
            strip_decoder_marker,
            normalizers,
            split_markers,
            split_cjk,
        } => PipelineDescriptor::ByteFallbackReplace {
            normalizer_from: normalizer_from.clone(),
            normalizer_to: normalizer_to.clone(),
            unk_token_id: *unk_token_id,
            dummy_prefix: match dummy_prefix {
                DummyPrefix::None => DummyPrefixDescriptor::None,
                DummyPrefix::EverySegment => DummyPrefixDescriptor::EverySegment,
                DummyPrefix::EveryUnmarkedSegment => DummyPrefixDescriptor::EveryUnmarkedSegment,
                DummyPrefix::FirstSegment => DummyPrefixDescriptor::FirstSegment,
            },
            strip_decoder_marker: *strip_decoder_marker,
            normalizers: normalizers
                .iter()
                .map(crate::normalize::Step::describe)
                .collect(),
            split_markers: *split_markers,
            split_cjk: *split_cjk,
        },
        Pipeline::RawChar => PipelineDescriptor::RawChar,
    }
}

impl Tokenizer {
    pub fn from_canonical(objects: &CanonicalTokenizer) -> Result<Self> {
        let descriptor: Descriptor =
            serde_json::from_slice(&objects.descriptor).context("decoding the descriptor")?;
        ensure!(
            descriptor.version == VERSION,
            "this artifact's tokenizer is {:?}, and this build reads {VERSION}; \
             regenerate it with `ztensor import --force`",
            descriptor.version
        );

        let offsets = read_u32s(&objects.vocab_offsets, "vocab_offsets")?;
        ensure!(
            !offsets.is_empty(),
            "vocab_offsets is empty; it holds one more entry than there are tokens"
        );
        ensure!(
            offsets[0] == 0,
            "vocab_offsets starts at {} rather than 0",
            offsets[0]
        );
        let mut vocab = Vec::with_capacity(offsets.len() - 1);
        for (id, window) in offsets.windows(2).enumerate() {
            let (start, end) = (window[0] as usize, window[1] as usize);
            ensure!(
                start <= end && end <= objects.vocab_bytes.len(),
                "token id {id} spans [{start}, {end}) outside a {}-byte vocabulary",
                objects.vocab_bytes.len()
            );
            vocab.push(objects.vocab_bytes[start..end].to_vec());
        }
        ensure!(
            offsets[offsets.len() - 1] as usize == objects.vocab_bytes.len(),
            "vocab_offsets accounts for {} of {} vocabulary bytes",
            offsets[offsets.len() - 1],
            objects.vocab_bytes.len()
        );

        let flat = read_u32s(&objects.merge_table, "merge_table")?;
        ensure!(
            flat.len() % 4 == 0,
            "merge_table holds {} values, which is not a whole number of \
             (left, right, rank, merged) quads",
            flat.len()
        );
        let merges: Vec<(u32, u32, u32, u32)> = flat
            .as_chunks::<4>()
            .0
            .iter()
            .map(|quad| (quad[0], quad[1], quad[2], quad[3]))
            .collect();

        let fallback = read_u32s(&objects.byte_fallback, "byte_fallback")?;
        ensure!(
            fallback.len() == 256,
            "byte_fallback holds {} entries rather than 256",
            fallback.len()
        );
        let mut byte_fallback_ids = [None; 256];
        for (byte, &id) in fallback.iter().enumerate() {
            byte_fallback_ids[byte] = (id != NO_TOKEN).then_some(id);
        }

        let pipeline = rebuild_pipeline(
            descriptor.pipeline,
            &vocab,
            objects.unigram_scores.as_deref(),
        )?;
        let bpe = BpeTable::from_canonical(vocab, &merges, byte_fallback_ids)?;
        let added_tokens = descriptor
            .added_tokens
            .into_iter()
            .map(|token| AddedToken {
                id: token.id,
                content: token.content,
                special: token.special,
                lstrip: token.lstrip,
                rstrip: token.rstrip,
                text: token.text,
            })
            .collect();
        Tokenizer::new(bpe, pipeline, added_tokens)?
            .match_after_normalizer(&descriptor.normalized_tokens)
    }
}

fn rebuild_pipeline(
    descriptor: PipelineDescriptor,
    vocab: &[Vec<u8>],
    scores: Option<&[u8]>,
) -> Result<Pipeline> {
    Ok(match descriptor {
        PipelineDescriptor::Unigram {
            replacement,
            prepend_always,
            unk_id,
            normalizers,
            split,
            byte_fallback,
        } => {
            let raw = scores.context(
                "this artifact's tokenizer is a Unigram and carries no \
                 `tokenizer/unigram_scores` object; re-import it with \
                 `ztensor import --force`",
            )?;
            ensure!(
                raw.len() == vocab.len() * 4,
                "the score plane holds {} bytes and the vocabulary is {} pieces",
                raw.len(),
                vocab.len()
            );
            let pieces: Vec<(String, f32)> = vocab
                .iter()
                .zip(raw.as_chunks::<4>().0)
                .map(|(piece, word)| {
                    let piece = std::str::from_utf8(piece)
                        .context("a Unigram piece is not UTF-8")?
                        .to_string();
                    let score = f32::from_le_bytes(*word);
                    Ok((piece, score))
                })
                .collect::<Result<Vec<_>>>()?;
            let normalizers = match normalizers {
                Some(steps) => steps
                    .iter()
                    .map(crate::normalize::Step::rebuild)
                    .collect::<Result<Vec<_>>>()?,
                None => vec![crate::normalize::Step::rebuild(
                    &crate::normalize::StepDescriptor::Replace {
                        literal: None,
                        regex: Some(" {2,}".to_string()),
                        content: " ".to_string(),
                    },
                )?],
            };
            let split = match split.as_deref() {
                None | Some("whole") => crate::UnigramSplit::Whole,
                Some("metaspace") => crate::UnigramSplit::Metaspace,
                Some("whitespace") => crate::UnigramSplit::Whitespace,
                Some("words") => crate::UnigramSplit::Words,
                Some(other) => anyhow::bail!("a Unigram split {other:?}"),
            };
            Pipeline::Unigram {
                scores: crate::unigram::UnigramScores::from_scores(&pieces, unk_id, byte_fallback)?,
                replacement,
                prepend_always,
                normalizers,
                split,
            }
        }
        PipelineDescriptor::ByteLevelRegex {
            nfc,
            collapse_whitespace,
            lowercase,
            splitters,
            prefer_whole_token,
            end_of_word_suffix,
        } => {
            let splitters = rebuild_splitters(&splitters)?;
            Pipeline::ByteLevelRegex {
                nfc,
                collapse_whitespace,
                lowercase,
                splitters,
                bpe_mode: if prefer_whole_token {
                    BpeMode::PreferWholeToken
                } else {
                    BpeMode::Merge
                },
                end_of_word_suffix,
            }
        }
        PipelineDescriptor::CharBpe {
            splitters,
            unk_token_id,
            join_with_space,
            space_id,
        } => Pipeline::CharBpe {
            splitters: rebuild_splitters(&splitters)?,
            unk_token_id,
            join_with_space,
            space_id,
        },
        PipelineDescriptor::ByteFallbackReplace {
            normalizer_from,
            normalizer_to,
            unk_token_id,
            dummy_prefix,
            strip_decoder_marker,
            normalizers,
            split_markers,
            split_cjk,
        } => Pipeline::ByteFallbackReplace {
            normalizer_from,
            normalizer_to,
            unk_token_id,
            dummy_prefix: match dummy_prefix {
                DummyPrefixDescriptor::None => DummyPrefix::None,
                DummyPrefixDescriptor::EverySegment => DummyPrefix::EverySegment,
                DummyPrefixDescriptor::EveryUnmarkedSegment => DummyPrefix::EveryUnmarkedSegment,
                DummyPrefixDescriptor::FirstSegment => DummyPrefix::FirstSegment,
            },
            strip_decoder_marker,
            normalizers: normalizers
                .iter()
                .map(crate::normalize::Step::rebuild)
                .collect::<Result<Vec<_>>>()?,
            split_markers,
            split_cjk,
        },
        PipelineDescriptor::WordPiece {
            prefix,
            unk_id,
            max_input_chars,
            clean_text,
            handle_chinese_chars,
            strip_accents,
            lowercase,
            cleanup,
        } => Pipeline::WordPiece {
            prefix,
            unk_id,
            max_input_chars,
            clean_text,
            handle_chinese_chars,
            strip_accents,
            lowercase,
            cleanup,
        },
        PipelineDescriptor::RawChar => Pipeline::RawChar,
    })
}

fn describe_splitters(splitters: &[Splitter]) -> Vec<SplitterDescriptor> {
    splitters
        .iter()
        .map(|s| {
            if s.keep_gaps {
                SplitterDescriptor::Isolated(s.regex.as_str().to_string())
            } else {
                SplitterDescriptor::Explicit {
                    pattern: s.regex.as_str().to_string(),
                    keep_gaps: false,
                }
            }
        })
        .collect()
}

fn rebuild_splitters(splitters: &[SplitterDescriptor]) -> Result<Vec<Splitter>> {
    splitters
        .iter()
        .map(|d| {
            let pattern = d.pattern();
            Ok(Splitter {
                regex: fancy_regex::Regex::new(pattern)
                    .with_context(|| format!("recompiling splitter {pattern:?}"))?,
                keep_gaps: d.keep_gaps(),
            })
        })
        .collect()
}

fn read_u32s(bytes: &[u8], what: &str) -> Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        bail!("{what} is {} bytes, not a whole number of u32", bytes.len());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}
