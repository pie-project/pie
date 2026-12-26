mod bpe;
pub mod canonical;
pub mod contract;
pub mod loader;
mod marked;
mod normalize;
pub mod spec;
mod unigram;
mod wordpiece;

use anyhow::Context as _;
use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use smallvec::SmallVec;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use bpe::BpeTable;
pub use marked::Mark;
use marked::{AddedMatcher, Marked};
pub use spec::{
    Candidate, GGUF_JSON, GGUF_METADATA, Kind, Prepend, SHIPPED, Source, Split, TokenizerSpec,
};

#[derive(Debug, Clone)]
pub struct AddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    /// Whether it is ordinary text to its release ([`TokenizerSpec::text`]):
    /// matched in a request's text as in a template's.
    pub text: bool,
}

impl AddedToken {
    /// Whether it matches in data: text, or whitespace alone, which marks
    /// nothing.
    pub(crate) fn matches_in_data(&self) -> bool {
        self.text || marked::blank(&self.content)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BpeMode {
    Merge,
    PreferWholeToken,
}

impl BpeMode {
    #[inline]
    fn prefer_whole_token(self) -> bool {
        matches!(self, Self::PreferWholeToken)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum DummyPrefix {
    #[default]
    None,
    /// A marker before every segment (a `Prepend` normalizer).
    EverySegment,
    /// A marker before every segment that starts with none (a `Metaspace`
    /// prepending `always`).
    EveryUnmarkedSegment,
    FirstSegment,
    /// A marker before the input, whatever it starts with (SentencePiece's
    /// `add_dummy_prefix`).
    Input,
}

#[derive(Debug)]
pub(crate) struct Splitter {
    pub(crate) regex: fancy_regex::Regex,
    pub(crate) keep_gaps: bool,
}

fn collapse_whitespace_to_space(text: &str) -> Cow<'_, str> {
    let mut needs_change = false;
    let mut prev_ws = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if ch != ' ' || prev_ws {
                needs_change = true;
                break;
            }
            prev_ws = true;
        } else {
            prev_ws = false;
        }
    }
    if !needs_change {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut in_run = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !in_run {
                out.push(' ');
                in_run = true;
            }
        } else {
            in_run = false;
            out.push(ch);
        }
    }
    Cow::Owned(out)
}

/// How a Unigram's pre-tokenizer cuts normalized text into the pieces each
/// walked alone: Hugging Face's `Metaspace` (spaces become the replacement,
/// the text prefixed with one), split before each replacement or not, or a
/// `WhitespaceSplit` before it (each word its own piece, prefixed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnigramSplit {
    Whole,
    Metaspace,
    Whitespace,
    /// A `Whitespace` pre-tokenizer first: words and runs of punctuation.
    Words,
}

#[derive(Debug)]
pub(crate) enum Pipeline {
    ByteLevelRegex {
        nfc: bool,
        collapse_whitespace: bool,
        lowercase: bool,
        splitters: Vec<Splitter>,
        bpe_mode: BpeMode,
        end_of_word_suffix: Option<String>,
    },
    CharBpe {
        splitters: Vec<Splitter>,
        unk_token_id: Option<u32>,
        join_with_space: bool,
        /// The token a space is spelled as (`[SPACE]`): each space of the
        /// text encodes to it, and it decodes to a space, the pieces between
        /// joined as they are.
        space_id: Option<u32>,
    },
    ByteFallbackReplace {
        normalizer_from: String,
        normalizer_to: String,
        unk_token_id: Option<u32>,
        dummy_prefix: DummyPrefix,
        strip_decoder_marker: bool,
        /// The normalizer's steps before spaces become markers.
        normalizers: Vec<normalize::Step>,
        /// Cut before each marker, each piece merged alone (a `Metaspace`
        /// stating `split`).
        split_markers: bool,
        /// Whether a piece of two CJK characters or more encodes as its
        /// characters' own pieces, as a release masking multi-character
        /// Chinese pieces encodes (VoxCPM's).
        split_cjk: bool,
        /// Whether a run of spaces is one, and those at the input's ends are
        /// none (SentencePiece's `remove_extra_whitespaces`).
        squeeze_spaces: bool,
    },
    Unigram {
        scores: crate::unigram::UnigramScores,
        replacement: String,
        prepend_always: bool,
        /// The normalizer's steps, run before the pre-tokenizer.
        normalizers: Vec<normalize::Step>,
        /// How the normalized text is cut into the pieces each walked alone.
        split: UnigramSplit,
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

impl Pipeline {
    /// The pipeline's family, as a spec names it.
    fn family(&self) -> &'static str {
        match self {
            Self::ByteLevelRegex { .. } => "byte_bpe",
            Self::CharBpe { .. } => "char_bpe",
            Self::ByteFallbackReplace { .. } => "sentencepiece_bpe",
            Self::Unigram { .. } => "unigram",
            Self::WordPiece { .. } => "wordpiece",
            Self::RawChar => "raw",
        }
    }

    fn grammar_token_bytes(&self, raw: Arc<[u8]>) -> Arc<[u8]> {
        match self {
            Self::ByteLevelRegex { .. }
            | Self::CharBpe { .. }
            | Self::WordPiece { .. }
            | Self::RawChar => raw,
            Self::Unigram { replacement, .. } => {
                replace_bytes(raw.as_ref(), replacement.as_bytes(), b" ").into()
            }
            // A byte-fallback piece is mapped to its byte by the caller.
            Self::ByteFallbackReplace {
                normalizer_from,
                normalizer_to,
                ..
            } => byte_fallback_value(raw.as_ref())
                .map(|byte| Arc::from([byte]))
                .unwrap_or_else(|| {
                    replace_bytes(
                        raw.as_ref(),
                        normalizer_to.as_bytes(),
                        normalizer_from.as_bytes(),
                    )
                    .into()
                }),
        }
    }
}

/// Whether `c` is a CJK ideograph: the unified block, extension A, the
/// compatibility block or extension B.
fn is_cjk(c: char) -> bool {
    matches!(c, '\u{4e00}'..='\u{9fff}' | '\u{3400}'..='\u{4dbf}' | '\u{f900}'..='\u{faff}' | '\u{20000}'..='\u{2a6df}')
}

/// Each piece of `bpe` a pipeline splitting CJK encodes as its characters'
/// pieces: its text, the word marker dropped, two CJK characters or more,
/// each a piece of its own.
fn cjk_splits(bpe: &BpeTable, pipeline: &Pipeline) -> rustc_hash::FxHashMap<u32, Vec<u32>> {
    let Pipeline::ByteFallbackReplace {
        normalizer_to,
        split_cjk: true,
        ..
    } = pipeline
    else {
        return Default::default();
    };
    let mut splits = rustc_hash::FxHashMap::default();
    for id in 0..bpe.vocab_size() as u32 {
        let Some(text) = bpe
            .id_to_bytes(id)
            .and_then(|b| std::str::from_utf8(b).ok())
        else {
            continue;
        };
        let clean = text.replace(normalizer_to.as_str(), "");
        if clean.chars().count() < 2 || !clean.chars().all(is_cjk) {
            continue;
        }
        let chars: Option<Vec<u32>> = clean
            .chars()
            .map(|c| bpe.bytes_to_id(c.encode_utf8(&mut [0; 4]).as_bytes()))
            .collect();
        if let Some(chars) = chars {
            splits.insert(id, chars);
        }
    }
    splits
}

/// The ids of the added tokens data never spells, sorted.
fn markers(added: &[AddedToken]) -> Vec<u32> {
    let marking = added.iter().filter(|token| !token.matches_in_data());
    let mut ids: Vec<u32> = marking.map(|token| token.id).collect();
    ids.sort_unstable();
    ids
}

pub struct Tokenizer {
    bpe: BpeTable,

    pipeline: Pipeline,

    special_token_ids: Vec<u32>,
    added_token_matcher: Option<AddedMatcher>,
    /// The added tokens matched in a segment's normalized text
    /// ([`Tokenizer::match_after_normalizer`]).
    normalized_token_matcher: Option<AddedMatcher>,
    added_tokens: Vec<AddedToken>,
    /// Each piece a [`Pipeline::ByteFallbackReplace`] splitting CJK encodes
    /// as its characters' pieces, and those pieces.
    cjk_splits: rustc_hash::FxHashMap<u32, Vec<u32>>,
    /// The added tokens data never spells, sorted.
    markers: Vec<u32>,

    grammar: OnceLock<GrammarVocabulary>,
}

struct GrammarVocabulary {
    token_bytes: Vec<Option<Arc<[u8]>>>,
    sorted_token_ids: Vec<u32>,
    trie_subtree_end: Vec<usize>,
}

/// Whether decoding writes the special tokens' text or drops it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Specials {
    Keep,
    Skip,
}

pub struct TokenizerDecoder {
    tokenizer: Arc<Tokenizer>,
    skip_special: bool,
    pending_utf8: Vec<u8>,
    fallback_run: Vec<u8>,
    strip_armed: bool,
    emitted_any: bool,
}

impl Tokenizer {
    pub(crate) fn new(
        bpe: BpeTable,
        pipeline: Pipeline,
        added_tokens: Vec<AddedToken>,
    ) -> anyhow::Result<Self> {
        let mut special_token_ids: Vec<u32> = added_tokens
            .iter()
            .filter(|at| at.special)
            .map(|at| at.id)
            .collect();
        special_token_ids.sort_unstable();
        let markers = markers(&added_tokens);

        let added_token_matcher = AddedMatcher::of(&added_tokens, |_| true)?;

        let cjk_splits = cjk_splits(&bpe, &pipeline);
        Ok(Tokenizer {
            bpe,
            pipeline,
            special_token_ids,
            added_token_matcher,
            normalized_token_matcher: None,
            added_tokens,
            cjk_splits,
            markers,
            grammar: OnceLock::new(),
        })
    }

    /// Match the added tokens `ids` in what the normalizer makes of each
    /// segment the others leave, not in the text as given: a run of spaces
    /// and literal markers is then one run of markers to them.
    pub(crate) fn match_after_normalizer(mut self, ids: &[u32]) -> anyhow::Result<Self> {
        let after = |token: &AddedToken| ids.contains(&token.id);
        self.added_token_matcher = AddedMatcher::of(&self.added_tokens, |t| !after(t))?;
        self.normalized_token_matcher = AddedMatcher::of(&self.added_tokens, after)?;
        Ok(self)
    }

    /// State the added tokens `contents` spell to be ordinary text. Each is
    /// an added token its release flags no special, and not a token of
    /// `roles`. The role `pad` alone is excepted, flagged or not: it fills
    /// and marks nothing, and a release may pad with a word of its
    /// vocabulary (OpenCLIP bigG's, with `!`).
    pub fn with_text(
        mut self,
        contents: &std::collections::BTreeSet<String>,
        roles: &std::collections::BTreeMap<String, String>,
    ) -> anyhow::Result<Self> {
        if contents.is_empty() {
            return Ok(self);
        }
        for content in contents {
            if let Some((role, _)) =
                (roles.iter()).find(|(role, token)| *token == content && *role != "pad")
            {
                anyhow::bail!(
                    "the spec states {content:?} as text and gives it the role {role:?}; a \
                     token of a role marks something"
                );
            }
            let token = (self.added_tokens.iter_mut())
                .find(|token| token.content == *content)
                .with_context(|| {
                    format!(
                        "the spec states {content:?} as text and the tokenizer holds no such \
                         added token"
                    )
                })?;
            anyhow::ensure!(
                !token.special || roles.get("pad") == Some(content),
                "the spec states {content:?} as text and the tokenizer flags it special"
            );
            token.text = true;
        }
        self.markers = markers(&self.added_tokens);
        let after = self.matched_after_normalizer();
        self.match_after_normalizer(&after)
    }

    /// The tokens its release adds to the vocabulary.
    pub fn added_tokens(&self) -> &[AddedToken] {
        &self.added_tokens
    }

    /// The added tokens [`Tokenizer::match_after_normalizer`] took.
    pub(crate) fn matched_after_normalizer(&self) -> Vec<u32> {
        (self.normalized_token_matcher.iter())
            .flat_map(AddedMatcher::tokens)
            .map(|&i| self.added_tokens[i].id)
            .collect()
    }

    pub fn from_vocab(vocab: &[String]) -> Self {
        use std::collections::HashMap;
        let mut map: HashMap<u32, Vec<u8>> = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| (i as u32, s.as_bytes().to_vec()))
            .collect();
        let stated = u32::try_from(vocab.len()).expect("fixture vocabularies are small");
        for byte in 0u16..256 {
            map.insert(stated + u32::from(byte), vec![byte as u8]);
        }
        let bpe = bpe::BpeTable::from_decoder_map(map)
            .expect("enumerated vocabulary must have contiguous IDs");
        Self::new(bpe, Pipeline::RawChar, vec![])
            .expect("raw vocabulary must produce a valid tokenizer")
    }

    /// The tokenizer with every id `offset` higher, each id below it the
    /// special of `specials` stated there.
    pub(crate) fn offset_by(
        self,
        offset: u32,
        specials: &std::collections::BTreeMap<String, u32>,
    ) -> anyhow::Result<Self> {
        let named: std::collections::BTreeMap<u32, &str> = specials
            .iter()
            .filter(|(_, id)| **id < offset)
            .map(|(token, id)| (*id, token.as_str()))
            .collect();
        let mut below = Vec::with_capacity(offset as usize);
        for id in 0..offset {
            let token = named.get(&id).with_context(|| {
                format!(
                    "the spec shifts the source's ids by {offset} and names no special at id \
                     {id}; each id below the shift is a special the spec states"
                )
            })?;
            below.push(token.to_string());
        }
        let shift = |id: &mut Option<u32>| {
            if let Some(id) = id {
                *id += offset;
            }
        };
        let after_normalizer: Vec<u32> = (self.matched_after_normalizer().iter())
            .map(|id| id + offset)
            .collect();
        let mut pipeline = self.pipeline;
        match &mut pipeline {
            Pipeline::ByteLevelRegex { .. } => {}
            Pipeline::CharBpe {
                unk_token_id,
                space_id,
                ..
            } => {
                shift(unk_token_id);
                shift(space_id);
            }
            Pipeline::ByteFallbackReplace { unk_token_id, .. } => shift(unk_token_id),
            other => anyhow::bail!(
                "the spec shifts the source's ids, which a BPE's are, and the source is a `{}`",
                other.family()
            ),
        }
        let bpe = self.bpe.shifted(
            below
                .iter()
                .map(|token| token.as_bytes().to_vec())
                .collect(),
        )?;
        let mut added_tokens: Vec<AddedToken> = below
            .into_iter()
            .enumerate()
            .map(|(id, content)| AddedToken {
                id: id as u32,
                content,
                special: true,
                lstrip: false,
                rstrip: false,
                text: false,
            })
            .collect();
        added_tokens.extend(self.added_tokens.into_iter().map(|token| AddedToken {
            id: token.id + offset,
            ..token
        }));
        Self::new(bpe, pipeline, added_tokens)?.match_after_normalizer(&after_normalizer)
    }

    pub fn from_file(path: &std::path::Path) -> anyhow::Result<Self> {
        loader::from_file(path)
    }

    pub fn decoder(self: &Arc<Self>, specials: Specials) -> TokenizerDecoder {
        TokenizerDecoder {
            tokenizer: self.clone(),
            skip_special: specials == Specials::Skip,
            strip_armed: self.strips_decoder_marker(),
            emitted_any: false,
            pending_utf8: Vec::new(),
            fallback_run: Vec::new(),
        }
    }

    /// `text`'s ids and no other: a special token its release's
    /// post-processor wraps a text in (T5's `</s>`, BERT's `[CLS]` and
    /// `[SEP]`) is the caller's to add, by the roles the model states.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 1);
        self.encode_into(text, &mut ids);
        ids
    }

    pub fn encode_into(&self, text: &str, ids: &mut Vec<u32>) {
        if self.cjk_splits.is_empty() {
            return self.encode_unsplit(text, ids);
        }
        let mut unsplit = Vec::with_capacity(text.len() / 3 + 1);
        self.encode_unsplit(text, &mut unsplit);
        for id in unsplit {
            match self.cjk_splits.get(&id) {
                Some(chars) => ids.extend_from_slice(chars),
                None => ids.push(id),
            }
        }
    }

    fn encode_unsplit(&self, text: &str, ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        self.encode_run(&Marked::control(text), ids);
    }

    /// The ids of `run`'s pieces as one text. An added token is matched
    /// where its whole literal is [`Mark::Control`]; one of whitespace alone,
    /// or stated as text ([`TokenizerSpec::text`]), anywhere. Any other
    /// spelled in [`Mark::Data`] is ordinary text. Where data spells none, these are the joined text's ids.
    pub fn encode_marked(&self, run: &[(Mark, &str)]) -> Vec<u32> {
        let run = Marked::of(run);
        let mut ids = Vec::with_capacity(run.text.len() / 3 + 1);
        self.encode_run(&run, &mut ids);
        ids
    }

    fn encode_run(&self, run: &Marked<'_>, ids: &mut Vec<u32>) {
        self.encode_around(
            self.added_token_matcher.as_ref(),
            run,
            ids,
            |segment, starts, ids| self.encode_text(segment, starts, ids),
        );
    }

    /// `run`'s added tokens as `matcher` finds them, and `rest_of` each
    /// segment between them (and whether it starts `run`).
    fn encode_around(
        &self,
        matcher: Option<&AddedMatcher>,
        run: &Marked<'_>,
        ids: &mut Vec<u32>,
        rest_of: impl Fn(&Marked<'_>, bool, &mut Vec<u32>),
    ) {
        let text = &*run.text;
        let Some(matcher) = matcher else {
            if !text.is_empty() {
                rest_of(run, true, ids);
            }
            return;
        };
        let mut last_end = 0;
        for (token, matched) in matcher.matches(run) {
            let token = &self.added_tokens[token];
            let mut segment_end = matched.start.max(last_end);
            if token.lstrip {
                let segment = &text[last_end..segment_end];
                segment_end = last_end + segment.trim_end_matches(char::is_whitespace).len();
            }
            if segment_end > last_end {
                rest_of(&run.part(last_end..segment_end), last_end == 0, ids);
            }
            ids.push(token.id);
            last_end = last_end.max(matched.end);
            if token.rstrip {
                let rest = &text[last_end..];
                last_end += rest.len() - rest.trim_start_matches(char::is_whitespace).len();
            }
        }
        if last_end < text.len() {
            rest_of(&run.part(last_end..text.len()), last_end == 0, ids);
        }
    }

    #[inline]
    fn encode_piece(&self, piece: &str, ids: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        match &self.pipeline {
            Pipeline::ByteLevelRegex {
                bpe_mode,
                end_of_word_suffix: Some(suffix),
                ..
            } => bpe::bpe_encode_bytes_with_suffix(
                piece.as_bytes(),
                suffix.as_bytes(),
                &self.bpe,
                bpe_mode.prefer_whole_token(),
                None,
                ids,
            ),
            Pipeline::ByteLevelRegex { bpe_mode, .. } => bpe::bpe_encode_bytes(
                piece.as_bytes(),
                &self.bpe,
                bpe_mode.prefer_whole_token(),
                false,
                None,
                ids,
            ),
            Pipeline::CharBpe { unk_token_id, .. } => {
                bpe::bpe_encode_chars(piece, &self.bpe, false, false, *unk_token_id, ids)
            }
            Pipeline::ByteFallbackReplace { unk_token_id, .. } => {
                bpe::bpe_encode_chars(piece, &self.bpe, false, true, *unk_token_id, ids)
            }
            Pipeline::Unigram { scores, .. } => scores.encode(piece, &[], ids),
            Pipeline::WordPiece {
                prefix,
                unk_id,
                max_input_chars,
                ..
            } => wordpiece::wordpiece_encode_word(
                piece,
                &self.bpe,
                prefix,
                *unk_id,
                *max_input_chars,
                ids,
            ),
            Pipeline::RawChar => bpe::bpe_encode_chars(piece, &self.bpe, true, false, None, ids),
        }
    }

    fn encode_text(&self, run: &Marked<'_>, starts_input: bool, ids: &mut Vec<u32>) {
        let text = &*run.text;
        match &self.pipeline {
            Pipeline::ByteLevelRegex {
                nfc,
                collapse_whitespace,
                lowercase,
                splitters,
                ..
            } => {
                let text = if *nfc && is_nfc_quick(text.chars()) != IsNormalized::Yes {
                    Cow::Owned(text.nfc().collect())
                } else {
                    Cow::Borrowed(text)
                };
                let text = if *collapse_whitespace {
                    match collapse_whitespace_to_space(&text) {
                        Cow::Borrowed(_) => text,
                        Cow::Owned(s) => Cow::Owned(s),
                    }
                } else {
                    text
                };
                let text = if *lowercase {
                    Cow::Owned(text.to_lowercase())
                } else {
                    text
                };
                self.split_regex_sequence(&text, splitters, ids);
            }
            Pipeline::CharBpe {
                splitters,
                space_id,
                ..
            } => {
                let words = |text: &str, ids: &mut Vec<u32>| {
                    if splitters.is_empty() {
                        self.encode_piece(text, ids);
                    } else {
                        self.split_regex_sequence(text, splitters, ids);
                    }
                };
                match space_id {
                    Some(space) => {
                        for (i, run) in text.split(' ').enumerate() {
                            if i > 0 {
                                ids.push(*space);
                            }
                            words(run, ids);
                        }
                    }
                    None => words(text, ids),
                }
            }
            Pipeline::WordPiece {
                clean_text,
                handle_chinese_chars,
                strip_accents,
                lowercase,
                ..
            } => {
                let normalized = wordpiece::bert_normalize(
                    text,
                    *clean_text,
                    *handle_chinese_chars,
                    *strip_accents,
                    *lowercase,
                );
                for word in wordpiece::bert_pre_tokenize(&normalized) {
                    self.encode_piece(word, ids);
                }
            }
            Pipeline::ByteFallbackReplace {
                normalizer_from,
                normalizer_to,
                dummy_prefix,
                normalizers,
                split_markers,
                squeeze_spaces,
                ..
            } => {
                let normalized = if normalizers.is_empty() {
                    None
                } else {
                    Some(run.map(|text| normalize::normalize(normalizers, text)))
                };
                let run = normalized.as_ref().unwrap_or(run);
                let squeezed = squeeze_spaces.then(|| run.squeezed());
                let run = squeezed.as_ref().unwrap_or(run);
                if run.text.is_empty() {
                    return;
                }
                let run = run.replace(normalizer_from, normalizer_to);
                let text = &*run.text;
                let encode = |text: &str, ids: &mut Vec<u32>| {
                    if *split_markers {
                        before_each(text, normalizer_to, |piece| self.encode_piece(piece, ids));
                    } else {
                        self.encode_piece(text, ids);
                    }
                };
                let of_run = |run: &Marked<'_>, ids: &mut Vec<u32>| {
                    self.encode_around(
                        self.normalized_token_matcher.as_ref(),
                        run,
                        ids,
                        |segment, _, ids| encode(&segment.text, ids),
                    );
                };
                if *dummy_prefix == DummyPrefix::Input && starts_input {
                    return of_run(&run.after(normalizer_to), ids);
                }
                let prepend = match dummy_prefix {
                    DummyPrefix::None | DummyPrefix::Input => false,
                    DummyPrefix::EverySegment => true,
                    DummyPrefix::EveryUnmarkedSegment => !text.starts_with(normalizer_to.as_str()),
                    DummyPrefix::FirstSegment => {
                        starts_input && !text.starts_with(normalizer_to.as_str())
                    }
                };
                if prepend {
                    let mut prefixed = String::with_capacity(normalizer_to.len() + text.len());
                    prefixed.push_str(normalizer_to);
                    prefixed.push_str(text);
                    encode(&prefixed, ids);
                } else {
                    of_run(&run, ids);
                }
            }
            Pipeline::Unigram {
                scores,
                replacement,
                prepend_always,
                normalizers,
                split,
                ..
            } => {
                // The markers are pieces of the vocabulary too.
                let barred: &[u32] = if run.has_data() { &self.markers } else { &[] };
                let encode = |piece: &str, ids: &mut Vec<u32>| scores.encode(piece, barred, ids);
                let normalized = normalize::normalize(normalizers, text);
                let prefixed = |piece: &str| {
                    let mut out = piece.replace(' ', replacement);
                    if *prepend_always && !out.starts_with(replacement.as_str()) {
                        out.insert_str(0, replacement);
                    }
                    out
                };
                match split {
                    UnigramSplit::Whitespace => {
                        for word in normalized.split_whitespace() {
                            encode(&prefixed(word), ids);
                        }
                    }
                    UnigramSplit::Words => {
                        static WORDS: OnceLock<fancy_regex::Regex> = OnceLock::new();
                        let words = WORDS.get_or_init(|| {
                            fancy_regex::Regex::new(r"\w+|[^\w\s]+").expect("a fixed regex")
                        });
                        for word in words.find_iter(&normalized).flatten() {
                            encode(&prefixed(word.as_str()), ids);
                        }
                    }
                    UnigramSplit::Whole => {
                        if !normalized.is_empty() {
                            encode(&prefixed(&normalized), ids);
                        }
                    }
                    UnigramSplit::Metaspace => {
                        if normalized.is_empty() {
                            return;
                        }
                        before_each(&prefixed(&normalized), replacement, |piece| {
                            encode(piece, ids);
                        });
                    }
                }
            }
            Pipeline::RawChar => self.encode_piece(text, ids),
        }
    }

    fn split_regex_sequence(&self, text: &str, splitters: &[Splitter], ids: &mut Vec<u32>) {
        if let [splitter] = splitters {
            let output_start = ids.len();
            let mut last_end = 0;
            for result in splitter.regex.find_iter(text) {
                let Ok(matched) = result else {
                    ids.truncate(output_start);
                    self.encode_piece(text, ids);
                    return;
                };
                if splitter.keep_gaps && matched.start() > last_end {
                    self.encode_piece(&text[last_end..matched.start()], ids);
                }
                if matched.start() < matched.end() {
                    self.encode_piece(matched.as_str(), ids);
                }
                last_end = matched.end();
            }
            if splitter.keep_gaps && last_end < text.len() {
                self.encode_piece(&text[last_end..], ids);
            }
            return;
        }

        let mut pieces: SmallVec<[&str; 32]> = SmallVec::new();
        pieces.push(text);

        for splitter in splitters {
            let mut next: SmallVec<[&str; 32]> = SmallVec::new();
            for piece in pieces.iter().copied() {
                let mut last_end = 0;
                for result in splitter.regex.find_iter(piece) {
                    let Ok(matched) = result else {
                        self.encode_piece(text, ids);
                        return;
                    };
                    if splitter.keep_gaps && matched.start() > last_end {
                        next.push(&piece[last_end..matched.start()]);
                    }
                    if matched.start() < matched.end() {
                        next.push(matched.as_str());
                    }
                    last_end = matched.end();
                }
                if splitter.keep_gaps && last_end < piece.len() {
                    next.push(&piece[last_end..]);
                }
            }
            pieces = next;
        }

        for piece in pieces {
            self.encode_piece(piece, ids);
        }
    }

    /// The token a [`Pipeline::CharBpe`] spells a space as, if any.
    fn space_id(&self) -> Option<u32> {
        match self.pipeline {
            Pipeline::CharBpe { space_id, .. } => space_id,
            _ => None,
        }
    }

    fn strips_decoder_marker(&self) -> bool {
        matches!(
            self.pipeline,
            Pipeline::ByteFallbackReplace {
                strip_decoder_marker: true,
                ..
            }
        )
    }

    pub fn decode(&self, ids: &[u32], specials: Specials) -> String {
        let skip_special = specials == Specials::Skip;
        match &self.pipeline {
            Pipeline::ByteFallbackReplace {
                normalizer_from,
                normalizer_to,
                strip_decoder_marker,
                ..
            } => {
                let strip_prefix = strip_decoder_marker.then_some(normalizer_from.as_bytes());
                self.decode_byte_fallback(
                    ids,
                    skip_special,
                    normalizer_to.as_bytes(),
                    normalizer_from.as_bytes(),
                    strip_prefix,
                )
            }
            Pipeline::Unigram { replacement, .. } => {
                let mut bytes = Vec::with_capacity(ids.len() * 4);
                for &id in ids {
                    if skip_special && self.special_token_ids.binary_search(&id).is_ok() {
                        continue;
                    }
                    if let Some(raw) = self.piece_bytes(id) {
                        bytes.extend_from_slice(raw);
                    }
                }
                let text = bytes_to_string(bytes);
                let text = text.replace(replacement.as_str(), " ");
                text.strip_prefix(' ').map_or(text.clone(), str::to_string)
            }
            Pipeline::WordPiece {
                prefix, cleanup, ..
            } => {
                let joined = self.decode_space_joined(ids, skip_special);
                let mut sep = String::with_capacity(1 + prefix.len());
                sep.push(' ');
                sep.push_str(prefix);
                let unprefixed = joined.replace(&sep, "");
                if *cleanup {
                    wordpiece::wordpiece_decode_cleanup(unprefixed)
                } else {
                    unprefixed
                }
            }
            Pipeline::CharBpe {
                join_with_space: true,
                ..
            } => self.decode_space_joined(ids, skip_special),
            Pipeline::ByteLevelRegex { .. } | Pipeline::CharBpe { .. } | Pipeline::RawChar => {
                self.decode_raw(ids, skip_special)
            }
        }
    }

    fn decode_space_joined(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        let mut first = true;
        for &id in ids {
            if skip_special && self.special_token_ids.binary_search(&id).is_ok() {
                continue;
            }
            if let Some(raw) = self.bpe.id_to_bytes(id) {
                if !first {
                    bytes.push(b' ');
                }
                first = false;
                bytes.extend_from_slice(raw);
            }
        }
        bytes_to_string(bytes)
    }

    /// The bytes `id` spells: a Unigram's byte-fallback piece its byte,
    /// any other token its text.
    fn piece_bytes(&self, id: u32) -> Option<&[u8]> {
        static BYTES: [u8; 256] = {
            let mut bytes = [0u8; 256];
            let mut b = 0;
            while b < 256 {
                bytes[b] = b as u8;
                b += 1;
            }
            bytes
        };
        if let Pipeline::Unigram { scores, .. } = &self.pipeline
            && let Some(byte) = scores.byte_of(id)
        {
            let at = byte as usize;
            return Some(&BYTES[at..=at]);
        }
        self.bpe.id_to_bytes(id)
    }

    fn decode_raw(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        let space = self.space_id();
        for &id in ids {
            if Some(id) == space {
                bytes.push(b' ');
                continue;
            }
            if skip_special && self.special_token_ids.binary_search(&id).is_ok() {
                continue;
            }
            if let Some(raw) = self.bpe.id_to_bytes(id) {
                bytes.extend_from_slice(raw);
            }
        }
        bytes_to_string(bytes)
    }

    fn decode_byte_fallback(
        &self,
        ids: &[u32],
        skip_special: bool,
        decoder_pattern: &[u8],
        decoder_content: &[u8],
        strip_prefix: Option<&[u8]>,
    ) -> String {
        let mut output = Vec::with_capacity(ids.len() * 4);
        let mut fallback_bytes = Vec::new();

        for &id in ids {
            if skip_special && self.special_token_ids.binary_search(&id).is_ok() {
                continue;
            }
            let Some(raw) = self.bpe.id_to_bytes(id) else {
                continue;
            };
            if let Some(byte) = byte_fallback_value(raw) {
                fallback_bytes.push(byte);
            } else {
                flush_byte_fallback(&mut fallback_bytes, &mut output);
                append_replaced(&mut output, raw, decoder_pattern, decoder_content);
            }
        }
        flush_byte_fallback(&mut fallback_bytes, &mut output);
        if let Some(prefix) = strip_prefix
            && output.starts_with(prefix)
        {
            output.drain(..prefix.len());
        }
        bytes_to_string(output)
    }

    pub fn vocab_size(&self) -> usize {
        self.bpe.vocab_size()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.bpe.bytes_to_id(token.as_bytes())
    }

    pub fn id_to_token(&self, id: u32) -> Option<Vec<u8>> {
        self.bpe.id_to_bytes(id).map(|s| s.to_vec())
    }

    /// The bytes `id` stands for in a text: a SentencePiece piece's space
    /// marker a space and its `<0xNN>` that byte, where
    /// [`Self::id_to_token`] gives the piece as stored. A special token
    /// stands for its literal.
    pub fn id_to_text(&self, id: u32) -> Option<Cow<'_, [u8]>> {
        let raw = self.piece_bytes(id)?;
        let special = self.special_token_ids.binary_search(&id).is_ok();
        Some(match &self.pipeline {
            Pipeline::Unigram { .. } | Pipeline::ByteFallbackReplace { .. } if !special => {
                Cow::Owned(self.pipeline.grammar_token_bytes(Arc::from(raw)).to_vec())
            }
            _ => Cow::Borrowed(raw),
        })
    }

    /// The tokens whose text ([`Self::id_to_text`]) begins with `prefix`.
    pub fn ids_with_prefix(&self, prefix: &[u8]) -> Vec<u32> {
        (0..self.bpe.vocab_size() as u32)
            .filter(|id| {
                self.id_to_text(*id)
                    .is_some_and(|bytes| bytes.starts_with(prefix))
            })
            .collect()
    }

    /// The pre-tokenizer's split regex, when it splits by exactly one.
    pub fn split_regex(&self) -> Option<&str> {
        match &self.pipeline {
            Pipeline::ByteLevelRegex { splitters, .. } if splitters.len() == 1 => {
                Some(splitters[0].regex.as_str())
            }
            _ => None,
        }
    }

    /// The special tokens the vocabulary spells, each with its bytes.
    pub fn special_tokens(&self) -> impl Iterator<Item = (u32, &[u8])> {
        self.special_token_ids
            .iter()
            .filter_map(|&id| self.bpe.id_to_bytes(id).map(|bytes| (id, bytes)))
    }

    pub fn decoded_token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        self.grammar()
            .token_bytes
            .get(token_id as usize)
            .and_then(Option::as_deref)
            .filter(|bytes| !bytes.is_empty())
    }

    pub fn sorted_token_ids(&self) -> &[u32] {
        &self.grammar().sorted_token_ids
    }

    pub fn trie_subtree_end(&self) -> &[usize] {
        &self.grammar().trie_subtree_end
    }

    /// The token text no piece spells encodes to, where the vocabulary has one.
    pub fn unk_id(&self) -> Option<u32> {
        match &self.pipeline {
            Pipeline::CharBpe { unk_token_id, .. }
            | Pipeline::ByteFallbackReplace { unk_token_id, .. } => *unk_token_id,
            Pipeline::Unigram { scores, .. } => Some(scores.unk_id()),
            Pipeline::WordPiece { unk_id, .. } => Some(*unk_id),
            Pipeline::ByteLevelRegex { .. } | Pipeline::RawChar => None,
        }
    }

    pub fn special_token_ids(&self) -> &[u32] {
        &self.special_token_ids
    }

    fn grammar(&self) -> &GrammarVocabulary {
        self.grammar.get_or_init(|| {
            let vocab_size = self.bpe.vocab_size();
            let mut token_bytes = Vec::with_capacity(vocab_size);
            let space = self.space_id();
            for id in 0..vocab_size as u32 {
                let bytes = if Some(id) == space {
                    Some(Arc::from(&b" "[..]))
                } else if self.special_token_ids.binary_search(&id).is_ok() {
                    None
                } else {
                    match &self.pipeline {
                        Pipeline::Unigram { scores, .. } if scores.byte_of(id).is_some() => {
                            scores.byte_of(id).map(|byte| Arc::from([byte]))
                        }
                        _ => self
                            .bpe
                            .id_to_shared_bytes(id)
                            .map(|raw| self.pipeline.grammar_token_bytes(raw)),
                    }
                };
                token_bytes.push(bytes);
            }

            let mut sorted_token_ids = (0..vocab_size as u32)
                .filter(|id| {
                    token_bytes[*id as usize]
                        .as_ref()
                        .is_some_and(|bytes| !bytes.is_empty())
                })
                .collect::<Vec<_>>();
            sorted_token_ids.sort_by(|left, right| {
                token_bytes[*left as usize].cmp(&token_bytes[*right as usize])
            });
            let trie_subtree_end = build_subtree_ranges(&sorted_token_ids, &token_bytes);
            GrammarVocabulary {
                token_bytes,
                sorted_token_ids,
                trie_subtree_end,
            }
        })
    }
}

impl TokenizerDecoder {
    pub fn feed(&mut self, ids: &[u32]) -> String {
        let mut output = Vec::with_capacity(ids.len() * 4);
        match &self.tokenizer.pipeline {
            Pipeline::WordPiece {
                prefix, cleanup, ..
            } => {
                for &id in ids {
                    if self.skip_special
                        && self.tokenizer.special_token_ids.binary_search(&id).is_ok()
                    {
                        continue;
                    }
                    if let Some(raw) = self.tokenizer.bpe.id_to_bytes(id) {
                        if let Some(stripped) = raw.strip_prefix(prefix.as_bytes()) {
                            self.pending_utf8.extend_from_slice(stripped);
                        } else {
                            let attach_no_space = *cleanup
                                && matches!(
                                    raw,
                                    b"." | b"?"
                                        | b"!"
                                        | b","
                                        | b"n't"
                                        | b"'m"
                                        | b"'s"
                                        | b"'ve"
                                        | b"'re"
                                );
                            if self.emitted_any && !attach_no_space {
                                self.pending_utf8.push(b' ');
                            }
                            self.pending_utf8.extend_from_slice(raw);
                        }
                        self.emitted_any = true;
                        drain_utf8(&mut self.pending_utf8, &mut output, false);
                    }
                }
            }
            Pipeline::CharBpe {
                join_with_space: true,
                ..
            } => {
                for &id in ids {
                    if self.skip_special
                        && self.tokenizer.special_token_ids.binary_search(&id).is_ok()
                    {
                        continue;
                    }
                    if let Some(raw) = self.tokenizer.bpe.id_to_bytes(id) {
                        if self.emitted_any {
                            self.pending_utf8.push(b' ');
                        }
                        self.emitted_any = true;
                        self.pending_utf8.extend_from_slice(raw);
                        drain_utf8(&mut self.pending_utf8, &mut output, false);
                    }
                }
            }
            Pipeline::ByteLevelRegex { .. }
            | Pipeline::CharBpe { .. }
            | Pipeline::RawChar
            | Pipeline::Unigram { .. } => {
                let space = self.tokenizer.space_id();
                for &id in ids {
                    if Some(id) == space {
                        self.pending_utf8.push(b' ');
                        drain_utf8(&mut self.pending_utf8, &mut output, false);
                        continue;
                    }
                    if self.skip_special
                        && self.tokenizer.special_token_ids.binary_search(&id).is_ok()
                    {
                        continue;
                    }
                    if let Some(raw) = self.tokenizer.piece_bytes(id) {
                        self.pending_utf8.extend_from_slice(raw);
                        drain_utf8(&mut self.pending_utf8, &mut output, false);
                    }
                }
            }
            Pipeline::ByteFallbackReplace {
                normalizer_from,
                normalizer_to,
                ..
            } => {
                for &id in ids {
                    if self.skip_special
                        && self.tokenizer.special_token_ids.binary_search(&id).is_ok()
                    {
                        continue;
                    }
                    let Some(raw) = self.tokenizer.bpe.id_to_bytes(id) else {
                        continue;
                    };
                    if let Some(byte) = byte_fallback_value(raw) {
                        self.fallback_run.push(byte);
                    } else {
                        flush_byte_fallback(&mut self.fallback_run, &mut output);
                        append_replaced(
                            &mut output,
                            raw,
                            normalizer_to.as_bytes(),
                            normalizer_from.as_bytes(),
                        );
                    }
                }
            }
        }
        self.apply_stream_strip(&mut output);
        bytes_to_string(output)
    }

    fn apply_stream_strip(&mut self, output: &mut Vec<u8>) {
        if !self.strip_armed || output.is_empty() {
            return;
        }
        self.strip_armed = false;
        if let Pipeline::ByteFallbackReplace {
            normalizer_from, ..
        } = &self.tokenizer.pipeline
            && output.starts_with(normalizer_from.as_bytes())
        {
            output.drain(..normalizer_from.len());
        }
    }

    pub fn finish(&mut self) -> String {
        let mut output = Vec::new();
        match &self.tokenizer.pipeline {
            Pipeline::ByteLevelRegex { .. }
            | Pipeline::CharBpe { .. }
            | Pipeline::WordPiece { .. }
            | Pipeline::RawChar
            | Pipeline::Unigram { .. } => {
                drain_utf8(&mut self.pending_utf8, &mut output, true);
            }
            Pipeline::ByteFallbackReplace { .. } => {
                flush_byte_fallback(&mut self.fallback_run, &mut output);
            }
        }
        bytes_to_string(output)
    }

    pub fn reset(&mut self) {
        self.pending_utf8.clear();
        self.fallback_run.clear();
        self.strip_armed = self.tokenizer.strips_decoder_marker();
        self.emitted_any = false;
    }
}

impl std::str::FromStr for Tokenizer {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        loader::huggingface::from_slice(s.as_bytes())
    }
}

fn build_subtree_ranges(sorted_ids: &[u32], vocab: &[Option<Arc<[u8]>>]) -> Vec<usize> {
    let n = sorted_ids.len();
    let mut ranges = vec![n; n];
    let mut stack: Vec<(usize, &[u8])> = Vec::new();

    for (i, &token_id) in sorted_ids.iter().enumerate() {
        let bytes = vocab[token_id as usize]
            .as_deref()
            .expect("sorted token IDs have grammar bytes");
        while let Some(&(idx, prefix)) = stack.last() {
            if bytes.starts_with(prefix) {
                break;
            }
            ranges[idx] = i;
            stack.pop();
        }
        stack.push((i, bytes));
    }

    while let Some((idx, _)) = stack.pop() {
        ranges[idx] = n;
    }

    ranges
}

fn replace_bytes(haystack: &[u8], needle: &[u8], replacement: &[u8]) -> Vec<u8> {
    let mut result = Vec::with_capacity(haystack.len());
    append_replaced(&mut result, haystack, needle, replacement);
    result
}

fn append_replaced(output: &mut Vec<u8>, haystack: &[u8], needle: &[u8], replacement: &[u8]) {
    if needle.is_empty() {
        output.extend_from_slice(haystack);
        return;
    }

    let finder = memchr::memmem::Finder::new(needle);
    let mut start = 0;
    for pos in finder.find_iter(haystack) {
        output.extend_from_slice(&haystack[start..pos]);
        output.extend_from_slice(replacement);
        start = pos + needle.len();
    }
    output.extend_from_slice(&haystack[start..]);
}

fn byte_fallback_value(token: &[u8]) -> Option<u8> {
    if token.len() != 6 || !token.starts_with(b"<0x") || token[5] != b'>' {
        return None;
    }
    let hex = std::str::from_utf8(&token[3..5]).ok()?;
    u8::from_str_radix(hex, 16).ok()
}

fn flush_byte_fallback(bytes: &mut Vec<u8>, output: &mut Vec<u8>) {
    if bytes.is_empty() {
        return;
    }
    if std::str::from_utf8(bytes).is_ok() {
        output.extend_from_slice(bytes);
    } else {
        for _ in 0..bytes.len() {
            output.extend_from_slice("\u{FFFD}".as_bytes());
        }
    }
    bytes.clear();
}

fn bytes_to_string(bytes: Vec<u8>) -> String {
    String::from_utf8(bytes).unwrap_or_else(|error| {
        let bytes = error.into_bytes();
        String::from_utf8_lossy(&bytes).into_owned()
    })
}

fn drain_utf8(pending: &mut Vec<u8>, output: &mut Vec<u8>, finish: bool) {
    let mut consumed = 0;
    while consumed < pending.len() {
        match std::str::from_utf8(&pending[consumed..]) {
            Ok(_) => {
                output.extend_from_slice(&pending[consumed..]);
                consumed = pending.len();
            }
            Err(error) => {
                let valid_end = consumed + error.valid_up_to();
                output.extend_from_slice(&pending[consumed..valid_end]);
                consumed = valid_end;
                match error.error_len() {
                    Some(error_len) => {
                        output.extend_from_slice("\u{FFFD}".as_bytes());
                        consumed += error_len;
                    }
                    None => break,
                }
            }
        }
    }

    if consumed > 0 {
        pending.drain(..consumed);
    }
    if finish && !pending.is_empty() {
        output.extend_from_slice(String::from_utf8_lossy(pending).as_bytes());
        pending.clear();
    }
}

/// `text` cut before each `marker` (`MergedWithNext`), each piece given to
/// `take`.
fn before_each(text: &str, marker: &str, mut take: impl FnMut(&str)) {
    let mut start = 0;
    for (at, _) in text.match_indices(marker) {
        if at > start {
            take(&text[start..at]);
            start = at;
        }
    }
    take(&text[start..]);
}
