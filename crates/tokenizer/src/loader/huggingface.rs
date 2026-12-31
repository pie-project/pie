use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use crate::bpe::BpeTable;
use crate::{AddedToken, BpeMode, DummyPrefix, Pipeline, Splitter, Tokenizer};

#[derive(Deserialize)]
struct HfTokenizerJson {
    model: HfModel,
    #[serde(default)]
    normalizer: Option<serde_json::Value>,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
    #[serde(default)]
    decoder: Option<serde_json::Value>,
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HfModel {
    #[serde(default, rename = "type")]
    model_type: Option<String>,
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<serde_json::Value>,
    #[serde(default)]
    dropout: Option<f64>,
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    continuing_subword_prefix: Option<String>,
    #[serde(default)]
    end_of_word_suffix: Option<String>,
    #[serde(default)]
    fuse_unk: bool,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    ignore_merges: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
}

struct CompiledProfile {
    pipeline: Pipeline,
    raw_byte_keys: bool,
    normalizes_text: bool,
}

pub fn from_file(path: &Path) -> Result<Tokenizer> {
    let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    from_slice(&data)
}

pub fn from_slice(json: &[u8]) -> Result<Tokenizer> {
    let probe: serde_json::Value =
        serde_json::from_slice(json).context("parsing tokenizer JSON")?;
    let model = probe.get("model");
    // A model that names no type is a Unigram when its vocabulary is a list
    // of `[piece, score]` pairs (as older T5 files write it).
    let untyped_unigram = model.is_some_and(|m| {
        m.get("type").is_none() && m.get("vocab").is_some_and(serde_json::Value::is_array)
    });
    if untyped_unigram {
        return unigram_from_value(&probe);
    }
    match model
        .and_then(|m| m.get("type"))
        .and_then(serde_json::Value::as_str)
    {
        Some("Unigram") => return unigram_from_value(&probe),
        Some("WordPiece") => return wordpiece_from_value(&probe),
        _ => {}
    }
    let hf: HfTokenizerJson = serde_json::from_slice(json).context("parsing tokenizer JSON")?;
    from_hf(hf)
}

fn wordpiece_from_value(root: &serde_json::Value) -> Result<Tokenizer> {
    let model = root
        .get("model")
        .context("tokenizer JSON states no model")?;
    let vocab_obj = model
        .get("vocab")
        .and_then(serde_json::Value::as_object)
        .context("WordPiece model requires a `vocab` object")?;
    let mut vocab: HashMap<String, u32> = HashMap::with_capacity(vocab_obj.len());
    for (piece, id_val) in vocab_obj {
        let id = id_val
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .with_context(|| format!("invalid WordPiece vocab id for {piece:?}"))?;
        vocab.insert(piece.clone(), id);
    }
    let unk_token = model
        .get("unk_token")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("[UNK]");
    let unk_id = vocab
        .get(unk_token)
        .copied()
        .with_context(|| format!("WordPiece unk_token {unk_token:?} missing from vocab"))?;
    let prefix = model
        .get("continuing_subword_prefix")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("##")
        .to_string();
    let max_input_chars = model
        .get("max_input_chars_per_word")
        .and_then(serde_json::Value::as_u64)
        .map_or(100, |v| v as usize);

    let (clean_text, handle_chinese_chars, strip_accents, lowercase) = match root.get("normalizer")
    {
        Some(n) if node_type(n) == "BertNormalizer" => {
            let clean = n
                .get("clean_text")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true);
            let chinese = n
                .get("handle_chinese_chars")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true);
            let lower = n
                .get("lowercase")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true);
            let strip = n
                .get("strip_accents")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(lower);
            (clean, chinese, strip, lower)
        }
        None => (false, false, false, false),
        Some(v) if v.is_null() => (false, false, false, false),
        Some(v) => bail!("unsupported WordPiece normalizer: {}", node_type(v)),
    };

    let cleanup = root
        .get("decoder")
        .and_then(|d| d.get("cleanup"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);

    let mut bpe = BpeTable::from_vocab_and_merges(&vocab, &[], false)?;
    let added_tokens = added_tokens_of(root)?;
    for token in &added_tokens {
        bpe.insert_added(token.content.as_bytes().to_vec(), token.id)?;
    }

    Tokenizer::new(
        bpe,
        Pipeline::WordPiece {
            prefix,
            unk_id,
            max_input_chars,
            clean_text,
            handle_chinese_chars,
            strip_accents,
            lowercase,
            cleanup,
        },
        added_tokens,
    )
}

fn unigram_from_value(root: &serde_json::Value) -> Result<Tokenizer> {
    use std::collections::HashMap;

    let model = root
        .get("model")
        .context("tokenizer JSON states no model")?;
    let byte_fallback = model
        .get("byte_fallback")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let unk_id = model
        .get("unk_id")
        .and_then(serde_json::Value::as_u64)
        .context("a Unigram states `unk_id`; without one it cannot spell every string")?;
    let unk_id = u32::try_from(unk_id).context("`unk_id` is outside the u32 range")?;

    let entries = model
        .get("vocab")
        .and_then(serde_json::Value::as_array)
        .context("a Unigram's `vocab` is an array of `[piece, score]`")?;
    let mut pieces: Vec<(String, f64)> = Vec::with_capacity(entries.len());
    let mut vocab: HashMap<String, u32> = HashMap::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let pair = entry
            .as_array()
            .filter(|pair| pair.len() == 2)
            .with_context(|| format!("vocab entry {index} is not a `[piece, score]` pair"))?;
        let piece = pair[0]
            .as_str()
            .with_context(|| format!("vocab entry {index}'s piece is not a string"))?;
        let score = pair[1]
            .as_f64()
            .with_context(|| format!("vocab entry {index}'s score is not a number"))?;
        let id = u32::try_from(index).context("Unigram vocabulary is too large")?;
        pieces.push((piece.to_string(), score));
        vocab.entry(piece.to_string()).or_insert(id);
    }

    let (replacement, prepend_always, split) = unigram_metaspace(root)?;
    let normalizers = crate::normalize::steps_of(root.get("normalizer"))?;
    let scores = crate::unigram::UnigramScores::new(&pieces, unk_id, byte_fallback)?;

    let bpe = BpeTable::from_vocab_and_merges(&vocab, &[], false)?;
    let added_tokens = added_tokens_of(root)?;
    Tokenizer::new(
        bpe,
        Pipeline::Unigram {
            scores,
            replacement,
            prepend_always,
            normalizers,
            split,
        },
        added_tokens,
    )
}

/// A Unigram's `Metaspace` pre-tokenizer, alone or after a
/// `WhitespaceSplit`: its replacement, whether it prefixes every piece with
/// one (`prepend_scheme` `always`, not `never`), and how it cuts the text.
fn unigram_metaspace(root: &serde_json::Value) -> Result<(String, bool, crate::UnigramSplit)> {
    let pre = root
        .get("pre_tokenizer")
        .context("a Unigram tokenizer states a Metaspace pre-tokenizer")?;
    let mut whitespace_split = false;
    let mut words = false;
    let meta = if node_type(pre) == "Metaspace" {
        pre
    } else if node_type(pre) == "Sequence" {
        let nodes = sequence_children(pre, "pretokenizers")?;
        ensure!(
            nodes.len() == 2
                && matches!(node_type(nodes[0]), "WhitespaceSplit" | "Whitespace")
                && node_type(nodes[1]) == "Metaspace",
            "unsupported Unigram pre-tokenizer Sequence"
        );
        whitespace_split = true;
        words = node_type(nodes[0]) == "Whitespace";
        nodes[1]
    } else {
        bail!(
            "unsupported Unigram pre-tokenizer: {}",
            pre.get("type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("(none)")
        );
    };
    // As `tokenizers` reads it: `always` unless stated otherwise, a legacy
    // `add_prefix_space = false` meaning `never`.
    let scheme = meta
        .get("prepend_scheme")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("always");
    let scheme = match meta
        .get("add_prefix_space")
        .and_then(serde_json::Value::as_bool)
    {
        Some(false) => "never",
        _ => scheme,
    };
    let prepend_always = match scheme {
        "always" => true,
        "never" => false,
        other => bail!(
            "a Unigram's Metaspace `prepend_scheme = {other:?}` is unsupported (only \
             `always` and `never`)"
        ),
    };
    let split = meta
        .get("split")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let split = if words {
        crate::UnigramSplit::Words
    } else if whitespace_split {
        crate::UnigramSplit::Whitespace
    } else if split {
        crate::UnigramSplit::Metaspace
    } else {
        crate::UnigramSplit::Whole
    };
    let replacement = meta
        .get("replacement")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("\u{2581}")
        .to_string();
    Ok((replacement, prepend_always, split))
}

fn added_tokens_of(root: &serde_json::Value) -> Result<Vec<AddedToken>> {
    let Some(list) = root
        .get("added_tokens")
        .and_then(serde_json::Value::as_array)
    else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for entry in list {
        let hf: HfAddedToken =
            serde_json::from_value(entry.clone()).context("parsing an added token")?;
        out.push(AddedToken {
            id: hf.id,
            content: hf.content,
            special: hf.special,
            lstrip: hf.lstrip,
            rstrip: hf.rstrip,
            text: false,
        });
    }
    Ok(out)
}

fn from_hf(hf: HfTokenizerJson) -> Result<Tokenizer> {
    validate_model_basics(&hf.model)?;
    let profile = compile_profile(&hf)?;

    let merge_pairs = hf
        .model
        .merges
        .iter()
        .map(parse_merge_entry)
        .collect::<Result<Vec<_>>>()?;
    let mut bpe =
        BpeTable::from_vocab_and_merges(&hf.model.vocab, &merge_pairs, profile.raw_byte_keys)?;
    match &profile.pipeline {
        Pipeline::ByteFallbackReplace { unk_token_id, .. } => {
            ensure!(
                bpe.has_complete_byte_fallback()
                    || (!bpe.has_any_high_byte_fallback() && unk_token_id.is_some()),
                "byte-fallback profile requires all 256 <0xNN> tokens"
            );
        }
        Pipeline::ByteLevelRegex { .. } => {
            ensure!(
                bpe.has_all_byte_atoms(),
                "byte-level profile requires all 256 byte atoms"
            );
        }
        Pipeline::CharBpe { .. }
        | Pipeline::WordPiece { .. }
        | Pipeline::Unigram { .. }
        | Pipeline::RawChar => {}
    }

    // A token stated `normalized` is matched in what the normalizer makes of
    // the text, which tells where it may make the token's own characters: a
    // `Replace` of spaces by a marker, over tokens that are runs of markers.
    // Elsewhere the match is the same either way.
    let after_normalizer: Vec<u32> = match &profile.pipeline {
        Pipeline::ByteFallbackReplace {
            normalizer_to,
            dummy_prefix: DummyPrefix::None,
            ..
        } if hf.normalizer.as_ref().is_some_and(|n| !n.is_null()) => {
            let normalized = || hf.added_tokens.iter().filter(|token| token.normalized);
            if normalized().any(|token| token.content.contains(normalizer_to.as_str())) {
                normalized().map(|token| token.id).collect()
            } else {
                Vec::new()
            }
        }
        _ => Vec::new(),
    };

    let mut hf_added_tokens = hf.added_tokens;
    hf_added_tokens.sort_by_key(|token| token.id);
    let mut added_tokens = Vec::with_capacity(hf_added_tokens.len());
    let mut added_ids = HashSet::with_capacity(hf_added_tokens.len());
    let mut added_contents = HashSet::with_capacity(hf_added_tokens.len());
    for token in hf_added_tokens {
        ensure!(
            !token.content.is_empty(),
            "added-token content cannot be empty"
        );
        ensure!(
            added_ids.insert(token.id),
            "duplicate added-token ID {}",
            token.id
        );
        ensure!(
            added_contents.insert(token.content.clone()),
            "duplicate added-token content {:?}",
            token.content
        );
        ensure!(
            !token.single_word,
            "unsupported added-token single_word flag for {:?}",
            token.content
        );
        let invariant_under_normalizer = match &profile.pipeline {
            Pipeline::ByteLevelRegex {
                nfc,
                collapse_whitespace,
                lowercase,
                ..
            } => {
                (!nfc || token.content.is_ascii())
                    && (!collapse_whitespace || !token.content.chars().any(char::is_whitespace))
                    && (!lowercase || token.content.chars().all(|c| !c.is_uppercase()))
            }
            Pipeline::ByteFallbackReplace {
                normalizer_from,
                normalizers,
                ..
            } => {
                !token.content.contains(normalizer_from.as_str())
                    && crate::normalize::normalize(normalizers, &token.content) == token.content
            }
            _ => false,
        };
        ensure!(
            !token.normalized || !profile.normalizes_text || invariant_under_normalizer,
            "normalized added token {:?} is unsupported with an active normalizer",
            token.content
        );
        bpe.insert_added(token.content.as_bytes().to_vec(), token.id)?;
        added_tokens.push(AddedToken {
            id: token.id,
            content: token.content,
            special: token.special,
            lstrip: token.lstrip,
            rstrip: token.rstrip,
            text: false,
        });
    }

    Tokenizer::new(bpe, profile.pipeline, added_tokens)?.match_after_normalizer(&after_normalizer)
}

fn validate_model_basics(model: &HfModel) -> Result<()> {
    let model_type = match model.model_type.as_deref() {
        Some(ty) => ty,
        None if !model.merges.is_empty() => "BPE",
        None => bail!("missing model type"),
    };
    ensure!(model_type == "BPE", "unsupported model type: {model_type}");
    ensure!(!model.vocab.is_empty(), "BPE vocabulary is empty");
    ensure!(model.dropout.is_none(), "BPE dropout is unsupported");
    ensure!(
        model
            .continuing_subword_prefix
            .as_deref()
            .is_none_or(str::is_empty),
        "continuing_subword_prefix is unsupported"
    );
    Ok(())
}

fn validate_fallback_decoder_head(
    decoders: &[&serde_json::Value],
    normalizer_from: &str,
    normalizer_to: &str,
) -> Result<()> {
    ensure!(
        node_type(decoders[0]) == "Replace",
        "first byte-fallback decoder must be Replace"
    );
    ensure!(
        node_type(decoders[1]) == "ByteFallback",
        "second byte-fallback decoder must be ByteFallback"
    );
    ensure!(
        node_type(decoders[2]) == "Fuse",
        "third byte-fallback decoder must be Fuse"
    );
    let decoder_pattern =
        string_pattern(decoders[0]).context("decoder Replace requires a String pattern")?;
    let decoder_content = decoders[0]
        .get("content")
        .and_then(serde_json::Value::as_str)
        .context("decoder Replace requires content")?;
    ensure!(
        decoder_pattern == normalizer_to && decoder_content == normalizer_from,
        "decoder Replace must reverse the normalizer"
    );
    Ok(())
}

fn validate_sentencepiece_decoder(
    hf: &HfTokenizerJson,
    normalizer_from: &str,
    normalizer_to: &str,
) -> Result<()> {
    let decoder = hf
        .decoder
        .as_ref()
        .context("missing sentencepiece decoder")?;
    let decoders = sequence_children(decoder, "decoders")?;
    ensure!(
        decoders.len() == 4,
        "sentencepiece decoder must contain Replace, ByteFallback, Fuse, Strip"
    );
    validate_fallback_decoder_head(&decoders, normalizer_from, normalizer_to)?;
    let strip = decoders[3];
    ensure!(
        node_type(strip) == "Strip",
        "fourth sentencepiece decoder must be Strip"
    );
    ensure!(
        strip.get("content").and_then(serde_json::Value::as_str) == Some(normalizer_from),
        "decoder Strip must remove the replaced source string"
    );
    ensure!(
        strip.get("start").and_then(serde_json::Value::as_u64) == Some(1)
            && strip.get("stop").and_then(serde_json::Value::as_u64) == Some(0),
        "decoder Strip must remove exactly one leading occurrence"
    );
    Ok(())
}

fn resolve_unk_token_id(model: &HfModel) -> Result<u32> {
    model
        .unk_token
        .as_ref()
        .context("byte-fallback profile requires unk_token")
        .and_then(|token| {
            model
                .vocab
                .get(token)
                .copied()
                .with_context(|| format!("unknown unk_token {token:?}"))
        })
}

fn compile_profile(hf: &HfTokenizerJson) -> Result<CompiledProfile> {
    let Some(pre_tokenizer) = hf.pre_tokenizer.as_ref().filter(|v| !v.is_null()) else {
        if !hf.model.byte_fallback
            && hf
                .normalizer
                .as_ref()
                .is_none_or(|v| v.is_null() || is_empty_sequence(v, "normalizers"))
        {
            return compile_char_bpe_profile(hf);
        }
        return compile_sentencepiece_profile(hf);
    };
    if is_byte_level_sequence(pre_tokenizer) || node_type(pre_tokenizer) == "ByteLevel" {
        compile_byte_level_profile(hf)
    } else if node_type(pre_tokenizer) == "Split" {
        compile_byte_fallback_profile(hf)
    } else if node_type(pre_tokenizer) == "Metaspace" {
        compile_metaspace_profile(hf)
    } else if matches!(node_type(pre_tokenizer), "Whitespace" | "WhitespaceSplit") {
        compile_char_bpe_profile(hf)
    } else {
        bail!(
            "unsupported pre_tokenizer profile: {}",
            node_type(pre_tokenizer)
        )
    }
}

fn compile_sentencepiece_profile(hf: &HfTokenizerJson) -> Result<CompiledProfile> {
    ensure!(
        hf.model.byte_fallback,
        "sentencepiece profile requires byte_fallback=true"
    );
    ensure!(
        hf.model.fuse_unk,
        "sentencepiece profile requires fuse_unk=true"
    );
    ensure!(
        !hf.model.ignore_merges,
        "sentencepiece profile cannot ignore merges"
    );

    let normalizer = hf
        .normalizer
        .as_ref()
        .context("missing Prepend + Replace normalizer")?;
    // A lone Replace is the one-node sequence `[Replace]`.
    let mut normalizers = if node_type(normalizer) == "Replace" {
        vec![normalizer]
    } else {
        sequence_children(normalizer, "normalizers")?
    };
    // What comes before the marker's `[Prepend?, Replace]` is steps of its own.
    let last = normalizers.len().saturating_sub(1);
    let prepends = last > 0 && node_type(normalizers[last - 1]) == "Prepend";
    let mut before_marker = Vec::new();
    for step in normalizers.drain(..last - usize::from(prepends)) {
        before_marker.extend(crate::normalize::steps_of(Some(step))?);
    }

    let (dummy_prefix, replace_node) = if normalizers.len() == 2 {
        ensure!(
            node_type(normalizers[0]) == "Prepend",
            "first sentencepiece normalizer must be Prepend"
        );
        let prepend = normalizers[0]
            .get("prepend")
            .and_then(serde_json::Value::as_str)
            .context("Prepend normalizer requires a prepend string")?;
        ensure!(
            node_type(normalizers[1]) == "Replace",
            "second sentencepiece normalizer must be Replace"
        );
        let to = normalizers[1]
            .get("content")
            .and_then(serde_json::Value::as_str)
            .context("Replace normalizer requires content")?;
        ensure!(prepend == to, "Prepend must inject the Replace marker");
        (DummyPrefix::EverySegment, normalizers[1])
    } else if normalizers.len() == 1 && node_type(normalizers[0]) == "Replace" {
        (DummyPrefix::None, normalizers[0])
    } else {
        bail!("sentencepiece normalizer must end in [Prepend?, Replace]");
    };

    let normalizer_from =
        string_pattern(replace_node).context("Replace normalizer requires a String pattern")?;
    let normalizer_to = replace_node
        .get("content")
        .and_then(serde_json::Value::as_str)
        .context("Replace normalizer requires content")?;
    ensure!(
        normalizer_from == " " && normalizer_from != normalizer_to,
        "sentencepiece Replace normalizer must map a space to a marker"
    );

    let strip_decoder_marker = if dummy_prefix == DummyPrefix::None {
        let decoder = hf
            .decoder
            .as_ref()
            .context("missing sentencepiece decoder")?;
        let decoders = sequence_children(decoder, "decoders")?;
        ensure!(
            decoders.len() == 3,
            "sentencepiece Replace-only decoder must contain Replace, ByteFallback, Fuse"
        );
        validate_fallback_decoder_head(&decoders, normalizer_from, normalizer_to)?;
        false
    } else {
        validate_sentencepiece_decoder(hf, normalizer_from, normalizer_to)?;
        true
    };

    let unk_token_id = resolve_unk_token_id(&hf.model)?;

    Ok(CompiledProfile {
        pipeline: Pipeline::ByteFallbackReplace {
            normalizer_from: normalizer_from.to_string(),
            normalizer_to: normalizer_to.to_string(),
            unk_token_id: Some(unk_token_id),
            dummy_prefix,
            strip_decoder_marker,
            normalizers: before_marker,
            split_markers: false,
            split_cjk: false,
            squeeze_spaces: false,
        },
        raw_byte_keys: false,
        normalizes_text: true,
    })
}

fn compile_metaspace_profile(hf: &HfTokenizerJson) -> Result<CompiledProfile> {
    ensure!(
        hf.model.byte_fallback,
        "metaspace profile requires byte_fallback=true"
    );
    ensure!(
        hf.model.fuse_unk,
        "metaspace profile requires fuse_unk=true"
    );
    ensure!(
        !hf.model.ignore_merges,
        "metaspace profile cannot ignore merges"
    );

    match hf.normalizer.as_ref() {
        None => {}
        Some(value) if value.is_null() => {}
        Some(value) if node_type(value) == "Sequence" => {
            for node in sequence_children(value, "normalizers")? {
                ensure!(
                    matches!(node_type(node), "Precompiled" | "Strip" | "Replace"),
                    "unsupported metaspace normalizer step: {}",
                    node_type(node)
                );
            }
        }
        Some(value) => bail!("unsupported metaspace normalizer: {}", node_type(value)),
    }

    let pre_tokenizer = hf.pre_tokenizer.as_ref().context("missing pre_tokenizer")?;
    let replacement = pre_tokenizer
        .get("replacement")
        .and_then(serde_json::Value::as_str)
        .context("Metaspace requires a replacement string")?;
    ensure!(
        replacement.chars().count() == 1 && replacement != " ",
        "Metaspace replacement must be a single non-space character"
    );
    let prepend_scheme = pre_tokenizer
        .get("prepend_scheme")
        .and_then(serde_json::Value::as_str)
        .context("Metaspace requires prepend_scheme")?;
    let dummy_prefix = match prepend_scheme {
        "first" => DummyPrefix::FirstSegment,
        "always" => DummyPrefix::EveryUnmarkedSegment,
        other => bail!("unsupported Metaspace prepend_scheme: {other}"),
    };
    ensure!(
        pre_tokenizer.get("add_prefix_space").is_none(),
        "legacy Metaspace add_prefix_space is unsupported"
    );

    let decoder = hf.decoder.as_ref().context("missing metaspace decoder")?;
    if node_type(decoder) == "Metaspace" {
        ensure!(
            decoder
                .get("replacement")
                .and_then(serde_json::Value::as_str)
                == Some(replacement),
            "Metaspace decoder replacement must match pre-tokenizer"
        );
    } else {
        validate_sentencepiece_decoder(hf, " ", replacement)?;
    }

    let unk_token_id = resolve_unk_token_id(&hf.model)?;

    Ok(CompiledProfile {
        pipeline: Pipeline::ByteFallbackReplace {
            normalizer_from: " ".to_string(),
            normalizer_to: replacement.to_string(),
            unk_token_id: Some(unk_token_id),
            dummy_prefix,
            strip_decoder_marker: true,
            normalizers: crate::normalize::steps_of(hf.normalizer.as_ref())?,
            split_markers: pre_tokenizer
                .get("split")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true),
            split_cjk: false,
            squeeze_spaces: false,
        },
        raw_byte_keys: false,
        normalizes_text: true,
    })
}

fn compile_byte_level_profile(hf: &HfTokenizerJson) -> Result<CompiledProfile> {
    // Byte fallback spells a piece the vocabulary lacks as its bytes' tokens.
    // A byte-level vocabulary holding the symbol of every byte UTF-8 uses
    // (never 0xC0, 0xC1 or 0xF5 and up) lacks no piece of any text, so there
    // fallback never fires and the flag changes nothing; elsewhere it would,
    // and is refused.
    if hf.model.byte_fallback {
        let missing: Vec<String> = (0..=255u8)
            .filter(|&byte| {
                !matches!(byte, 0xC0 | 0xC1 | 0xF5..)
                    && !hf
                        .model
                        .vocab
                        .contains_key(&crate::bpe::byte_level_symbol(byte).to_string())
            })
            .map(|byte| format!("0x{byte:02X}"))
            .collect();
        ensure!(
            missing.is_empty(),
            "byte-level profile enables byte_fallback, served only where the \
             vocabulary holds the byte-level symbol of every byte UTF-8 uses \
             (fallback then never fires); it lacks {} of them: {}",
            missing.len(),
            missing.join(", ")
        );
    }
    ensure!(
        !hf.model.fuse_unk,
        "byte-level profile cannot enable fuse_unk"
    );
    let end_of_word_suffix = hf
        .model
        .end_of_word_suffix
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let (nfc, collapse_whitespace, lowercase) =
        parse_byte_level_normalizer(hf.normalizer.as_ref())?;

    const GPT2_BYTE_LEVEL_PATTERN: &str =
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
    const PUNCT_CONTIGUOUS_PATTERN: &str = r"[\p{P}!-/:-@\[-\x60{-~]+";
    const PUNCT_ISOLATED_PATTERN: &str = r"[\p{P}!-/:-@\[-\x60{-~]";

    let pre_tokenizer = hf.pre_tokenizer.as_ref().context("missing pre_tokenizer")?;
    let splitters = if node_type(pre_tokenizer) == "ByteLevel" {
        // Standalone ByteLevel pre-tokenizer (GPT-2, Pythia, GPT-NeoX, BART, Phi-2).
        // HF `tokenizers` defaults `use_regex` to `true` with the canonical GPT-2 regex.
        ensure!(
            pre_tokenizer
                .get("use_regex")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true),
            "standalone ByteLevel pre-tokenizer requires use_regex=true"
        );
        ensure!(
            pre_tokenizer
                .get("add_prefix_space")
                .and_then(serde_json::Value::as_bool)
                == Some(false),
            "ByteLevel.add_prefix_space must be false"
        );
        vec![Splitter {
            regex: fancy_regex::Regex::new(GPT2_BYTE_LEVEL_PATTERN)
                .context("compiling GPT-2 ByteLevel regex")?,
            keep_gaps: true,
        }]
    } else {
        let nodes = sequence_children(pre_tokenizer, "pretokenizers")?;
        ensure!(
            nodes.len() >= 2,
            "byte-level profile requires Split + ByteLevel"
        );
        let mut saw_byte_level = false;
        let mut splitters = Vec::with_capacity(nodes.len());
        for node in nodes {
            match node_type(node) {
                "ByteLevel" => {
                    ensure!(!saw_byte_level, "duplicate ByteLevel pre-tokenizer");
                    saw_byte_level = true;
                    ensure!(
                        node.get("add_prefix_space")
                            .and_then(serde_json::Value::as_bool)
                            == Some(false),
                        "ByteLevel.add_prefix_space must be false"
                    );
                    if node
                        .get("use_regex")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(true)
                    {
                        splitters.push(Splitter {
                            regex: fancy_regex::Regex::new(GPT2_BYTE_LEVEL_PATTERN)
                                .context("compiling GPT-2 ByteLevel regex")?,
                            keep_gaps: true,
                        });
                    }
                }
                "Split" => {
                    let behavior = node.get("behavior").and_then(serde_json::Value::as_str);
                    let invert =
                        node.get("invert").and_then(serde_json::Value::as_bool) == Some(true);
                    let keep_gaps = match (behavior, invert) {
                        (Some("Isolated"), false) => true,
                        (Some("Removed"), true) => false,
                        _ => bail!(
                            "unsupported Split profile: behavior={behavior:?} invert={invert}"
                        ),
                    };
                    let pattern =
                        regex_pattern(node).context("Split must contain a Regex pattern")?;
                    splitters.push(Splitter {
                        regex: fancy_regex::Regex::new(&super::oniguruma::as_fancy(pattern))
                            .with_context(|| format!("compiling Split regex: {pattern}"))?,
                        keep_gaps,
                    });
                }
                "Punctuation" => {
                    ensure!(
                        !saw_byte_level,
                        "Punctuation after ByteLevel is unsupported"
                    );
                    let pattern = match node.get("behavior").and_then(serde_json::Value::as_str) {
                        Some("Contiguous") => PUNCT_CONTIGUOUS_PATTERN,
                        Some("Isolated") => PUNCT_ISOLATED_PATTERN,
                        other => bail!("unsupported Punctuation behavior: {other:?}"),
                    };
                    splitters.push(Splitter {
                        regex: fancy_regex::Regex::new(pattern)
                            .context("compiling Punctuation regex")?,
                        keep_gaps: true,
                    });
                }
                "Digits" => {
                    let individual = node
                        .get("individual_digits")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    let pattern = if individual { r"\p{N}" } else { r"\p{N}+" };
                    splitters.push(Splitter {
                        regex: fancy_regex::Regex::new(pattern)
                            .context("compiling Digits regex")?,
                        keep_gaps: true,
                    });
                }
                other => bail!("unsupported pre-tokenizer: {other}"),
            }
        }
        ensure!(saw_byte_level, "missing ByteLevel pre-tokenizer");
        splitters
    };

    let decoder = hf.decoder.as_ref().context("missing byte-level decoder")?;
    // Alone, or the one step of a `Sequence`: the same decoder.
    let decoder = match node_type(decoder) {
        "Sequence" => match sequence_children(decoder, "decoders")?[..] {
            [only] => only,
            ref steps => bail!(
                "byte-level profile requires one ByteLevel decoder, not {} steps",
                steps.len()
            ),
        },
        _ => decoder,
    };
    ensure!(
        node_type(decoder) == "ByteLevel",
        "byte-level profile requires ByteLevel decoder"
    );

    Ok(CompiledProfile {
        pipeline: Pipeline::ByteLevelRegex {
            nfc,
            collapse_whitespace,
            lowercase,
            splitters,
            bpe_mode: if hf.model.ignore_merges {
                BpeMode::PreferWholeToken
            } else {
                BpeMode::Merge
            },
            end_of_word_suffix,
        },
        raw_byte_keys: true,
        normalizes_text: nfc || collapse_whitespace || lowercase,
    })
}

fn parse_byte_level_normalizer(
    normalizer: Option<&serde_json::Value>,
) -> Result<(bool, bool, bool)> {
    match normalizer {
        None => Ok((false, false, false)),
        Some(value) if value.is_null() => Ok((false, false, false)),
        Some(value) if node_type(value) == "NFC" => Ok((true, false, false)),
        Some(value) if is_empty_sequence(value, "normalizers") => Ok((false, false, false)),
        Some(value) if node_type(value) == "Sequence" => {
            let nodes = sequence_children(value, "normalizers")?;
            let mut nfc = false;
            let mut collapse_whitespace = false;
            let mut lowercase = false;
            let mut stage = 0u8;
            for node in nodes {
                match node_type(node) {
                    "NFC" if stage <= 1 && !nfc => {
                        nfc = true;
                        stage = 1;
                    }
                    "Replace"
                        if stage <= 2
                            && !collapse_whitespace
                            && regex_pattern(node) == Some(r"\s+")
                            && node.get("content").and_then(serde_json::Value::as_str)
                                == Some(" ") =>
                    {
                        collapse_whitespace = true;
                        stage = 2;
                    }
                    "Lowercase" if stage <= 3 && !lowercase => {
                        lowercase = true;
                        stage = 3;
                    }
                    other => bail!("unsupported byte-level normalizer step: {other}"),
                }
            }
            Ok((nfc, collapse_whitespace, lowercase))
        }
        Some(value) => bail!("unsupported byte-level normalizer: {}", node_type(value)),
    }
}

fn compile_char_bpe_profile(hf: &HfTokenizerJson) -> Result<CompiledProfile> {
    ensure!(
        !hf.model.byte_fallback,
        "char BPE profile cannot enable byte_fallback"
    );
    ensure!(
        !hf.model.fuse_unk,
        "char BPE profile cannot enable fuse_unk"
    );
    ensure!(
        !hf.model.ignore_merges,
        "char BPE profile cannot ignore merges"
    );
    ensure!(
        hf.model
            .end_of_word_suffix
            .as_deref()
            .is_none_or(str::is_empty),
        "char BPE profile does not support end_of_word_suffix"
    );
    match hf.normalizer.as_ref() {
        None => {}
        Some(value) if value.is_null() => {}
        Some(value) if is_empty_sequence(value, "normalizers") => {}
        Some(value) => bail!("unsupported char BPE normalizer: {}", node_type(value)),
    }

    let splitters = match hf.pre_tokenizer.as_ref().filter(|v| !v.is_null()) {
        None => Vec::new(),
        Some(pre_tokenizer) => {
            let pattern = match node_type(pre_tokenizer) {
                "Whitespace" => r"\w+|[^\w\s]+",
                "WhitespaceSplit" => r"[^\s]+",
                other => bail!("unsupported char BPE pre-tokenizer: {other}"),
            };
            vec![Splitter {
                regex: fancy_regex::Regex::new(pattern)
                    .context("compiling char BPE splitter regex")?,
                keep_gaps: false,
            }]
        }
    };

    let join_with_space = match hf.decoder.as_ref() {
        None => !splitters.is_empty(),
        Some(value) if value.is_null() => !splitters.is_empty(),
        Some(value) => bail!("unsupported char BPE decoder: {}", node_type(value)),
    };

    let unk_token_id = hf
        .model
        .unk_token
        .as_ref()
        .map(|token| {
            hf.model
                .vocab
                .get(token)
                .copied()
                .with_context(|| format!("unknown unk_token {token:?}"))
        })
        .transpose()?;

    Ok(CompiledProfile {
        pipeline: Pipeline::CharBpe {
            splitters,
            unk_token_id,
            join_with_space,
            space_id: None,
        },
        raw_byte_keys: false,
        normalizes_text: false,
    })
}

fn compile_byte_fallback_profile(hf: &HfTokenizerJson) -> Result<CompiledProfile> {
    ensure!(
        hf.model.byte_fallback,
        "byte-fallback profile requires byte_fallback=true"
    );
    ensure!(
        hf.model.fuse_unk,
        "byte-fallback profile requires fuse_unk=true"
    );
    ensure!(
        !hf.model.ignore_merges,
        "byte-fallback profile cannot ignore merges"
    );

    let normalizer = hf
        .normalizer
        .as_ref()
        .context("missing Replace normalizer")?;
    ensure!(
        node_type(normalizer) == "Replace",
        "byte-fallback profile requires Replace normalizer"
    );
    let normalizer_from =
        string_pattern(normalizer).context("Replace normalizer requires a String pattern")?;
    let normalizer_to = normalizer
        .get("content")
        .and_then(serde_json::Value::as_str)
        .context("Replace normalizer requires content")?;
    ensure!(
        !normalizer_from.is_empty() && normalizer_from != normalizer_to,
        "invalid Replace normalizer"
    );

    let pre_tokenizer = hf.pre_tokenizer.as_ref().context("missing pre_tokenizer")?;
    ensure!(
        string_pattern(pre_tokenizer) == Some(normalizer_from),
        "byte-fallback Split pattern must match the normalized source string"
    );
    ensure!(
        pre_tokenizer
            .get("behavior")
            .and_then(serde_json::Value::as_str)
            == Some("MergedWithPrevious"),
        "byte-fallback Split behavior must be MergedWithPrevious"
    );
    ensure!(
        pre_tokenizer
            .get("invert")
            .and_then(serde_json::Value::as_bool)
            == Some(false),
        "byte-fallback Split.invert must be false"
    );

    let decoder = hf
        .decoder
        .as_ref()
        .context("missing byte-fallback decoder")?;
    let decoders = sequence_children(decoder, "decoders")?;
    ensure!(
        decoders.len() == 3,
        "byte-fallback decoder must contain Replace, ByteFallback, Fuse"
    );
    ensure!(
        node_type(decoders[0]) == "Replace",
        "first byte-fallback decoder must be Replace"
    );
    ensure!(
        node_type(decoders[1]) == "ByteFallback",
        "second byte-fallback decoder must be ByteFallback"
    );
    ensure!(
        node_type(decoders[2]) == "Fuse",
        "third byte-fallback decoder must be Fuse"
    );
    let decoder_pattern =
        string_pattern(decoders[0]).context("decoder Replace requires a String pattern")?;
    let decoder_content = decoders[0]
        .get("content")
        .and_then(serde_json::Value::as_str)
        .context("decoder Replace requires content")?;
    ensure!(
        decoder_pattern == normalizer_to && decoder_content == normalizer_from,
        "decoder Replace must reverse the normalizer"
    );

    let unk_token_id = hf
        .model
        .unk_token
        .as_ref()
        .context("byte-fallback profile requires unk_token")
        .and_then(|token| {
            hf.model
                .vocab
                .get(token)
                .copied()
                .with_context(|| format!("unknown unk_token {token:?}"))
        })?;

    Ok(CompiledProfile {
        pipeline: Pipeline::ByteFallbackReplace {
            normalizer_from: normalizer_from.to_string(),
            normalizer_to: normalizer_to.to_string(),
            unk_token_id: Some(unk_token_id),
            dummy_prefix: DummyPrefix::None,
            strip_decoder_marker: false,
            normalizers: Vec::new(),
            split_markers: false,
            split_cjk: false,
            squeeze_spaces: false,
        },
        raw_byte_keys: false,
        normalizes_text: true,
    })
}

fn is_byte_level_sequence(value: &serde_json::Value) -> bool {
    node_type(value) == "Sequence"
        && value
            .get("pretokenizers")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|nodes| nodes.iter().any(|node| node_type(node) == "ByteLevel"))
}

fn is_empty_sequence(value: &serde_json::Value, key: &str) -> bool {
    node_type(value) == "Sequence"
        && value
            .get(key)
            .and_then(serde_json::Value::as_array)
            .is_some_and(Vec::is_empty)
}

fn sequence_children<'a>(
    value: &'a serde_json::Value,
    key: &str,
) -> Result<Vec<&'a serde_json::Value>> {
    ensure!(
        node_type(value) == "Sequence",
        "expected Sequence, got {}",
        node_type(value)
    );
    value
        .get(key)
        .and_then(serde_json::Value::as_array)
        .map(|nodes| nodes.iter().collect())
        .with_context(|| format!("Sequence is missing {key}"))
}

fn node_type(value: &serde_json::Value) -> &str {
    value
        .get("type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
}

fn regex_pattern(value: &serde_json::Value) -> Option<&str> {
    value.get("pattern")?.get("Regex")?.as_str()
}

fn string_pattern(value: &serde_json::Value) -> Option<&str> {
    value.get("pattern")?.get("String")?.as_str()
}

fn parse_merge_entry(value: &serde_json::Value) -> Result<(String, String)> {
    if let Some(legacy) = value.as_str() {
        let (left, right) = legacy
            .split_once(' ')
            .with_context(|| format!("bad merge entry: {legacy:?}"))?;
        Ok((left.to_string(), right.to_string()))
    } else if let Some(tuple) = value.as_array() {
        ensure!(tuple.len() == 2, "bad merge tuple: expected 2 elements");
        let left = tuple[0]
            .as_str()
            .context("merge tuple element is not a string")?;
        let right = tuple[1]
            .as_str()
            .context("merge tuple element is not a string")?;
        Ok((left.to_string(), right.to_string()))
    } else {
        bail!("unexpected merge format: {value}")
    }
}
