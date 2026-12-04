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
    if probe
        .get("model")
        .and_then(|m| m.get("type"))
        .and_then(serde_json::Value::as_str)
        == Some("Unigram")
    {
        return unigram_from_value(&probe);
    }
    let hf: HfTokenizerJson = serde_json::from_slice(json).context("parsing tokenizer JSON")?;
    from_hf(hf)
}

fn unigram_from_value(root: &serde_json::Value) -> Result<Tokenizer> {
    use std::collections::HashMap;

    let model = root
        .get("model")
        .context("tokenizer JSON states no model")?;
    ensure!(
        model
            .get("byte_fallback")
            .and_then(serde_json::Value::as_bool)
            != Some(true),
        "a Unigram with byte fallback is unsupported: a character outside the vocabulary \
         would have to spell as `<0xNN>` pieces, and this reads it as `unk`"
    );
    let unk_id = model
        .get("unk_id")
        .and_then(serde_json::Value::as_u64)
        .context("a Unigram states `unk_id`; without one it cannot spell every string")?;
    let unk_id = u32::try_from(unk_id).context("`unk_id` is outside the u32 range")?;

    let entries = model
        .get("vocab")
        .and_then(serde_json::Value::as_array)
        .context("a Unigram's `vocab` is an array of `[piece, score]`")?;
    let mut pieces: Vec<(String, f32)> = Vec::with_capacity(entries.len());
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
        pieces.push((piece.to_string(), score as f32));
        vocab.entry(piece.to_string()).or_insert(id);
    }

    let replacement = unigram_metaspace(root)?;
    let eos_id = unigram_template_tail(root, &vocab)?;
    let scores = crate::unigram::UnigramScores::new(&pieces, unk_id)?;

    let bpe = BpeTable::from_vocab_and_merges(&vocab, &[], false)?;
    let added_tokens = added_tokens_of(root)?;
    Tokenizer::new(
        bpe,
        Pipeline::Unigram {
            scores,
            replacement,
            prepend_always: true,
            eos_id,
        },
        added_tokens,
    )
}

fn unigram_metaspace(root: &serde_json::Value) -> Result<String> {
    let pre = root
        .get("pre_tokenizer")
        .context("a Unigram tokenizer states a Metaspace pre-tokenizer")?;
    ensure!(
        pre.get("type").and_then(serde_json::Value::as_str) == Some("Metaspace"),
        "unsupported Unigram pre-tokenizer: {}",
        pre.get("type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("(none)")
    );
    let prepend_always = pre
        .get("prepend_scheme")
        .and_then(serde_json::Value::as_str)
        == Some("always")
        || (pre.get("prepend_scheme").is_none()
            && pre
                .get("add_prefix_space")
                .and_then(serde_json::Value::as_bool)
                == Some(true));
    ensure!(
        prepend_always,
        "only `prepend_scheme = \"always\"` (or legacy `add_prefix_space = true`) is served; \
         this states prepend_scheme={:?} add_prefix_space={:?}",
        pre.get("prepend_scheme"),
        pre.get("add_prefix_space")
    );
    Ok(pre
        .get("replacement")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("\u{2581}")
        .to_string())
}

fn unigram_template_tail(
    root: &serde_json::Value,
    vocab: &std::collections::HashMap<String, u32>,
) -> Result<Option<u32>> {
    let Some(post) = root.get("post_processor") else {
        return Ok(None);
    };
    ensure!(
        post.get("type").and_then(serde_json::Value::as_str) == Some("TemplateProcessing"),
        "unsupported post-processor: {:?}",
        post.get("type")
    );
    let single = post
        .get("single")
        .and_then(serde_json::Value::as_array)
        .context("a TemplateProcessing states a `single` template")?;
    ensure!(
        single.len() == 2 && single[0].get("Sequence").is_some(),
        "only a `[sequence, special]` template is served; this states {} piece(s)",
        single.len()
    );
    let name = single[1]
        .get("SpecialToken")
        .and_then(|t| t.get("id"))
        .and_then(serde_json::Value::as_str)
        .context("the template's trailing piece is not a special token")?;
    let id = vocab.get(name).copied().with_context(|| {
        format!("the template appends {name:?}, which the vocabulary has no id for")
    })?;
    Ok(Some(id))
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
    if matches!(&profile.pipeline, Pipeline::ByteFallbackReplace { .. }) {
        ensure!(
            bpe.has_complete_byte_fallback(),
            "byte-fallback profile requires all 256 <0xNN> tokens"
        );
    } else {
        ensure!(
            bpe.has_all_byte_atoms(),
            "byte-level profile requires all 256 byte atoms"
        );
    }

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
            Pipeline::ByteLevelRegex { nfc: true, .. } => token.content.is_ascii(),
            Pipeline::ByteFallbackReplace {
                normalizer_from, ..
            } => !token.content.contains(normalizer_from.as_str()),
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
        });
    }

    Tokenizer::new(bpe, profile.pipeline, added_tokens)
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
    ensure!(
        model
            .end_of_word_suffix
            .as_deref()
            .is_none_or(str::is_empty),
        "end_of_word_suffix is unsupported"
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
    let Some(pre_tokenizer) = hf.pre_tokenizer.as_ref() else {
        return compile_sentencepiece_profile(hf);
    };
    if is_byte_level_sequence(pre_tokenizer) || node_type(pre_tokenizer) == "ByteLevel" {
        compile_byte_level_profile(hf)
    } else if node_type(pre_tokenizer) == "Split" {
        compile_byte_fallback_profile(hf)
    } else if node_type(pre_tokenizer) == "Metaspace" {
        compile_metaspace_profile(hf)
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
    let normalizers = sequence_children(normalizer, "normalizers")?;
    ensure!(
        normalizers.len() == 2,
        "sentencepiece normalizer must be Prepend + Replace"
    );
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
    let normalizer_from =
        string_pattern(normalizers[1]).context("Replace normalizer requires a String pattern")?;
    let normalizer_to = normalizers[1]
        .get("content")
        .and_then(serde_json::Value::as_str)
        .context("Replace normalizer requires content")?;
    ensure!(
        normalizer_from == " " && normalizer_from != normalizer_to,
        "sentencepiece Replace normalizer must map a space to a marker"
    );
    ensure!(
        prepend == normalizer_to,
        "Prepend must inject the Replace marker"
    );

    validate_sentencepiece_decoder(hf, normalizer_from, normalizer_to)?;

    let unk_token_id = resolve_unk_token_id(&hf.model)?;

    Ok(CompiledProfile {
        pipeline: Pipeline::ByteFallbackReplace {
            normalizer_from: normalizer_from.to_string(),
            normalizer_to: normalizer_to.to_string(),
            unk_token_id: Some(unk_token_id),
            dummy_prefix: DummyPrefix::EverySegment,
            strip_decoder_marker: true,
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
    ensure!(
        prepend_scheme == "first",
        "unsupported Metaspace prepend_scheme: {prepend_scheme}"
    );
    ensure!(
        pre_tokenizer
            .get("split")
            .and_then(serde_json::Value::as_bool)
            == Some(false),
        "Metaspace.split must be false"
    );
    ensure!(
        pre_tokenizer.get("add_prefix_space").is_none(),
        "legacy Metaspace add_prefix_space is unsupported"
    );

    validate_sentencepiece_decoder(hf, " ", replacement)?;

    let unk_token_id = resolve_unk_token_id(&hf.model)?;

    Ok(CompiledProfile {
        pipeline: Pipeline::ByteFallbackReplace {
            normalizer_from: " ".to_string(),
            normalizer_to: replacement.to_string(),
            unk_token_id: Some(unk_token_id),
            dummy_prefix: DummyPrefix::FirstSegment,
            strip_decoder_marker: true,
        },
        raw_byte_keys: false,
        normalizes_text: true,
    })
}

fn compile_byte_level_profile(hf: &HfTokenizerJson) -> Result<CompiledProfile> {
    ensure!(
        !hf.model.byte_fallback,
        "byte-level profile cannot enable byte_fallback"
    );
    ensure!(
        !hf.model.fuse_unk,
        "byte-level profile cannot enable fuse_unk"
    );
    ensure!(
        hf.model.unk_token.is_none(),
        "byte-level profile cannot define unk_token"
    );

    let nfc = match hf.normalizer.as_ref() {
        None => false,
        Some(value) if value.is_null() => false,
        Some(value) if node_type(value) == "NFC" => true,
        Some(value) if is_empty_sequence(value, "normalizers") => false,
        Some(value) => bail!("unsupported byte-level normalizer: {}", node_type(value)),
    };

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
        const GPT2_BYTE_LEVEL_PATTERN: &str =
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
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
        let byte_level = nodes
            .last()
            .context("missing final ByteLevel pre-tokenizer")?;
        ensure!(
            node_type(byte_level) == "ByteLevel",
            "ByteLevel must be the final pre-tokenizer"
        );
        ensure!(
            byte_level
                .get("use_regex")
                .and_then(serde_json::Value::as_bool)
                == Some(false),
            "ByteLevel.use_regex must be false"
        );
        ensure!(
            byte_level
                .get("add_prefix_space")
                .and_then(serde_json::Value::as_bool)
                == Some(false),
            "ByteLevel.add_prefix_space must be false"
        );

        let mut splitters = Vec::with_capacity(nodes.len() - 1);
        for node in &nodes[..nodes.len() - 1] {
            ensure!(
                node_type(node) == "Split",
                "unsupported pre-tokenizer: {}",
                node_type(node)
            );
            let behavior = node.get("behavior").and_then(serde_json::Value::as_str);
            let invert = node.get("invert").and_then(serde_json::Value::as_bool) == Some(true);
            let keep_gaps = match (behavior, invert) {
                (Some("Isolated"), false) => true,
                (Some("Removed"), true) => false,
                _ => bail!("unsupported Split profile: behavior={behavior:?} invert={invert}"),
            };
            let pattern = regex_pattern(node).context("Split must contain a Regex pattern")?;
            splitters.push(Splitter {
                regex: fancy_regex::Regex::new(pattern)
                    .with_context(|| format!("compiling Split regex: {pattern}"))?,
                keep_gaps,
            });
        }
        splitters
    };

    let decoder = hf.decoder.as_ref().context("missing byte-level decoder")?;
    ensure!(
        node_type(decoder) == "ByteLevel",
        "byte-level profile requires ByteLevel decoder"
    );

    Ok(CompiledProfile {
        pipeline: Pipeline::ByteLevelRegex {
            nfc,
            splitters,
            bpe_mode: if hf.model.ignore_merges {
                BpeMode::PreferWholeToken
            } else {
                BpeMode::Merge
            },
        },
        raw_byte_keys: true,
        normalizes_text: nfc,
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
        "Gemma Split pattern must match the normalized source string"
    );
    ensure!(
        pre_tokenizer
            .get("behavior")
            .and_then(serde_json::Value::as_str)
            == Some("MergedWithPrevious"),
        "Gemma Split behavior must be MergedWithPrevious"
    );
    ensure!(
        pre_tokenizer
            .get("invert")
            .and_then(serde_json::Value::as_bool)
            == Some(false),
        "Gemma Split.invert must be false"
    );

    let decoder = hf
        .decoder
        .as_ref()
        .context("missing byte-fallback decoder")?;
    let decoders = sequence_children(decoder, "decoders")?;
    ensure!(
        decoders.len() == 3,
        "Gemma decoder must contain Replace, ByteFallback, Fuse"
    );
    ensure!(
        node_type(decoders[0]) == "Replace",
        "first Gemma decoder must be Replace"
    );
    ensure!(
        node_type(decoders[1]) == "ByteFallback",
        "second Gemma decoder must be ByteFallback"
    );
    ensure!(
        node_type(decoders[2]) == "Fuse",
        "third Gemma decoder must be Fuse"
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
            .and_then(|nodes| nodes.last())
            .is_some_and(|node| node_type(node) == "ByteLevel")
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
