//! Mistral's Tekken file (`tekken.json`): byte-level BPE ranks as tiktoken
//! reads them, the split regex, and the special tokens. Special `r` is id
//! `r`; rank `r` is id `r` plus the special count, the ranks cut to the
//! file's vocabulary size less its specials.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use serde::Deserialize;

use crate::bpe::BpeTable;
use crate::{BpeMode, Pipeline, Splitter, Tokenizer};

#[derive(Deserialize)]
struct File {
    config: Config,
    vocab: Vec<Rank>,
    special_tokens: Option<Vec<Special>>,
}

#[derive(Deserialize)]
struct Config {
    pattern: String,
    default_vocab_size: u32,
    default_num_special_tokens: u32,
    version: Option<String>,
}

/// The specials of a file that states none, by id: one of version 7 or
/// older, as mistral-common reads it (`DEPRECATED_SPECIAL_TOKENS`).
const UNSTATED: [&str; 20] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "<pad>",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[PREFIX]",
    "[MIDDLE]",
    "[SUFFIX]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[TOOL_CONTENT]",
];

/// Whether a file of `version` (`v7`) may leave its specials unstated.
fn may_state_none(version: Option<&str>) -> bool {
    version
        .and_then(|version| version.strip_prefix('v')?.parse::<u32>().ok())
        .is_some_and(|version| version <= 7)
}

#[derive(Deserialize)]
struct Rank {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize)]
struct Special {
    rank: u32,
    token_str: String,
}

pub(crate) fn is_tekken_path(path: &Path) -> bool {
    path.file_name().and_then(|name| name.to_str()) == Some("tekken.json")
}

pub fn from_file(path: &Path) -> Result<Tokenizer> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    from_slice(&bytes).with_context(|| format!("reading {}", path.display()))
}

/// The tokenizer a Tekken file states: its split, whole tokens matched
/// before merging, and every special a control token, skipped in decoding
/// unless kept. Specials the file leaves unnamed are `<SPECIAL_n>`; a file
/// of version 7 or older that states none has [`UNSTATED`].
pub fn from_slice(json: &[u8]) -> Result<Tokenizer> {
    let file: File = serde_json::from_slice(json).context("parsing a tekken.json")?;
    let config = &file.config;
    let specials = config.default_num_special_tokens;
    let ranks = config
        .default_vocab_size
        .checked_sub(specials)
        .with_context(|| {
            format!(
                "a tekken.json's vocabulary size {} is below its {specials} specials",
                config.default_vocab_size
            )
        })?;
    ensure!(
        file.vocab.len() >= ranks as usize,
        "a tekken.json states a {}-token vocabulary of {specials} specials and {ranks} ranks, \
         and holds {} ranks",
        config.default_vocab_size,
        file.vocab.len()
    );

    let mut map = HashMap::with_capacity(ranks as usize);
    for (index, entry) in file.vocab.iter().take(ranks as usize).enumerate() {
        ensure!(
            entry.rank as usize == index,
            "a tekken.json's rank {} sits at position {index}",
            entry.rank
        );
        let bytes = BASE64_STANDARD
            .decode(&entry.token_bytes)
            .with_context(|| format!("a tekken.json's rank {index}: invalid base64"))?;
        ensure!(
            index >= 256 || bytes == [index as u8],
            "a tekken.json's rank {index} is not byte {index}"
        );
        map.insert(entry.rank, bytes);
    }
    let bpe = BpeTable::from_decoder_map(map)?;
    ensure!(
        bpe.has_unique_token_bytes(),
        "a tekken.json's ranks repeat token bytes"
    );

    let stated = match file.special_tokens {
        Some(stated) => stated,
        None if may_state_none(config.version.as_deref()) => (0..)
            .zip(UNSTATED)
            .map(|(rank, token)| Special {
                rank,
                token_str: token.into(),
            })
            .collect(),
        None => bail!("a tekken.json past version 7 states no special_tokens"),
    };
    ensure!(
        stated.len() <= specials as usize,
        "a tekken.json states {} special tokens and reserves {specials}",
        stated.len()
    );
    let mut named = BTreeMap::new();
    for id in 0..specials {
        let token = match stated.get(id as usize) {
            Some(special) => {
                ensure!(
                    special.rank == id,
                    "a tekken.json's special {:?} has rank {} at position {id}",
                    special.token_str,
                    special.rank
                );
                special.token_str.clone()
            }
            None => format!("<SPECIAL_{id}>"),
        };
        if named.insert(token.clone(), id).is_some() {
            bail!("a tekken.json names the special {token:?} twice");
        }
    }

    let regex = fancy_regex::Regex::new(&config.pattern)
        .with_context(|| format!("compiling a tekken.json's pattern {:?}", config.pattern))?;
    let pipeline = Pipeline::ByteLevelRegex {
        nfc: false,
        collapse_whitespace: false,
        lowercase: false,
        splitters: vec![Splitter {
            regex,
            keep_gaps: true,
        }],
        bpe_mode: BpeMode::PreferWholeToken,
        end_of_word_suffix: None,
    };
    Tokenizer::new(bpe, pipeline, Vec::new())?.offset_by(specials, &named)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::spec::{Kind, Source, TokenizerSpec};
    use crate::{Mark, Specials};

    const PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    fn spec(vocab: u32) -> TokenizerSpec {
        TokenizerSpec {
            kind: Kind::ByteBpe {
                split: Some(PATTERN.into()),
                prefer_whole_token: true,
                nfc: false,
                collapse_whitespace: false,
                lowercase: false,
                end_of_word: None,
            },
            vocab,
            specials: BTreeMap::from([("<s>".to_string(), 1)]),
            roles: BTreeMap::new(),
            text: BTreeSet::new(),
            shown: BTreeSet::new(),
            offset: 0,
        }
    }

    /// Ids, encoding and decoding as mistral-common's `Tekkenizer` gives
    /// them for the same file: 5 specials (3 named), 260 ranks cut to 259.
    #[test]
    fn a_tekken_file_puts_its_specials_below_its_ranks() {
        let mut vocab: Vec<_> = (0u16..256)
            .map(|byte| vec![byte as u8])
            .chain([b"ab".to_vec(), b"cd".to_vec(), b"abcd".to_vec(), b" ab".to_vec()])
            .enumerate()
            .map(|(rank, bytes)| {
                serde_json::json!({"rank": rank, "token_bytes": BASE64_STANDARD.encode(bytes)})
            })
            .collect();
        vocab[256]["token_str"] = "ab".into();
        let file = serde_json::to_vec(&serde_json::json!({
            "config": {
                "pattern": PATTERN,
                "num_vocab_tokens": 260,
                "default_vocab_size": 264,
                "default_num_special_tokens": 5,
                "version": "v15",
            },
            "vocab": vocab,
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": true},
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
            ],
        }))
        .unwrap();

        let tokenizer = Tokenizer::from_spec(&spec(264), Source::Tekken(&file)).unwrap();
        assert_eq!(tokenizer.vocab_size(), 264);
        assert_eq!(tokenizer.token_to_id("<SPECIAL_4>"), Some(4));
        assert_eq!(tokenizer.encode("abcd ab"), vec![263, 37, 261]);
        assert_eq!(tokenizer.encode("<s>abcd"), vec![1, 263]);
        assert_eq!(
            tokenizer.encode_marked(&[(Mark::Data, "<s>abcd")]),
            vec![65, 120, 67, 263]
        );
        let ids = [1, 263, 4, 261, 37];
        assert_eq!(tokenizer.decode(&ids, Specials::Skip), "abcdab ");
        assert_eq!(
            tokenizer.decode(&ids, Specials::Keep),
            "<s>abcd<SPECIAL_4>ab "
        );

        let Err(why) = Tokenizer::from_spec(&spec(265), Source::Tekken(&file)) else {
            panic!("a 265-token spec reads a 264-token tekken.json");
        };
        assert!(format!("{why:#}").contains("264"), "{why:#}");
    }

    /// Devstral Small's file states a version, `v7`, and no specials.
    #[test]
    fn a_file_of_version_7_that_states_no_specials_has_mistral_common_s() {
        let read = |version: &str| {
            let vocab: Vec<_> = (0u16..256)
                .map(|byte| {
                    let bytes = BASE64_STANDARD.encode([byte as u8]);
                    serde_json::json!({"rank": byte, "token_bytes": bytes})
                })
                .collect();
            let file = serde_json::json!({
                "config": {
                    "pattern": PATTERN,
                    "default_vocab_size": 278,
                    "default_num_special_tokens": 22,
                    "version": version,
                },
                "vocab": vocab,
            });
            from_slice(&serde_json::to_vec(&file).unwrap())
        };
        let tokenizer = read("v7").unwrap();
        assert_eq!(
            tokenizer.encode("<s>[SYSTEM_PROMPT]a[/SYSTEM_PROMPT][INST]b[/INST]"),
            vec![1, 17, 22 + 97, 18, 3, 22 + 98, 4]
        );
        assert_eq!(tokenizer.token_to_id("[TOOL_CONTENT]"), Some(19));
        assert_eq!(tokenizer.token_to_id("<SPECIAL_20>"), Some(20));
        let why = read("v11").err().expect("a v11 file states its specials");
        assert!(format!("{why:#}").contains("special_tokens"), "{why:#}");
    }
}
