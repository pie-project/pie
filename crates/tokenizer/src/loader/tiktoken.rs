use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};

use crate::bpe::BpeTable;
use crate::spec::TokenizerSpec;
use crate::{AddedToken, Tokenizer};

/// A rank file states neither its split regex nor where its added tokens
/// sit, so it is read only through a [`TokenizerSpec`].
pub fn from_file(path: &Path) -> Result<Tokenizer> {
    bail!(
        "{} is a tiktoken rank file, which states no split regex or reserved range; \
         it loads through `Tokenizer::from_spec` with the model's tokenizer spec",
        path.display()
    )
}

/// The ranks of a rank file, read with the pipeline `spec` states. The ids
/// past the ranks, up to `spec.vocab`, are its added tokens: named by
/// `config`'s `added_tokens_decoder` when there is one, otherwise by
/// `spec.specials`, and `<|reserved_token_N|>` where neither names one.
pub(crate) fn from_spec(
    spec: &TokenizerSpec,
    ranks: &str,
    config: Option<&[u8]>,
) -> Result<Tokenizer> {
    let label = "tiktoken rank file";
    let pipeline = spec.kind.byte_level_pipeline(label)?;
    let mut map: HashMap<u32, Vec<u8>> = HashMap::new();
    for (line_no, line) in ranks.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let bytes_b64 = parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("{label}:{}: missing token bytes", line_no + 1))?;
        let rank = parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("{label}:{}: missing token rank", line_no + 1))?
            .parse::<u32>()
            .with_context(|| format!("{label}:{}: invalid token rank", line_no + 1))?;
        if parts.next().is_some() {
            bail!(
                "{label}:{}: expected exactly token bytes and rank",
                line_no + 1
            );
        }
        let bytes = BASE64_STANDARD
            .decode(bytes_b64)
            .with_context(|| format!("{label}:{}: invalid base64 token bytes", line_no + 1))?;
        if map.insert(rank, bytes).is_some() {
            bail!("{label}:{}: duplicate token rank {rank}", line_no + 1);
        }
    }

    if map.is_empty() {
        bail!("{label}: empty tiktoken rank file");
    }
    let base_vocab_size = u32::try_from(map.len()).context("tiktoken vocabulary too large")?;
    let max_rank = map.keys().copied().max().unwrap_or(0);
    if max_rank.checked_add(1) != Some(base_vocab_size) {
        bail!(
            "{label}: tiktoken ranks must be contiguous from 0 ({} entries, max rank {max_rank})",
            map.len()
        );
    }

    let mut bpe = BpeTable::from_decoder_map(map)?;
    ensure!(
        bpe.has_unique_token_bytes(),
        "tiktoken ranks contain duplicate token bytes"
    );
    ensure!(
        bpe.has_all_byte_atoms(),
        "a byte-level rank file requires all 256 byte atoms"
    );
    let reserved = spec.vocab.checked_sub(base_vocab_size).with_context(|| {
        format!(
            "the spec states a {}-token vocabulary and the rank file alone holds {base_vocab_size}",
            spec.vocab
        )
    })?;
    let config = match config {
        Some(data) => serde_json::from_slice(data)
            .context("parsing the tokenizer_config.json beside the rank file")?,
        None => TiktokenTokenizerConfig::from_specials(spec),
    };
    let added_tokens = config.into_added_tokens(base_vocab_size, reserved)?;
    for token in &added_tokens {
        bpe.insert_added(token.content.as_bytes().to_vec(), token.id)?;
    }

    Tokenizer::new(bpe, pipeline, added_tokens)
}

#[derive(serde::Deserialize)]
struct TiktokenTokenizerConfig {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, TiktokenConfigToken>,
}

#[derive(serde::Deserialize)]
struct TiktokenConfigToken {
    content: String,
    #[serde(default)]
    special: bool,
}

impl TiktokenTokenizerConfig {
    /// With no config beside the ranks, the spec's specials name the ids.
    fn from_specials(spec: &TokenizerSpec) -> Self {
        let added_tokens_decoder = spec
            .specials
            .iter()
            .map(|(content, id)| {
                (
                    id.to_string(),
                    TiktokenConfigToken {
                        content: content.clone(),
                        special: true,
                    },
                )
            })
            .collect();
        Self {
            added_tokens_decoder,
        }
    }

    fn into_added_tokens(
        self,
        base_vocab_size: u32,
        reserved_special_tokens: u32,
    ) -> Result<Vec<AddedToken>> {
        let end = base_vocab_size
            .checked_add(reserved_special_tokens)
            .context("tiktoken special-token range overflows u32")?;
        let mut configured = HashMap::with_capacity(self.added_tokens_decoder.len());

        for (id, token) in self.added_tokens_decoder {
            let id = id
                .parse::<u32>()
                .with_context(|| format!("invalid added-token ID {id:?}"))?;
            if !(base_vocab_size..end).contains(&id) {
                bail!(
                    "tiktoken added-token ID {id} is outside reserved range \
                     {base_vocab_size}..{end}"
                );
            }
            if configured.insert(id, token).is_some() {
                bail!("duplicate tiktoken added-token ID {id}");
            }
        }

        let mut contents = HashMap::with_capacity(reserved_special_tokens as usize);
        let mut tokens = Vec::with_capacity(reserved_special_tokens as usize);
        for id in base_vocab_size..end {
            let (content, special) = match configured.remove(&id) {
                Some(token) => (token.content, token.special),
                None => (format!("<|reserved_token_{id}|>"), false),
            };
            if let Some(previous_id) = contents.insert(content.clone(), id) {
                bail!(
                    "duplicate tiktoken added-token content {content:?} for IDs \
                     {previous_id} and {id}"
                );
            }
            tokens.push(AddedToken {
                id,
                content,
                special,
                lstrip: false,
                rstrip: false,
                text: false,
            });
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::Specials;
    use crate::spec::{Kind, Source};

    /// Digits in runs of up to three, letters in runs.
    const RUNS: &str = r"\p{N}{1,3}| ?\p{L}+|\s+(?!\S)|\s+|.";
    /// Every digit on its own.
    const SINGLE_DIGITS: &str = r"\p{N}| ?\p{L}+|\s+(?!\S)|\s+|.";

    fn ranks(extra: &[&[u8]]) -> (String, u32) {
        let mut rank_bytes = (0u16..=255)
            .map(|byte| vec![byte as u8])
            .collect::<Vec<_>>();
        rank_bytes.extend(extra.iter().map(|bytes| bytes.to_vec()));
        let mut model = String::new();
        for (rank, bytes) in rank_bytes.iter().enumerate() {
            model.push_str(&format!(
                "{} {rank}\n",
                BASE64_STANDARD.encode(bytes.as_slice())
            ));
        }
        (model, rank_bytes.len() as u32)
    }

    fn spec(split: &str, vocab: u32, specials: &[(&str, u32)]) -> TokenizerSpec {
        TokenizerSpec {
            kind: Kind::ByteBpe {
                split: Some(split.into()),
                prefer_whole_token: true,
                nfc: false,
                collapse_whitespace: false,
                lowercase: false,
                end_of_word: None,
            },
            vocab,
            specials: specials
                .iter()
                .map(|(token, id)| (token.to_string(), *id))
                .collect::<BTreeMap<_, _>>(),
            roles: BTreeMap::new(),
            text: BTreeSet::new(),
            offset: 0,
        }
    }

    #[test]
    fn a_rank_file_reads_with_the_specs_split_and_reserved_range() {
        let (model, base) = ranks(&[b"12", b"123", b"1234"]);
        let mut added_tokens = serde_json::Map::new();
        added_tokens.insert(
            base.to_string(),
            serde_json::json!({"content": "<|user|>", "special": true}),
        );
        added_tokens.insert(
            (base + 1).to_string(),
            serde_json::json!({"content": "<|tool|>", "special": false}),
        );
        added_tokens.insert(
            (base + 255).to_string(),
            serde_json::json!({"content": "[PAD]", "special": true}),
        );
        let config = serde_json::to_vec(&serde_json::json!({
            "added_tokens_decoder": added_tokens
        }))
        .unwrap();
        let spec = spec(
            RUNS,
            base + 256,
            &[("<|user|>", base), ("[PAD]", base + 255)],
        );
        let tokenizer = Tokenizer::from_spec(
            &spec,
            Source::Tiktoken {
                ranks: model.as_bytes(),
                config: Some(&config),
            },
        )
        .unwrap();

        assert_eq!(tokenizer.split_regex(), Some(RUNS));
        assert_eq!(tokenizer.vocab_size(), (base + 256) as usize);
        assert_eq!(
            tokenizer.decoded_token_bytes(base),
            None,
            "special tokens must be excluded from grammar bytes"
        );
        assert_eq!(
            tokenizer.token_to_id(&format!("<|reserved_token_{}|>", base + 2)),
            Some(base + 2)
        );
        assert_eq!(tokenizer.encode("1234"), vec![257, b'4' as u32]);
        assert_eq!(
            tokenizer.encode("<|user|>1234<|tool|>"),
            vec![base, 257, b'4' as u32, base + 1]
        );
        assert_eq!(
            tokenizer.decode(&[base, b'h' as u32, base + 1], Specials::Keep),
            "<|user|>h<|tool|>"
        );
        assert_eq!(
            tokenizer.decode(&[base, b'h' as u32, base + 1], Specials::Skip),
            "h<|tool|>"
        );
    }

    #[test]
    fn the_split_regex_comes_from_the_spec() {
        let (model, base) = ranks(&[b"12", b"123"]);
        let read = |split| {
            Tokenizer::from_spec(
                &spec(split, base + 3, &[]),
                Source::Tiktoken {
                    ranks: model.as_bytes(),
                    config: None,
                },
            )
            .unwrap()
        };
        assert_eq!(read(RUNS).encode("123"), vec![base - 1]);
        assert_eq!(
            read(SINGLE_DIGITS).encode("123"),
            vec![b'1' as u32, b'2' as u32, b'3' as u32]
        );
    }

    #[test]
    fn without_a_config_the_specials_name_the_added_ids() {
        let (model, base) = ranks(&[]);
        let tokenizer = Tokenizer::from_spec(
            &spec(
                RUNS,
                base + 3,
                &[("<|start|>", base + 1), ("<|end|>", base + 2)],
            ),
            Source::Tiktoken {
                ranks: model.as_bytes(),
                config: None,
            },
        )
        .unwrap();
        assert_eq!(
            tokenizer.encode("<|start|>1<|end|>"),
            vec![base + 1, b'1' as u32, base + 2]
        );
        assert_eq!(
            tokenizer.token_to_id(&format!("<|reserved_token_{base}|>")),
            Some(base)
        );
    }

    #[test]
    fn a_rank_file_without_a_spec_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiktoken.model");
        std::fs::write(&path, ranks(&[]).0).unwrap();
        let why = Tokenizer::from_file(&path).err().unwrap().to_string();
        assert!(why.contains("from_spec"), "{why}");
    }

    #[test]
    fn a_spec_that_misstates_the_rank_file_is_refused() {
        let (model, base) = ranks(&[]);
        let source = Source::Tiktoken {
            ranks: model.as_bytes(),
            config: None,
        };
        let short = Tokenizer::from_spec(&spec(RUNS, base - 1, &[]), source);
        assert!(short.is_err());
        let displaced =
            Tokenizer::from_spec(&spec(RUNS, base + 2, &[("<|end|>", base + 5)]), source);
        assert!(displaced.is_err());
        let mut no_split = spec(RUNS, base, &[]);
        no_split.kind = Kind::ByteBpe {
            split: None,
            prefer_whole_token: true,
            nfc: false,
            collapse_whitespace: false,
            lowercase: false,
            end_of_word: None,
        };
        let why = Tokenizer::from_spec(&no_split, source)
            .err()
            .unwrap()
            .to_string();
        assert!(why.contains("split regex"), "{why}");
    }
}
