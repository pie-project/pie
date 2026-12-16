//! Each tokenizer source a release ships in place of a `tokenizer.json`
//! spells text at the ids its release's own reference does, where a machine
//! holds the releases (the end-to-end suite's sources):
//!
//! - a vocabulary list (`vocab.txt`, ESM-2's), read as a protein spec states
//!   it, at the ids Transformers' `EsmTokenizer` gives;
//! - a vocabulary and merges pair (`vocab.json+merges.txt`, OWLv2's alone,
//!   CLIP's beside its `tokenizer.json`), read as CLIP's spec states it, at
//!   the ids CLIP's `tokenizer.json` gives;
//! - such a pair with the `tokenizer_config.json` beside it naming its added
//!   tokens (Qwen3-TTS's), read as Qwen's byte-level spec states it, at the
//!   ids Transformers' `Qwen2Tokenizer` (4.46.3) gives;
//! - a character map under a config's key (`config.json#vocab`, Kokoro's),
//!   read as a character-level spec states it, at the ids its pipeline's
//!   lookup gives (each held character's id, the rest dropped).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use tokenizer::{Candidate, Kind, Tokenizer, TokenizerSpec};

/// Protein strings and the ids Transformers' `EsmTokenizer` spells them at
/// (`add_special_tokens = False`), over ESM-2's `vocab.txt` (Transformers
/// 4.46.3): a marker whole, an unlisted residue unknown, a space dropped.
pub const ESM2_IDS: &[(&str, &[u32])] = &[
    (
        "MKTAYIAKQRQISFVKSHFSRQ",
        &[
            20, 15, 11, 5, 19, 12, 5, 15, 16, 10, 16, 12, 8, 18, 7, 15, 8, 21, 18, 8, 10, 16,
        ],
    ),
    ("LAGV<mask>SERT", &[4, 5, 6, 7, 32, 8, 9, 10, 11]),
    ("<cls>MKV<eos>", &[0, 20, 15, 7, 2]),
    (
        "ACDEFGHIKLMNPQRSTVWY",
        &[
            5, 23, 13, 9, 18, 6, 21, 12, 15, 4, 20, 17, 14, 16, 10, 8, 11, 7, 22, 19,
        ],
    ),
    ("BUZOX.-", &[25, 26, 27, 28, 24, 29, 30]),
    ("MKTJAY", &[20, 15, 11, 3, 5, 19]),
    ("MKT AYI", &[20, 15, 11, 5, 19, 12]),
];

/// ESM-2's tokenizer as a spec states it: residues one by one, split on
/// whitespace (which `EsmTokenizer` drops), its markers pinned.
fn esm2() -> TokenizerSpec {
    TokenizerSpec {
        kind: Kind::CharBpe {
            split: Some(r"[^\s]+".into()),
            unk_id: Some(3),
            space_as: None,
        },
        vocab: 33,
        specials: BTreeMap::from(
            [
                ("<cls>", 0),
                ("<pad>", 1),
                ("<eos>", 2),
                ("<unk>", 3),
                ("<null_1>", 31),
                ("<mask>", 32),
            ]
            .map(|(t, id)| (t.to_string(), id)),
        ),
        roles: BTreeMap::new(),
        text: BTreeSet::new(),
        offset: 0,
    }
}

#[test]
#[ignore = "reads the releases' tokenizers from the end-to-end suite's sources"]
fn a_vocabulary_list_spells_as_its_release_s_reference() {
    for release in [
        "facebook--esm2_t12_35M_UR50D",
        "facebook--esm2_t30_150M_UR50D",
        "facebook--esm2_t33_650M_UR50D",
    ] {
        let tok = Tokenizer::from_spec_file(&esm2(), &sources().join(release).join("vocab.txt"))
            .unwrap_or_else(|e| panic!("{release}: {e:#}"));
        for (text, ids) in ESM2_IDS {
            assert_eq!(tok.encode(text), *ids, "{release}: {text:?}");
        }
    }
}

/// CLIP's tokenizer as a spec states it.
fn clip() -> TokenizerSpec {
    TokenizerSpec {
        kind: Kind::ByteBpe {
            split: Some(
                r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
                    .into(),
            ),
            prefer_whole_token: false,
            nfc: true,
            collapse_whitespace: true,
            lowercase: true,
            end_of_word: Some("</w>".to_string()),
        },
        vocab: 49408,
        specials: BTreeMap::from([
            ("<|startoftext|>".to_string(), 49406),
            ("<|endoftext|>".to_string(), 49407),
        ]),
        roles: BTreeMap::new(),
        text: BTreeSet::new(),
            offset: 0,
    }
}

fn sources() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    PathBuf::from(home).join(".cache/pie-e2e/sources")
}

/// The directory of the release named `name`, whoever publishes it: the
/// sources are kept as `<owner>--<name>`.
fn release(name: &str) -> PathBuf {
    let suffix = format!("--{name}");
    std::fs::read_dir(sources())
        .unwrap_or_else(|e| panic!("{}: {e}", sources().display()))
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.file_name()
                .is_some_and(|f| f.to_string_lossy().ends_with(&suffix))
        })
        .unwrap_or_else(|| panic!("no source of `{name}` in {}", sources().display()))
}

/// The pair `release` ships, read through the candidate's spelling.
fn pair(name: &str) -> Tokenizer {
    let Candidate::VocabMerges { vocab, merges } =
        Candidate::parse("vocab.json+merges.txt").unwrap()
    else {
        panic!("`vocab.json+merges.txt` is a pair candidate");
    };
    let dir = release(name);
    Tokenizer::from_spec_pair(&clip(), &dir.join(vocab), &dir.join(merges))
        .unwrap_or_else(|e| panic!("{name}: {e:#}"))
}

const TEXTS: &[&str] = &[
    "a photo of a cat",
    "A Photo of TWO Dogs, playing!",
    "<|startoftext|>a red car<|endoftext|>",
    "it's the dog's 3rd toy -- 2024's   best...",
    "naïve café über straße",
    "東京タワー and 🐱 emoji",
    "  leading\tand\ntrailing  ",
    "x=1+2*3; y = (x)/4",
];

#[test]
#[ignore = "reads the releases' tokenizers from the end-to-end suite's sources"]
fn a_vocabulary_and_merges_pair_spells_as_the_tokenizer_json_beside_it() {
    let json =
        Tokenizer::from_file(&release("clip-vit-base-patch32").join("tokenizer.json")).unwrap();
    for name in ["clip-vit-base-patch32", "owlv2-base-patch16-ensemble"] {
        let tok = pair(name);
        for text in TEXTS {
            assert_eq!(tok.encode(text), json.encode(text), "{name}: {text:?}");
        }
    }
}

/// Texts and the ids Transformers' `Qwen2Tokenizer` (4.46.3) spells them at
/// (`add_special_tokens = False`), over Qwen3-TTS's `vocab.json`,
/// `merges.txt` and `tokenizer_config.json`.
const QWEN3_TTS_IDS: &[(&str, &[u32])] = &[
    (
        "Hello, world! How's it going?",
        &[9707, 11, 1879, 0, 2585, 594, 432, 2087, 30],
    ),
    (
        "<|im_start|>user\nSpeak this.<|im_end|>",
        &[151644, 872, 198, 95845, 419, 13, 151645],
    ),
    (
        "<tts_text_bos>数字 12345 and café<tts_text_eod>",
        &[151672, 82587, 220, 16, 17, 18, 19, 20, 323, 51950, 151673],
    ),
    (
        "  spaces\tand\nlines  ",
        &[220, 12621, 52477, 198, 7969, 256],
    ),
    (
        "emoji 🌍 ok<tts_pad><|audio_pad|>",
        &[37523, 11162, 234, 235, 5394, 151671, 151675],
    ),
];

/// Qwen's byte-level tokenizer as a spec states it, over Qwen3-TTS's ids.
fn qwen3_tts() -> TokenizerSpec {
    TokenizerSpec {
        kind: Kind::ByteBpe {
            split: Some(
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                    .into(),
            ),
            prefer_whole_token: false,
            nfc: true,
            collapse_whitespace: false,
            lowercase: false,
            end_of_word: None,
        },
        vocab: 151676,
        specials: BTreeMap::from(
            [("<|endoftext|>", 151643), ("<|im_end|>", 151645), ("<tts_pad>", 151671)]
                .map(|(t, id)| (t.to_string(), id)),
        ),
        roles: BTreeMap::new(),
        text: BTreeSet::new(),
            offset: 0,
    }
}

#[test]
#[ignore = "reads the releases' tokenizers from the end-to-end suite's sources"]
fn a_pair_with_its_config_spells_as_its_release_s_reference() {
    for release in [
        "Qwen--Qwen3-TTS-12Hz-0.6B-Base",
        "Qwen--Qwen3-TTS-12Hz-1.7B-Base",
    ] {
        let dir = sources().join(release);
        let tok = Tokenizer::from_spec_pair(
            &qwen3_tts(),
            &dir.join("vocab.json"),
            &dir.join("merges.txt"),
        )
        .unwrap_or_else(|e| panic!("{release}: {e:#}"));
        for (text, ids) in QWEN3_TTS_IDS {
            assert_eq!(tok.encode(text), *ids, "{release}: {text:?}");
        }
    }
}

/// Phoneme strings and the ids Kokoro's pipeline spells them at: each
/// character `config.json`'s `vocab` holds, the rest (`中`) dropped.
const KOKORO_IDS: &[(&str, &[u32])] = &[
    (
        "həlˈoʊ wˈɜːld!",
        &[50, 83, 54, 156, 57, 135, 16, 65, 156, 87, 158, 54, 46, 5],
    ),
    (
        "ðɪs ɪz ə tˈɛst.",
        &[81, 102, 61, 16, 102, 68, 16, 83, 16, 62, 156, 86, 61, 62, 4],
    ),
    ("ʧˈaɪnə 中 ʤ…", &[133, 156, 43, 102, 56, 83, 16, 16, 82, 10]),
    (
        "kəkˈɔɹoʊ, “ˈʌn”?",
        &[
            53, 83, 53, 156, 76, 123, 57, 135, 3, 16, 14, 156, 138, 56, 15, 6,
        ],
    ),
];

#[test]
#[ignore = "reads the releases' tokenizers from the end-to-end suite's sources"]
fn a_character_map_spells_as_its_release_s_reference() {
    let spec = TokenizerSpec {
        kind: Kind::CharBpe {
            split: None,
            unk_id: None,
            space_as: None,
        },
        vocab: 178,
        specials: BTreeMap::new(),
        roles: BTreeMap::new(),
        text: BTreeSet::new(),
        offset: 0,
    };
    let Candidate::CharMap { file, key } = Candidate::parse("config.json#vocab").unwrap() else {
        panic!("`config.json#vocab` is a character map candidate");
    };
    let path = sources().join("hexgrad--Kokoro-82M").join(file);
    let tok = Tokenizer::from_spec_char_map(&spec, &path, key).unwrap();
    for (text, ids) in KOKORO_IDS {
        assert_eq!(tok.encode(text), *ids, "{text:?}");
    }
}
