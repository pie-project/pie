//! Each tokenizer source a release ships in place of a `tokenizer.json`
//! spells text at the ids its release's own reference does, where a machine
//! holds the releases (the end-to-end suite's sources):
//!
//! - a vocabulary list (`vocab.txt`, ESM-2's), read as a protein spec states
//!   it, at the ids Transformers' `EsmTokenizer` gives;
//! - a vocabulary and merges pair (`vocab.json+merges.txt`, OWLv2's alone,
//!   CLIP's beside its `tokenizer.json`), read as CLIP's spec states it, at
//!   the ids CLIP's `tokenizer.json` gives.

use std::collections::BTreeMap;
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
            split: Some(r"[^\s]+".to_string()),
            unk_id: Some(3),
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
                    .to_string(),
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
    }
}

fn sources() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    PathBuf::from(home).join(".cache/pie-e2e/sources")
}

/// The pair `release` ships, read through the candidate's spelling.
fn pair(release: &str) -> Tokenizer {
    let Candidate::VocabMerges { vocab, merges } =
        Candidate::parse("vocab.json+merges.txt").unwrap()
    else {
        panic!("`vocab.json+merges.txt` is a pair candidate");
    };
    let dir = sources().join(release);
    Tokenizer::from_spec_pair(&clip(), &dir.join(vocab), &dir.join(merges))
        .unwrap_or_else(|e| panic!("{release}: {e:#}"))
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
        Tokenizer::from_file(&sources().join("openai--clip-vit-base-patch32/tokenizer.json"))
            .unwrap();
    for release in [
        "openai--clip-vit-base-patch32",
        "google--owlv2-base-patch16-ensemble",
    ] {
        let tok = pair(release);
        for text in TEXTS {
            assert_eq!(tok.encode(text), json.encode(text), "{release}: {text:?}");
        }
    }
}
