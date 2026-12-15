//! The GLM, MiniMax and DeepSeek sizes state the tokenizers their releases
//! ship: every id, every added token at its id, the split, the
//! normalization and whether a whole vocabulary entry is taken before its
//! merges, as each release's `tokenizer.json` states them (kept as a fixture
//! of those facts, with the repositories they were read from). No release's
//! file adds a token around a text, so none states a role.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;
use tokenizer::{Kind, TokenizerSpec};

/// The tokenizer `entry`'s program states, if it states one.
fn stated(entry: &str) -> Option<TokenizerSpec> {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    program.tokenizers().get("tokenizer").map(|t| t.0.clone())
}

#[test]
fn each_size_states_its_release_s_tokenizer() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/moe_tokenizers.json");
    let releases: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for (release, entries) in [
        (
            "glm45",
            &["glm45", "glm45_air", "glm46", "glm47", "glm47_mini"][..],
        ),
        ("glm5", &["glm53", "glm53_flash", "glm53_flash_mini"]),
        ("minimax_m2", &["minimax_m25", "minimax_m27"]),
        ("minimax_m3", &["minimax_m3_lm", "minimax_m31_flash"]),
        ("deepseek_v3", &["deepseek_v3"]),
        ("deepseek_r1", &["deepseek_r1"]),
        ("deepseek_v3p2", &["deepseek_v3p2"]),
    ] {
        let release = &releases[release];
        // DeepSeek's held ids, numbered from 128000, are kept as a count.
        let held = u32::try_from(release["placeholders"].as_u64().unwrap()).unwrap();
        let mut added: BTreeMap<String, u32> = (0..held)
            .map(|i| (format!("<｜place▁holder▁no▁{i}｜>"), 128_000 + i))
            .collect();
        added.extend(
            release["added"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), u32::try_from(v.as_u64().unwrap()).unwrap())),
        );
        for entry in entries {
            let spec = stated(&format!("{entry}.poem")).unwrap_or_else(|| panic!("{entry}"));
            assert_eq!(spec.specials, added, "{entry}: the added tokens");
            assert_eq!(
                Some(u64::from(spec.vocab)),
                release["vocab"].as_u64(),
                "{entry}: the ids"
            );
            assert!(spec.roles.is_empty(), "{entry}: {:?}", spec.roles);
            let Kind::ByteBpe {
                split,
                prefer_whole_token,
                nfc,
                ..
            } = &spec.kind
            else {
                panic!("{entry}: a byte-level BPE");
            };
            // DeepSeek's file splits in several steps, so its own are taken.
            assert_eq!(
                split.as_ref().map(tokenizer::Split::steps),
                release["split"].as_str().map(|one| vec![one]),
                "{entry}: the split"
            );
            assert_eq!(Some(*nfc), release["nfc"].as_bool(), "{entry}: NFC");
            assert_eq!(
                Some(*prefer_whole_token),
                release["prefer_whole_token"].as_bool(),
                "{entry}: whole entries before merges"
            );
        }
    }
}

#[test]
fn a_size_whose_release_s_tokenizer_was_not_read_states_none() {
    // GLM-5-A12B's repository answers 401.
    assert_eq!(stated("glm5_a12b.poem"), None);
}
