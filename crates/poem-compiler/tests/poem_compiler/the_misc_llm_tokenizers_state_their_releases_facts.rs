//! What the tokenizers of these families' entries state of their releases:
//! the ids each release's file spells, its added tokens (each pinned) and
//! the tokens its post-processor wraps every encoding in (its roles). The
//! rows were read off the files themselves, with Hugging Face `tokenizers`;
//! the files are not kept here. OWLv2 ships `vocab.json` and `merges.txt`,
//! and its wraps are those its slow tokenizer's conversion states.

use std::collections::BTreeMap;

use poem::star::{Program, Source};

struct Facts {
    entry: &'static str,
    repo: &'static str,
    ids: u32,
    /// The added tokens: how many, the first and the last, and their ids'
    /// sum.
    added: (usize, (&'static str, u32), (&'static str, u32), u64),
    /// What an encoding is wrapped in, by the role stated for it.
    wraps: &'static [(&'static str, &'static str, u32)],
}

const RELEASES: &[Facts] = &[
    Facts {
        entry: "nanbeige43_3b.poem",
        repo: "Nanbeige/Nanbeige4.3-3B",
        ids: 166107,
        added: (10, ("<unk>", 0), ("</tool_call>", 166106), 1162724),
        wraps: &[("bos", "<|im_start|>", 166100)],
    },
    Facts {
        entry: "minicpm5_15b_a2p5b.poem",
        repo: "openbmb/MiniCPM5-15B-A2.5B",
        ids: 130560,
        added: (510, ("<s>", 0), ("<unused_token_477>", 130559), 63594195),
        wraps: &[("bos", "<s>", 0)],
    },
    Facts {
        entry: "infix_v1.poem",
        repo: "InfiX-ai/InfiX-V1-base",
        ids: 129280,
        added: (
            1283,
            ("<｜begin▁of▁sentence｜>", 0),
            ("<｜image｜>", 129279),
            164658563,
        ),
        wraps: &[],
    },
    Facts {
        entry: "ergo_1p1t.poem",
        repo: "Amazon-FMR/Ergo",
        ids: 262144,
        added: (249, ("<pad>", 0), ("<ctrl100>", 248), 30876),
        wraps: &[],
    },
    Facts {
        entry: "dots3_note_prev.poem",
        repo: "dots-studio/dots3-note-prev",
        ids: 151728,
        added: (
            85,
            ("<|endoftext|>", 151643),
            ("</dots_function_response>", 151727),
            12893225,
        ),
        wraps: &[],
    },
    Facts {
        entry: "inkling_l66.poem",
        repo: "thinkingmachines/Inkling",
        ids: 200058,
        added: INKLING,
        wraps: &[],
    },
    Facts {
        entry: "inkling_small.poem",
        repo: "thinkingmachines/Inkling-Small",
        ids: 200058,
        added: INKLING,
        wraps: &[],
    },
    Facts {
        entry: "inkling2_mini.poem",
        repo: "thinkingmachines/Inkling-2-Mini",
        ids: 200058,
        added: INKLING,
        wraps: &[],
    },
    Facts {
        entry: "haru_4b.poem",
        repo: "higurashi-ai/Haru-4B",
        ids: 248077,
        added: (
            33,
            ("<|endoftext|>", 248044),
            ("<|audio_pad|>", 248076),
            8185980,
        ),
        wraps: &[],
    },
    Facts {
        entry: "hy4_preview.poem",
        repo: "tencent/Hy4-preview",
        ids: 120832,
        added: (
            832,
            ("<｜hy_start:opensource｜>", 120000),
            ("<｜hy_place▁holder▁no▁813｜>", 120831),
            100185696,
        ),
        wraps: &[],
    },
    Facts {
        entry: "gigachat4_37b_a4b.poem",
        repo: "ai-sage/GigaChat4-37B-A4B",
        ids: 128016,
        added: GIGACHAT4,
        wraps: &[("bos", "<s>", 1)],
    },
    Facts {
        entry: "gigachat4_708b_a41b.poem",
        repo: "ai-sage/GigaChat4-708B-A41B",
        ids: 128016,
        added: GIGACHAT4,
        wraps: &[("bos", "<s>", 1)],
    },
    Facts {
        entry: "ernie55_flash.poem",
        repo: "baidu/ERNIE-5.5-Flash-Preview",
        ids: 201216,
        added: (
            1216,
            ("<|ERNIE_PAD|>", 0),
            ("<ERNIE_mask:1208>", 1215),
            738720,
        ),
        // Its config names `<|ERNIE_BEGIN|>`; its post-processor adds this.
        wraps: &[("bos", "<|ERNIE_MASK|>", 2)],
    },
    Facts {
        entry: "owlv2_base_patch16_ensemble.poem",
        repo: "google/owlv2-base-patch16-ensemble",
        ids: 49408,
        added: OWL2,
        wraps: CLIP,
    },
    Facts {
        entry: "owlv2_large_patch14_ensemble.poem",
        repo: "google/owlv2-large-patch14-ensemble",
        ids: 49408,
        added: OWL2,
        wraps: CLIP,
    },
];

type Added = (usize, (&'static str, u32), (&'static str, u32), u64);

/// One table, shipped by all three Inkling releases.
const INKLING: Added = (
    60,
    ("<|unused|>", 199998),
    ("<|content_invoke_tool_text|>", 200057),
    12001650,
);
/// One file, shipped by both GigaChat-4 releases.
const GIGACHAT4: Added = (18, ("<s>", 1), ("</think>", 128015), 2048123);
/// CLIP's, shipped by both OWLv2 releases: `!`, their pad, among them.
const OWL2: Added = (3, ("!", 0), ("<|endoftext|>", 49407), 98813);
const CLIP: &[(&str, &str, u32)] = &[
    ("bos", "<|startoftext|>", 49406),
    ("eos", "<|endoftext|>", 49407),
];

#[test]
fn the_misc_llm_tokenizers_state_their_releases_facts() {
    for f in RELEASES {
        let source = Source::dir(crate::equivalence::models());
        let program = Program::open(&source, f.entry).unwrap_or_else(|e| panic!("{e:#}"));
        let spec = &program.tokenizers()["tokenizer"].0;
        let by_id: BTreeMap<u32, &str> = spec
            .specials
            .iter()
            .map(|(t, &id)| (id, t.as_str()))
            .collect();
        assert_eq!(by_id.len(), spec.specials.len(), "{}: an id twice", f.repo);
        let (first, last) = (by_id.first_key_value(), by_id.last_key_value());
        let (first, last) = (first.expect("specials"), last.expect("specials"));
        assert_eq!(
            (
                spec.vocab,
                (
                    by_id.len(),
                    (*first.1, *first.0),
                    (*last.1, *last.0),
                    by_id.keys().map(|&id| u64::from(id)).sum::<u64>(),
                ),
            ),
            (f.ids, f.added),
            "{} as {} releases it",
            f.entry,
            f.repo
        );
        let wraps: Vec<(&str, &str, u32)> = (spec.roles.iter())
            .map(|(role, token)| (role.as_str(), token.as_str(), spec.specials[token]))
            .collect();
        assert_eq!(wraps, f.wraps, "{}'s wraps", f.repo);
    }
}
