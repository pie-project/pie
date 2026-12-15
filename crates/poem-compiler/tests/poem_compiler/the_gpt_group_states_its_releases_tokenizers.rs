//! Each size of the GPT-2, GPT-NeoX, gpt-oss, Nemotron-3, MiMo-V2.6, LFM2
//! and LFM3 families states the tokenizer its release ships. The facts are
//! read from the `tokenizer.json` of the repositories named beside them: how
//! many ids it spells, whether it takes whole tokens before merging
//! (`ignore_merges`), its normalization, the token its post-processor begins
//! a text with, and the ids of its control tokens. Every file is byte-level
//! BPE splitting as it states itself, which the specs take from it.

use std::collections::BTreeMap;

use tokenizer::Kind;

/// One `tokenizer.json`'s facts.
struct Released {
    /// Each entry, and a repository of its release.
    read: &'static [(&'static str, &'static str)],
    vocab: u32,
    prefer_whole_token: bool,
    nfc: bool,
    begins: Option<&'static str>,
    control: &'static [(&'static str, u32)],
}

const RELEASED: &[Released] = &[
    Released {
        read: &[
            ("gpt2_small.poem", "openai-community/gpt2"),
            ("gpt2_medium.poem", "openai-community/gpt2-medium"),
            ("gpt2_large.poem", "openai-community/gpt2-large"),
            ("gpt2_xl.poem", "openai-community/gpt2-xl"),
        ],
        vocab: 50_257,
        prefer_whole_token: false,
        nfc: false,
        begins: None,
        control: &[("<|endoftext|>", 50_256)],
    },
    Released {
        read: &[
            ("gpt_neox_20b.poem", "EleutherAI/gpt-neox-20b"),
            ("gpt_neox_pythia_70m.poem", "EleutherAI/pythia-70m"),
            ("gpt_neox_pythia_410m.poem", "EleutherAI/pythia-410m"),
            ("gpt_neox_pythia_1b.poem", "EleutherAI/pythia-1b"),
            ("gpt_neox_pythia_2p8b.poem", "EleutherAI/pythia-2.8b"),
            ("gpt_neox_pythia_6p9b.poem", "EleutherAI/pythia-6.9b"),
            ("gpt_neox_pythia_12b.poem", "EleutherAI/pythia-12b"),
        ],
        vocab: 50_277,
        prefer_whole_token: false,
        nfc: true,
        begins: None,
        control: &[("<|endoftext|>", 0), ("<|padding|>", 1)],
    },
    Released {
        read: &[
            ("gpt_oss_20b.poem", "openai/gpt-oss-20b"),
            ("gpt_oss_120b.poem", "openai/gpt-oss-120b"),
        ],
        vocab: 200_019,
        prefer_whole_token: true,
        nfc: false,
        begins: None,
        control: &[
            ("<|endoftext|>", 199_999),
            ("<|startoftext|>", 199_998),
            ("<|return|>", 200_002),
            ("<|constrain|>", 200_003),
            ("<|channel|>", 200_005),
            ("<|start|>", 200_006),
            ("<|end|>", 200_007),
            ("<|message|>", 200_008),
            ("<|call|>", 200_012),
            ("<|endofprompt|>", 200_018),
        ],
    },
    Released {
        read: &[
            (
                "nemotron_h_super.poem",
                "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
            ),
            (
                "nemotron_h_super.poem",
                "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
            ),
            (
                "nemotron_h_ultra.poem",
                "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
            ),
            (
                "nemotron_h_nano.poem",
                "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
            ),
            (
                "nemotron_h_nano.poem",
                "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
            ),
            (
                "nemotron_h_nano_4b.poem",
                "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
            ),
        ],
        vocab: 131_072,
        prefer_whole_token: true,
        nfc: false,
        begins: None,
        control: &[
            ("<unk>", 0),
            ("<s>", 1),
            ("</s>", 2),
            ("<|im_start|>", 10),
            ("<|im_end|>", 11),
            ("<think>", 12),
            ("</think>", 13),
        ],
    },
    Released {
        read: &[
            ("mimo2_flash.poem", "XiaomiMiMo/MiMo-V2.6-Flash-RL"),
            ("mimo2_flash.poem", "XiaomiMiMo/MiMo-V2.6-Flash-MOPD"),
            ("mimo2_pro.poem", "XiaomiMiMo/MiMo-V2.6-Pro-RL"),
            ("mimo2_pro.poem", "XiaomiMiMo/MiMo-V2.6-Pro-MOPD"),
        ],
        vocab: 151_675,
        prefer_whole_token: false,
        nfc: true,
        begins: None,
        control: &[
            ("<|endoftext|>", 151_643),
            ("<|im_start|>", 151_644),
            ("<|im_end|>", 151_645),
            ("<think>", 151_667),
            ("</think>", 151_668),
        ],
    },
    Released {
        read: &[
            ("lfm2_moe_24b_a2b.poem", "LiquidAI/LFM2.5-24B-A2B"),
            ("lfm2_moe_24b_a2b.poem", "LiquidAI/LFM2.5-24B-A2B-MLX-4bit"),
        ],
        vocab: 125_017,
        prefer_whole_token: true,
        nfc: false,
        begins: None,
        control: &[
            ("<|endoftext|>", 124_895),
            ("<|startoftext|>", 124_894),
            ("<|im_start|>", 124_899),
            ("<|im_end|>", 124_900),
            ("<think>", 124_901),
            ("</think>", 124_902),
            ("<|pad|>", 124_893),
        ],
    },
    Released {
        read: &[("lfm2_moe_8b_a1b.poem", "LiquidAI/LFM2-8B-A1B")],
        vocab: 64_400,
        prefer_whole_token: false,
        nfc: false,
        begins: Some("<|startoftext|>"),
        control: &[
            ("<|endoftext|>", 2),
            ("<|startoftext|>", 1),
            ("<|im_start|>", 6),
            ("<|im_end|>", 7),
            ("<|pad|>", 0),
        ],
    },
    Released {
        read: &[
            ("lfm3_1p7b.poem", "LiquidAI/LFM3-1.7B"),
            ("lfm3_1p7b.poem", "LiquidAI/LFM3-1.7B-MLX-4bit"),
        ],
        vocab: 125_033,
        prefer_whole_token: true,
        nfc: false,
        begins: None,
        control: &[
            ("<|endoftext|>", 124_895),
            ("<|startoftext|>", 124_894),
            ("<|im_start|>", 124_899),
            ("<|im_end|>", 124_900),
            ("<think>", 124_901),
            ("</think>", 124_902),
            ("<|pad|>", 124_893),
        ],
    },
];

#[test]
fn each_size_states_its_release_s_tokenizer() {
    for release in RELEASED {
        for (entry, repository) in release.read {
            let program = poem::star::Program::open(
                &poem::star::Source::dir(crate::equivalence::models()),
                entry,
            )
            .unwrap_or_else(|e| panic!("{e:#}"));
            let spec = program.tokenizers()["tokenizer"].0.clone();
            let at = format!("{entry} against {repository}");
            assert_eq!(spec.vocab, release.vocab, "{at}: the ids");
            let byte_bpe = Kind::ByteBpe {
                split: None,
                prefer_whole_token: release.prefer_whole_token,
                nfc: release.nfc,
                collapse_whitespace: false,
                lowercase: false,
                end_of_word: None,
            };
            assert_eq!(spec.kind, byte_bpe, "{at}: the pipeline");
            let begins = spec.roles.get("bos").map(String::as_str);
            assert_eq!(begins, release.begins, "{at}: the token a text begins with");
            let control: BTreeMap<String, u32> = release
                .control
                .iter()
                .map(|(token, id)| (token.to_string(), *id))
                .collect();
            assert_eq!(spec.specials, control, "{at}: the control tokens");
        }
    }
}
