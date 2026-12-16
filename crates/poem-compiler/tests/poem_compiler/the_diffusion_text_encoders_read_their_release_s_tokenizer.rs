//! Each diffusion program's text encoders, and Muse's and HunyuanImage 3's
//! programs, state the tokenizers their release ships, read and verified from that release's files where the end-to-end
//! cache holds them (`~/.cache/pie-e2e/sources/<org>--<repo>/`), and the
//! roles `bos` and `eos` exactly where the release's own tokenizer wraps a
//! text with them.

use std::path::{Path, PathBuf};

use poem::star::{Program, Source};
use serde_json::Value;
use tokenizer::{Candidate, Tokenizer, TokenizerSpec};

/// Each entry, the tokenizer's field, the folder its program reads it from
/// (none where the release ships it beside its weights), and the cached folder that holds the release's files.
const RELEASED: [(&str, &str, &str, &str); 26] = [
    (
        "z_image_turbo.poem",
        "tokenizer",
        "tokenizer",
        "Tongyi-MAI--Z-Image-Turbo/tokenizer",
    ),
    (
        "p_image_oss.poem",
        "tokenizer",
        "tokenizer",
        "PrunaAI--P-Image-OSS/tokenizer",
    ),
    (
        "qwen_image_2p1.poem",
        "tokenizer",
        "processor",
        "Qwen--Qwen-Image-2.1/processor",
    ),
    (
        "hunyuan_video_13b.poem",
        "tokenizer",
        "tokenizer",
        "hunyuanvideo-community--HunyuanVideo/tokenizer",
    ),
    (
        "hunyuan_video_13b.poem",
        "tokenizer_2",
        "tokenizer_2",
        "hunyuanvideo-community--HunyuanVideo/tokenizer_2",
    ),
    // LTX-2.5's release is gated; its encoder is Gemma 4 12B, and the chat
    // template beside its tokenizer is Gemma 4 12B-it's.
    (
        "ltx25.poem",
        "tokenizer",
        "tokenizer",
        "google--gemma-4-12B-it",
    ),
    (
        "flux2_klein_4b.poem",
        "tokenizer",
        "tokenizer",
        "black-forest-labs--FLUX.2-klein-4B/tokenizer",
    ),
    // [klein] 9B's and [dev]'s releases are gated: the one ships 4B's file,
    // the other Mistral Small 3.1's, each by its sha256.
    (
        "flux2_klein_9b.poem",
        "tokenizer",
        "tokenizer",
        "black-forest-labs--FLUX.2-klein-4B/tokenizer",
    ),
    (
        "flux2_dev.poem",
        "tokenizer",
        "tokenizer",
        "mistralai--Mistral-Small-3.1-24B-Instruct-2503",
    ),
    // FLUX.3 [klein]'s and Krea-2's releases are gated; their encoder is
    // Qwen3-VL's, whose own release ships the same file.
    (
        "flux3_klein.poem",
        "tokenizer",
        "text_encoder",
        "Qwen--Qwen3-VL-8B-Instruct",
    ),
    (
        "sd15_base.poem",
        "tokenizer",
        "tokenizer",
        "stable-diffusion-v1-5--stable-diffusion-v1-5/tokenizer",
    ),
    (
        "sdxl_base_1p0.poem",
        "tokenizer",
        "tokenizer",
        "stabilityai--stable-diffusion-xl-base-1.0/tokenizer",
    ),
    (
        "sdxl_base_1p0.poem",
        "tokenizer_2",
        "tokenizer_2",
        "stabilityai--stable-diffusion-xl-base-1.0/tokenizer_2",
    ),
    // FLUX.1's and SD 3.5's releases are gated: their CLIPs are read from
    // SDXL's, their T5 from t5-base's (the older file, its model untyped)
    // and FLAN-T5's.
    (
        "flux1_dev.poem",
        "tokenizer",
        "tokenizer",
        "stabilityai--stable-diffusion-xl-base-1.0/tokenizer",
    ),
    (
        "flux1_dev.poem",
        "tokenizer_2",
        "tokenizer_2",
        "google-t5--t5-base",
    ),
    (
        "sd35_large.poem",
        "tokenizer",
        "tokenizer",
        "stabilityai--stable-diffusion-xl-base-1.0/tokenizer",
    ),
    (
        "sd35_large.poem",
        "tokenizer_2",
        "tokenizer_2",
        "stabilityai--stable-diffusion-xl-base-1.0/tokenizer_2",
    ),
    (
        "sd35_large.poem",
        "tokenizer_3",
        "tokenizer_3",
        "google--flan-t5-xxl",
    ),
    (
        "wan21_t2v_1p3b.poem",
        "tokenizer",
        "tokenizer",
        "Wan-AI--Wan2.1-T2V-1.3B-Diffusers/tokenizer",
    ),
    (
        "wan22_ti2v_5b.poem",
        "tokenizer",
        "tokenizer",
        "Wan-AI--Wan2.2-TI2V-5B-Diffusers/tokenizer",
    ),
    (
        "wan22_t2v_a14b.poem",
        "tokenizer",
        "tokenizer",
        "Wan-AI--Wan2.2-T2V-A14B-Diffusers/tokenizer",
    ),
    (
        "muse_glimmer_30b.poem",
        "tokenizer",
        "",
        "meta-models--Muse-Glimmer-30B",
    ),
    (
        "muse_glimmer_30b.poem",
        "tokenizer",
        "",
        "nvidia--Muse-Glimmer-30B-NVFP4",
    ),
    // Meta's own Spark Open releases are gated; AMD's is the public one the
    // family serves.
    (
        "muse_spark_open.poem",
        "tokenizer",
        "",
        "amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4",
    ),
    (
        "hunyuanimage3_80b_a13b.poem",
        "tokenizer",
        "",
        "tencent--HunyuanImage-3.0",
    ),
    (
        "hunyuanimage3_80b_a13b.poem",
        "tokenizer",
        "",
        "tencent--HunyuanImage-3.0-Instruct",
    ),
];

fn opened(entry: &str) -> Program {
    Program::open(&Source::dir(crate::equivalence::models()), entry)
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"))
}

/// The one candidate `entry` reads `field` from, its files taken out of
/// `folder`: a file, or a vocabulary and its merges.
fn files(
    program: &Program,
    entry: &str,
    field: &str,
    folder: &str,
) -> (TokenizerSpec, Vec<String>) {
    let (spec, candidates) = &program.tokenizers()[field];
    let [candidate] = &candidates[..] else {
        panic!("{entry} reads `{field}` from one place, not {candidates:?}");
    };
    let paths = match Candidate::parse(candidate).unwrap_or_else(|e| panic!("{entry}: {e:#}")) {
        Candidate::File(file) => vec![file],
        Candidate::VocabMerges { vocab, merges } => vec![vocab, merges],
        other => panic!("{entry} reads `{field}` from {other:?}"),
    };
    let within = |p: &str| {
        if folder.is_empty() {
            assert!(!p.contains('/'), "{entry} reads `{field}` from {p}");
            return p.to_string();
        }
        p.strip_prefix(folder)
            .and_then(|p| p.strip_prefix('/'))
            .unwrap_or_else(|| panic!("{entry} reads `{field}` from {p}, outside {folder}/"))
            .to_string()
    };
    (spec.clone(), paths.into_iter().map(within).collect())
}

fn json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The tokens the release's tokenizer puts before and after one text: a
/// `tokenizer.json`'s post-processor's, or, of a CLIP pair, which ships none,
/// its config's `bos_token` and `eos_token`, with which `CLIPTokenizer`
/// always wraps.
fn wraps(dir: &Path, paths: &[String]) -> (Option<String>, Option<String>) {
    if let [file] = paths {
        let post = &json(&dir.join(file))["post_processor"];
        if post["type"] == "ByteLevel" {
            return (None, None);
        }
        assert_eq!(post["type"], "TemplateProcessing", "{}", dir.display());
        let single = post["single"].as_array().expect("a template of one text");
        let text = (single.iter().position(|p| !p["Sequence"].is_null())).expect("the text");
        let spelled = |part: &[Value]| {
            assert!(part.len() <= 1, "{}: one token a side", dir.display());
            part.first().map(|p| {
                p["SpecialToken"]["id"]
                    .as_str()
                    .expect("a token")
                    .to_string()
            })
        };
        return (spelled(&single[..text]), spelled(&single[text + 1..]));
    }
    let config = json(&dir.join("tokenizer_config.json"));
    assert_eq!(config["tokenizer_class"], "CLIPTokenizer");
    let token = |key: &str| {
        let t = &config[key];
        Some(
            t.as_str()
                .or(t["content"].as_str())
                .expect("a token")
                .to_string(),
        )
    };
    (token("bos_token"), token("eos_token"))
}

#[test]
#[ignore = "reads releases' tokenizers from the end-to-end cache"]
fn each_text_encoder_s_tokenizer_reads_its_release_s_file() {
    let home = PathBuf::from(std::env::var_os("HOME").expect("a home"));
    for (entry, field, folder, release) in RELEASED {
        let (spec, paths) = files(&opened(entry), entry, field, folder);
        let dir = home.join(".cache/pie-e2e/sources").join(release);
        match &paths[..] {
            [file] => Tokenizer::from_spec_file(&spec, &dir.join(file)),
            [vocab, merges] => {
                Tokenizer::from_spec_pair(&spec, &dir.join(vocab), &dir.join(merges))
            }
            _ => unreachable!("one file or a pair"),
        }
        .unwrap_or_else(|e| panic!("{entry}'s `{field}` against {}: {e:#}", dir.display()));
        let stated = |role: &str| spec.roles.get(role).cloned();
        assert_eq!(
            (stated("bos"), stated("eos")),
            wraps(&dir, &paths),
            "{entry}'s `{field}` wraps as {} does",
            dir.display()
        );
    }
}

#[test]
fn each_encoder_s_tokenizer_is_read_from_its_release_s_folder() {
    for (entry, field, folder, _) in RELEASED {
        files(&opened(entry), entry, field, folder);
    }
}

/// A miniature has no encoder, or one that embeds too few rows to spell the
/// release's pieces.
#[test]
fn a_miniature_states_no_tokenizer() {
    for entry in [
        "z_image_mini.poem",
        "flux1_mini.poem",
        "sd15_mini.poem",
        "sd35_mini.poem",
        "sdxl_mini.poem",
        "hunyuan_video_mini.poem",
        "wan22_mini_nano.poem",
    ] {
        assert!(opened(entry).tokenizers().is_empty(), "{entry}");
    }
}
