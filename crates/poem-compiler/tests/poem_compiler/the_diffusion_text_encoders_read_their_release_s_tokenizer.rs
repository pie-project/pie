//! Each diffusion program's text encoder states the tokenizer its release
//! ships, read and verified from that release's `tokenizer.json` where the
//! end-to-end cache holds it (`~/.cache/pie-e2e/sources/<org>--<repo>/`).

use std::path::PathBuf;

/// Each entry, the release whose tokenizer it states, and the path under
/// the release its program reads it from.
const RELEASED: [(&str, &str, &str); 6] = [
    (
        "z_image_turbo.poem",
        "Tongyi-MAI--Z-Image-Turbo",
        "tokenizer/tokenizer.json",
    ),
    (
        "p_image_oss.poem",
        "PrunaAI--P-Image-OSS",
        "tokenizer/tokenizer.json",
    ),
    (
        "qwen_image_2p1.poem",
        "Qwen--Qwen-Image-2.1",
        "processor/tokenizer.json",
    ),
    (
        "hunyuan_video_13b.poem",
        "hunyuanvideo-community--HunyuanVideo",
        "tokenizer/tokenizer.json",
    ),
    (
        "ltx25.poem",
        "Lightricks--LTX-2",
        "tokenizer/tokenizer.json",
    ),
    // FLUX.3 [klein]'s and Krea-2's releases are gated; their encoder is
    // Qwen3-VL's, whose own release ships the same file.
    (
        "flux3_klein.poem",
        "Qwen--Qwen3-VL-8B-Instruct",
        "tokenizer.json",
    ),
];

fn cached(release: &str, path: &str) -> PathBuf {
    let home = std::env::var_os("HOME").expect("a home");
    PathBuf::from(home)
        .join(".cache/pie-e2e/sources")
        .join(release)
        .join(path)
}

#[test]
#[ignore = "reads releases' tokenizers from the end-to-end cache"]
fn each_text_encoder_s_tokenizer_reads_its_release_s_file() {
    for (entry, release, path) in RELEASED {
        let program = poem::star::Program::open(
            &poem::star::Source::dir(crate::equivalence::models()),
            entry,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let spec = &program.tokenizers()["tokenizer"].0;
        let file = cached(release, path);
        tokenizer::Tokenizer::from_spec_file(spec, &file)
            .unwrap_or_else(|e| panic!("{entry} against {}: {e:#}", file.display()));
    }
}

#[test]
fn a_miniature_without_its_encoder_states_no_tokenizer() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "z_image_mini.poem",
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(program.tokenizers().is_empty());
}
