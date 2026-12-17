//! Every entry either has its lines in `drivers/README.md`'s table, the
//! driver and `driver_args` an operator states for it, or is listed here with
//! why it has none. A new entry is in neither until someone says which.

use std::collections::BTreeSet;
use std::path::Path;

/// Entries that answer no chat or completion: they embed, hear, speak, see,
/// draw, rank or forecast, or are encoders.
const NO_TEXT: &[&str] = &[
    "bart(size=bart_base)",
    "bart(size=bart_large)",
    "bart(size=mini)",
    "xlm_roberta(size=bge_reranker_v2_m3)",
    "chatterbox_0p5b",
    "chatterbox_mini",
    "chronos(size=chronos_bolt_base)",
    "chronos(size=chronos_bolt_mini)",
    "chronos(size=chronos_bolt_small)",
    "chronos(size=chronos_bolt_tiny)",
    "chronos(size=mini)",
    "clip(size=mini)",
    "clip(size=clip_vit_base_patch32)",
    "clip(size=clip_vit_large_patch14)",
    "clip(size=clip_vit_large_patch14_336)",
    "cohere_transcribe",
    "convnext_base",
    "convnext_large",
    "convnext_mini",
    "convnext_small",
    "convnext_tiny",
    "csm_1b",
    "csm_mini",
    "depth_anything2_mini",
    "depth_anything_v2_base",
    "depth_anything_v2_large",
    "depth_anything_v2_small",
    "dino2_mini",
    "dino3_mini",
    "dinov2_base",
    "dinov2_large",
    "dinov2_with_registers_base",
    "dinov2_with_registers_giant",
    "dinov2_with_registers_large",
    "dinov2_with_registers_small",
    "dinov3_vit_base_patch16",
    "dinov3_vit_giant_patch16",
    "dinov3_vit_large_patch16",
    "dinov3_vit_small_patch16",
    "esm2(size=mini)",
    "esm2(size=esm2_t12_35m)",
    "esm2(size=esm2_t30_150m)",
    "esm2(size=esm2_t33_650m)",
    "esm2(size=esm2_t36_3b)",
    "esm_c(size=mini)",
    "esm_c(size=esmc_300m)",
    "esm_c(size=esmc_600m)",
    "f5_tts_base",
    "f5_tts_mini",
    "fish_drama3_35b_a3b",
    "fish_drama3_mini",
    "t5(size=flan_t5_base)",
    "t5(size=flan_t5_large)",
    "t5(size=flan_t5_xl)",
    "t5(size=flan_t5_xxl)",
    "florence2",
    "flux1_mini",
    "flux3_klein",
    "flux3_klein_mini",
    "gemma4_diffusion_26b_a4b",
    "granite_docling",
    "hunyuan_video_13b",
    "hunyuan_video_mini",
    "hunyuanimage3_80b_a13b",
    "hunyuanimage3_mini",
    "kandinsky_imagesr_2p0",
    "kandinsky_imagesr_2p0_mini",
    "kokoro_82m",
    "kokoro_mini",
    "ltx25",
    "ltx25_mini",
    "mimi_24khz",
    "mimi_mini",
    "minimax_h3",
    "moondream2",
    "moonshine",
    "nemotron_asr",
    "omnivoice_0p6b",
    "omnivoice_mini",
    "owl2_mini",
    "owlv2_base_patch16_ensemble",
    "owlv2_large_patch14_ensemble",
    "parakeet",
    "pi0",
    "qwen3_asr",
    "qwen3_embed(size=qwen3_reranker_0p6b)",
    "qwen3_embed(size=qwen3_reranker_4b)",
    "qwen3_embed(size=qwen3_reranker_8b)",
    "qwen3_tts",
    "sam2_mini",
    "sam2p1_hiera_base_plus",
    "sam2p1_hiera_large",
    "sam2p1_hiera_small",
    "sam2p1_hiera_tiny",
    "sd15_base",
    "sd15_mini",
    "sd35_large",
    "sd35_medium",
    "sd35_mini",
    "sdxl_base_1p0",
    "sdxl_mini",
    "siglip2(size=siglip2_base_patch16_224)",
    "siglip2(size=mini)",
    "siglip2(size=siglip2_so400m_patch14_384)",
    "siglip2(size=siglip_so400m_patch14_384)",
    "smolvla",
    "stable_audio_mini",
    "stable_audio_open_1p0",
    "t5(size=mini)",
    "timesfm2(size=mini)",
    "timesfm2(size=timesfm_2p0_500m)",
    "timesfm2(size=timesfm_2p5_200m)",
    "t5(size=umt5_xxl)",
    "unlimited_ocr",
    "vggt_1b",
    "vggt_mini",
    "vit_base_patch16_224",
    "vit_huge_patch14_224",
    "vit_large_patch16_224",
    "vit_mini",
    "vjepa2_mini",
    "vjepa2_vitg_fpc64_256",
    "vjepa2_vitl_fpc64_256",
    "voxcpm2_2b",
    "voxcpm2_mini",
    "wan21_t2v_1p3b",
    "wan22_mini_d128",
    "wan22_mini_nano",
    "wan22_t2v_a14b",
    "wan22_ti2v_5b",
    "wav2vec2",
    "whisper",
    "z_image_mini",
    "zonos3_mini",
    "zonos3_sim",
];

/// Entries of no release, or whose release's template was never read: a
/// miniature or fixture of no tokenizer, a base of no public release.
const NO_TEMPLATE: &[&str] = &[
    "deepseek3(size=v3_mini)",
    "deepseek3(size=v3p2_mini)",
    "deepseek4(size=v4_base)",
    "ergo_mini",
    "ernie55_flash_mini",
    "gigachat4(size=mini)",
    "glm5(size=a12b)",
    "infix_v1_mini",
    "kimi_k3(size=k3_fixture)",
    "kimi_k3(size=k3_tiny)",
];

/// Speech models whose release has no text chat. An operator can still state
/// `driver = "chatml"`, `driver_args = { format = "qwen35" }` to talk to one as
/// text.
const SPEECH: &[&str] = &["haru_4b", "haru_4b_mini"];

/// Waiting for the `atem` driver, which writes the Muse releases' turns.
const WAITING_FOR_ATEM: &[&str] = &["muse_glimmer", "muse_spark"];

fn root() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

/// The entries of `models/`: the files that bind `MODEL`, and the families
/// that define `def model(`, each by its stem.
fn entries() -> BTreeSet<String> {
    let dir = root().join("models");
    std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|file| {
            let path = file.unwrap().path();
            let name = path
                .file_name()?
                .to_str()?
                .strip_suffix(".poem")?
                .to_string();
            let text = std::fs::read_to_string(&path).ok()?;
            text.lines()
                .any(|line| line.starts_with("MODEL = ") || line.starts_with("def model("))
                .then_some(name)
        })
        .collect()
}

/// The table's rows: entry, driver and `driver_args`' line, if any.
fn table() -> Vec<(String, String, Option<String>)> {
    let text = std::fs::read_to_string(root().join("drivers/README.md")).unwrap();
    let cell = |c: &str| c.trim().trim_matches('`').to_string();
    text.lines()
        .filter(|line| line.starts_with("| `"))
        .map(|line| {
            let cells: Vec<&str> = line.trim_matches('|').split(" | ").collect();
            assert_eq!(cells.len(), 3, "{line}");
            let driver = cell(cells[1]);
            let driver = driver
                .strip_prefix("driver = \"")
                .and_then(|d| d.strip_suffix('"'));
            let args = Some(cell(cells[2])).filter(|args| !args.is_empty());
            (cell(cells[0]), driver.expect(line).to_string(), args)
        })
        .collect()
}

#[test]
fn every_entry_that_generates_text_has_a_driver_or_a_reason() {
    let entries = entries();
    let table = table();
    let mut said = BTreeSet::new();
    let mut rows = BTreeSet::new();
    for (entry, driver, args) in &table {
        // A family's row names it, or one of its sizes (`lfm2_moe(size=8b_a1b)`).
        let stem = entry
            .split_once('(')
            .map_or(entry.as_str(), |(stem, _)| stem);
        assert!(entries.contains(stem), "the table's `{entry}` is no entry");
        assert!(rows.insert(entry.clone()), "`{entry}` has two rows");
        said.insert(stem.to_string());
        assert!(
            root()
                .join("drivers")
                .join(driver)
                .join("Cargo.toml")
                .exists(),
            "`{entry}`: there is no driver `{driver}`"
        );
        if let Some(args) = args {
            assert!(
                args.starts_with("driver_args = { ") && args.ends_with(" }"),
                "`{entry}`: {args}"
            );
        }
    }
    for list in [NO_TEXT, NO_TEMPLATE, SPEECH, WAITING_FOR_ATEM] {
        for entry in list {
            // A list names an entry, or one of a family's sizes (`glm5(size=a12b)`).
            let stem = entry.split_once('(').map_or(*entry, |(stem, _)| stem);
            assert!(entries.contains(stem), "the list's `{entry}` is no entry");
            assert!(rows.insert(entry.to_string()), "`{entry}` is listed twice");
            said.insert(stem.to_string());
        }
    }
    let unsaid: Vec<_> = entries.difference(&said).collect();
    assert!(
        unsaid.is_empty(),
        "say what serves these, in drivers/README.md or a list here: {unsaid:?}"
    );
}
