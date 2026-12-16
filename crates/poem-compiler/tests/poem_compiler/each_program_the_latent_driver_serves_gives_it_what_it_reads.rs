//! A program stating the latent driver gives it what it runs on: a latent space, one
//! tokenizer, the `text` and `schedule` readings, and a denoiser that reads nothing the driver
//! does not bind (`drivers/latent`).

use std::collections::BTreeSet;

use poem::facts::FactValue;
use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;

/// What the driver binds of a denoiser's lanes.
const BOUND: [&str; 6] = [
    "latents",
    "timestep",
    "target_timestep",
    "guidance",
    "context",
    "length",
];

/// What the lanes the driver denoises by never read: the `schedule` reading's, `vae.encode`'s,
/// the `given` positions' and a `reference` picture's.
const ELSEWHERE: [&str; 5] = ["steps", "latent_cells", "pixels", "positions", "reference"];

/// The programs of the diffusion families that state the driver.
const SERVED: [&str; 12] = [
    "flux2_dev.poem",
    "flux2_klein_4b.poem",
    "flux2_klein_9b.poem",
    "flux2_mini.poem",
    "flux2_mini_gqa.poem",
    "krea2_mini.poem",
    "krea_2.poem",
    "p_image_mini.poem",
    "p_image_oss.poem",
    "qwen_image_2p1.poem",
    "qwen_image_2p1_mini.poem",
    "z_image_turbo.poem",
];

/// Each served release and its prompts as its own pipeline writes them
/// (`tests/drivers/latent_goldens.py`).
const GOLDENS: [(&str, &str, &str); 7] = [
    (
        "flux2_dev.poem",
        "flux2-dev",
        "mistralai--Mistral-Small-3.1-24B-Instruct-2503",
    ),
    (
        "flux2_klein_4b.poem",
        "flux2-klein",
        "black-forest-labs--FLUX.2-klein-4B/tokenizer",
    ),
    (
        "flux2_klein_9b.poem",
        "flux2-klein",
        "black-forest-labs--FLUX.2-klein-4B/tokenizer",
    ),
    ("krea_2.poem", "krea-2", "Qwen--Qwen3-VL-8B-Instruct"),
    (
        "p_image_oss.poem",
        "p-image",
        "PrunaAI--P-Image-OSS/tokenizer",
    ),
    (
        "qwen_image_2p1.poem",
        "qwen-image-2.1",
        "Qwen--Qwen-Image-2.1/processor",
    ),
    (
        "z_image_turbo.poem",
        "z-image",
        "Tongyi-MAI--Z-Image-Turbo/tokenizer",
    ),
];

/// Those that state none: a prompt read under two tokenizers or more, a conditioning the driver
/// does not bind or does not meet, a clip, sound denoised beside the picture, no text encoder, or a canvas in the
/// language model's own lane.
const APART: [&str; 22] = [
    "flux1_dev.poem",
    "flux1_mini.poem",
    "flux1_schnell.poem",
    "flux3_klein.poem",
    "flux3_klein_mini.poem",
    "hunyuan_video_13b.poem",
    "hunyuan_video_mini.poem",
    "hunyuanimage3_80b_a13b.poem",
    "hunyuanimage3_mini.poem",
    "kandinsky_imagesr_2p0.poem",
    "kandinsky_imagesr_2p0_mini.poem",
    "ltx25.poem",
    "ltx25_mini.poem",
    "sd15_base.poem",
    "sd35_large.poem",
    "sdxl_base_1p0.poem",
    "wan21_t2v_1p3b.poem",
    "wan22_mini_d128.poem",
    "wan22_mini_nano.poem",
    "wan22_t2v_a14b.poem",
    "wan22_ti2v_5b.poem",
    "z_image_mini.poem",
];

fn opened(entry: &str) -> Program {
    Program::open(&Source::dir(crate::equivalence::models()), entry)
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"))
}

/// The inputs `entry` reads that the driver neither binds nor leaves to another lane.
fn unbound(entry: &str, program: &Program) -> BTreeSet<String> {
    let trace = program
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    (trace.inputs.iter().map(|i| i.name.clone()))
        .filter(|n| !BOUND.contains(&n.as_str()) && !ELSEWHERE.contains(&n.as_str()))
        .collect()
}

#[test]
fn a_program_stating_the_latent_driver_gives_it_what_it_reads() {
    for entry in SERVED {
        let program = opened(entry);
        template(entry, &program);
        let facts = program.stated_facts();
        for fact in ["channels", "spatial_compression", "first_frames"] {
            let name = format!("latent.{fact}");
            assert!(
                matches!(
                    facts.iter().find(|(n, _)| *n == name),
                    Some((_, FactValue::Int(1..)))
                ),
                "{entry}: no `{name}`"
            );
        }
        assert!(
            facts.contains(&("latent.temporal_compression".into(), FactValue::Int(1))),
            "{entry} draws pictures"
        );
        assert_eq!(program.tokenizers().len(), 1, "{entry}: one tokenizer");
        let trace = program
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        for reading in ["text", "denoise", "vae.decode", "schedule"] {
            trace
                .facts
                .check("reading", reading)
                .unwrap_or_else(|e| panic!("{entry}: {e}"));
        }
        assert_eq!(unbound(entry, &program), BTreeSet::new(), "{entry}");
    }
}

#[test]
fn a_program_the_latent_driver_cannot_serve_states_none() {
    for entry in APART {
        assert_eq!(opened(entry).driver(), None, "{entry}");
    }
    // The input that keeps FLUX.1 from it is one it would refuse.
    let flux1 = "flux1_mini.poem";
    let unbound = unbound(flux1, &opened(flux1));
    assert!(unbound.contains("pooled"), "{unbound:?}");
}

/// What `entry` states the driver writes before a prompt and after it, and
/// how many of the encoder's leading rows it cuts.
fn template(entry: &str, program: &Program) -> (String, String, u64) {
    let (driver, args) = (program.driver()).unwrap_or_else(|| panic!("{entry} states none"));
    assert_eq!(driver, "latent", "{entry}");
    let args = args.as_object().expect("a table");
    for key in args.keys() {
        assert!(["prompt", "drop"].contains(&key.as_str()), "{entry}: {key}");
    }
    let prompt = args["prompt"].as_str().expect("a pattern");
    let (before, after) = prompt.split_once("{}").expect("a place for the prompt");
    assert!(!after.contains("{}"), "{entry}: one place");
    let drop = args.get("drop").map_or(0, |n| n.as_u64().expect("a count"));
    (before.into(), after.into(), drop)
}

fn goldens() -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../drivers/latent/tests/golden/prompts.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("the goldens")).expect("JSON")
}

#[test]
fn each_program_writes_a_prompt_as_its_release_s_pipeline_does() {
    let goldens = goldens();
    for (entry, name, _) in GOLDENS {
        let program = opened(entry);
        let (before, after, drop) = template(entry, &program);
        // A `bos` the tokenizer states is the driver's to put first.
        let spec = &program.tokenizers()["tokenizer"].0;
        let bos = spec.roles.get("bos").cloned().unwrap_or_default();
        let cases = goldens[name].as_array().expect("cases");
        assert!(cases.len() >= 3, "{name}");
        for case in cases {
            let prompt = case["prompt"].as_str().expect("a prompt");
            assert_eq!(
                format!("{bos}{before}{prompt}{after}"),
                case["text"].as_str().expect("its text"),
                "{entry}"
            );
            assert_eq!(drop, case["drop"].as_u64().expect("a count"), "{entry}");
        }
    }
}

#[test]
#[ignore = "reads releases' tokenizers from the end-to-end cache"]
fn each_program_s_tokenizer_encodes_a_prompt_as_its_release_s_pipeline_does() {
    let goldens = goldens();
    let home = std::path::PathBuf::from(std::env::var_os("HOME").expect("a home"));
    for (entry, name, release) in GOLDENS {
        let program = opened(entry);
        let spec = &program.tokenizers()["tokenizer"].0;
        let file = (home.join(".cache/pie-e2e/sources").join(release)).join("tokenizer.json");
        let tokenizer = tokenizer::Tokenizer::from_spec_file(spec, &file)
            .unwrap_or_else(|e| panic!("{entry}: {}: {e:#}", file.display()));
        for case in goldens[name].as_array().expect("cases") {
            let text = case["text"].as_str().expect("its text");
            let want: Vec<u32> = serde_json::from_value(case["tokens"].clone()).expect("tokens");
            assert_eq!(tokenizer.encode(text), want, "{entry}: {text:?}");
        }
    }
}
