//! A program stating the latent driver gives it what it runs on: a latent space, the
//! `schedule` reading, a prompt one tokenizer's `text` rows or what its conditions make of it,
//! and a denoiser that reads nothing the driver does not bind (`drivers/latent`).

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
const SERVED: [&str; 14] = [
    "flux1_dev.poem",
    "flux1_schnell.poem",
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

/// Those that state none: a prompt read under tokenizers no condition states, a conditioning the
/// driver does not bind or does not meet, a clip, sound denoised beside the picture, no text
/// encoder or tokenizer, or a canvas in the language model's own lane.
const APART: [&str; 20] = [
    "flux1_mini.poem",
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
    Program::open(&Source::dir(crate::programs::models()), entry)
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"))
}

/// The inputs `entry` reads that the driver neither binds, nor makes as its conditions state,
/// nor leaves to another lane.
fn unbound(entry: &str, program: &Program) -> BTreeSet<String> {
    let trace = program
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    let made: BTreeSet<String> = program.conditions().into_iter().map(|(i, _)| i).collect();
    (trace.inputs.iter().map(|i| i.name.clone()))
        .filter(|n| !BOUND.contains(&n.as_str()) && !ELSEWHERE.contains(&n.as_str()))
        .filter(|n| !made.contains(n))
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
        let trace = program
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        let reads = |reading: &str| {
            (trace.facts.check("reading", reading)).unwrap_or_else(|e| panic!("{entry}: {e}"));
        };
        let conditions = program.conditions();
        if conditions.is_empty() {
            assert_eq!(program.tokenizers().len(), 1, "{entry}: one tokenizer");
            reads("text");
        }
        stated_as_it_has(entry, &program);
        for reading in ["denoise", "vae.decode", "schedule"] {
            reads(reading);
        }
        assert_eq!(unbound(entry, &program), BTreeSet::new(), "{entry}");
    }
}

/// `entry`'s conditions, each encoding a reading's output in a tokenizer the program states,
/// for an input its denoiser reads.
fn stated_as_it_has(entry: &str, program: &Program) {
    let trace = program
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    for (input, condition) in program.conditions() {
        assert!(
            trace.inputs.iter().any(|i| i.name == input),
            "{entry}: `{input}` is no input"
        );
        for encoding in condition.blocks.iter().flatten() {
            (trace.facts.check("reading", &encoding.reading))
                .unwrap_or_else(|e| panic!("{entry}: {e}"));
            assert!(
                trace.outputs.iter().any(|o| o.name == encoding.output),
                "{entry}: no output `{}`",
                encoding.output
            );
            assert!(
                program.tokenizers().contains_key(&encoding.tokenizer),
                "{entry}: no tokenizer `{}`",
                encoding.tokenizer
            );
        }
    }
}

#[test]
fn each_program_stating_conditions_names_what_it_has() {
    let dir = crate::programs::models();
    let mut stating = Vec::new();
    for file in std::fs::read_dir(&dir).expect("the models") {
        let name = file
            .expect("an entry")
            .file_name()
            .into_string()
            .expect("UTF-8");
        if !name.ends_with(".poem") {
            continue;
        }
        let Ok(program) = Program::open(&Source::dir(&dir), &name) else {
            continue;
        };
        if !program.conditions().is_empty() {
            stated_as_it_has(&name, &program);
            stating.push(name);
        }
    }
    stating.sort();
    assert_eq!(stating, ["flux1_dev.poem", "flux1_schnell.poem"]);
}

#[test]
fn a_program_the_latent_driver_cannot_serve_states_none() {
    for entry in APART {
        assert_eq!(opened(entry).driver(), None, "{entry}");
    }
    // FLUX.1's miniature reads no text: its `pooled` is made of a prompt
    // only where its conditions say how.
    let flux1 = "flux1_mini.poem";
    let program = opened(flux1);
    assert!(program.conditions().is_empty());
    assert!(unbound(flux1, &program).contains("pooled"));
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
    // None stated: the prompt alone.
    let prompt = args
        .get("prompt")
        .map_or("{}", |p| p.as_str().expect("a pattern"));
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

#[test]
#[ignore = "reads FLUX.1's tokenizers from FLUX1_TOKENIZERS, its release's layout"]
fn flux1_s_tokenizers_spell_a_prompt_as_its_release_s_pipeline_does() {
    let dir = std::path::PathBuf::from(std::env::var_os("FLUX1_TOKENIZERS").expect("a folder"));
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../drivers/latent/tests/golden/flux1.json");
    let goldens: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("the goldens")).expect("JSON");
    for entry in ["flux1_dev.poem", "flux1_schnell.poem"] {
        let program = opened(entry);
        let tokenizers = program.tokenizers();
        // Each read from the first file its program states for it.
        let read = |field: &str, golden: &str| {
            let (spec, candidates) = &tokenizers[field];
            let tokenizer = match candidates[0].split_once('+') {
                Some((vocab, merges)) => {
                    tokenizer::Tokenizer::from_spec_pair(spec, &dir.join(vocab), &dir.join(merges))
                }
                None => tokenizer::Tokenizer::from_spec_file(spec, &dir.join(&candidates[0])),
            }
            .unwrap_or_else(|e| panic!("{entry}: {field}: {e:#}"));
            let bos = spec.roles.get("bos").map(|bos| tokenizer.encode(bos));
            for case in goldens["flux1"].as_array().expect("cases") {
                let prompt = case["prompt"].as_str().expect("a prompt");
                let mut ids = bos.clone().unwrap_or_default();
                ids.extend(tokenizer.encode(prompt));
                ids.extend(
                    spec.roles
                        .get("eos")
                        .map(|eos| tokenizer.encode(eos))
                        .unwrap_or_default(),
                );
                let want: Vec<u32> = serde_json::from_value(case[golden].clone()).expect("ids");
                assert_eq!(ids, want, "{entry}: {field}: {prompt:?}");
            }
        };
        read("tokenizer", "clip");
        read("tokenizer_2", "t5");
    }
}
