//! Each latent format writes a prompt as its release's pipeline does
//! (`drivers/latent/tests/golden/prompts.json`), after the `bos` a tokenizer
//! states.

use compat::formats::latent::of_args;
use serde_json::{Value, json};

#[test]
fn each_format_writes_a_prompt_as_its_releases_pipeline_does() {
    let goldens: Value =
        serde_json::from_str(include_str!("../../latent/tests/golden/prompts.json")).unwrap();
    for (format, release, bos) in [
        ("flux2", "flux2-dev", "<s>"),
        ("flux2_klein", "flux2-klein", ""),
        ("krea2", "krea-2", ""),
        ("qwen_image", "qwen-image-2.1", ""),
        ("z_image", "z-image", ""),
        ("plain", "p-image", ""),
    ] {
        let template = of_args(&json!({ "format": format })).unwrap();
        let cases = goldens[release].as_array().unwrap();
        assert!(cases.len() >= 3, "{release}");
        for case in cases {
            let written = template.pieces(case["prompt"].as_str().unwrap()).text();
            assert_eq!(format!("{bos}{written}"), case["text"], "{format}");
            assert_eq!(u64::from(template.drop), case["drop"], "{format}");
        }
    }
}
