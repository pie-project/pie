//! Each Qwen 2.5, 3, 3 MoE, 3 Embedding, 4, Ternary-Bonsai and DeepSeek-V4
//! entry states the driver its turns run by and the knobs its release's chat
//! template calls for (`drivers/chatml/tests/golden` holds the chatml driver
//! to those templates); one no driver serves states none.

use serde_json::{Value, json};

#[test]
fn every_qwen_text_and_deepseek4_entry_states_its_driver() {
    let qwen = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
    let coding =
        "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.";
    let qwen25 = json!({"thinks": false, "tools": "json", "reasoning_effort": false, "trims": false,
        "default_system": qwen, "default_tools_system": qwen});
    let qwen3 = json!({"preserve_thinking": false, "tools": "json", "reasoning_effort": false, "think_cue": false, "trims": false});
    let qwen3_2507 =
        json!({"thinks": false, "tools": "json", "reasoning_effort": false, "trims": false});
    let coder = json!({"thinks": false, "tools": "coder", "reasoning_effort": false, "trims": false,
        "default_tools_system": coding});
    let qwen38 = json!({"preserve_thinking": true, "tools": "xml", "reasoning_effort": true, "think_cue": true});
    let deepseek = json!({"think_cue": "switch", "think_default": true, "tools": "none"});
    let chatml = |args: &Value| Some(("chatml".to_string(), args.clone()));
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let source = poem::star::Source::dir(&models);
    let mut seen = 0;
    for file in std::fs::read_dir(&models).unwrap() {
        let name = file.unwrap().file_name().into_string().unwrap();
        let Some(entry) = name.strip_suffix(".poem") else {
            continue;
        };
        let want = match entry {
            // Older packages, and families other tests hold.
            "qwen3_moe" | "qwen3_embed" | "qwen3_vl" | "qwen3_asr" | "qwen3_tts" => continue,
            // They hear, speak or see.
            e if ["qwen3_asr_", "qwen3_tts_", "qwen3_vl_", "qwen25_vl_"]
                .iter()
                .any(|family| e.starts_with(family)) =>
            {
                continue;
            }
            "qwen25_vl" | "qwen3_next_80b_a3b" | "qwen3_next_80b_a3b_mini" => continue,
            e if ["qwen3_asr_", "qwen3_tts_", "qwen3_vl_", "qwen25_vl_"]
                .iter()
                .any(|family| e.starts_with(family)) =>
            {
                continue;
            }
            // DeepSeek's turns over Qwen 2.5's graph.
            "r1_distill_qwen_1p5b" => Some((
                "deepseek".to_string(),
                json!({"think_cue": "open", "tools": "none"}),
            )),
            // No chat model; logits.
            "deepseek_v4_base" => None,
            e if e.starts_with("qwen3_reranker_") => None,
            e if e.starts_with("qwen4_") => Some(("qwen4".to_string(), json!({}))),
            e if e.starts_with("qwen3_embed") => Some(("embed".to_string(), json!({}))),
            e if e.starts_with("qwen3_coder_") => chatml(&coder),
            e if e.starts_with("qwen25_") => chatml(&qwen25),
            e if e.starts_with("qwen3_") && e.contains("_2507") => chatml(&qwen3_2507),
            e if e.starts_with("qwen3_") => chatml(&qwen3),
            e if e.starts_with("qwen36_27b_bonsai_") => chatml(&qwen38),
            e if e.starts_with("qwen38_flash_next") => chatml(&qwen38),
            e if e.starts_with("deepseek_v4") => Some(("deepseek".to_string(), deepseek.clone())),
            _ => continue,
        };
        let program = poem::star::Program::open(&source, &name)
            .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"));
        assert_eq!(program.driver(), want, "`{entry}`");
        seen += 1;
    }
    assert_eq!(seen, 49, "an entry is added or gone: say what drives it");
}
