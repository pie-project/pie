//! A checkpoint nothing named an entry for (`identify_entry`): read by the
//! one entry that finds every weight it needs at the shapes it states. Two
//! releases stored alike are refused, listed, unless the release's
//! configuration or tokenizer tells them apart; so is a checkpoint no entry reads, the nearest named.

use std::collections::BTreeMap;

use poem::star::{Fit, Program, Shelf};
use poem_compiler::catalog::{Deployment, entries};
use poem_compiler::identify::{Unidentified, identify_entry};
use poem_ir::Platform;

use crate::equivalence::deepseek3::{Deepseek3Layout, V32_MINI, deepseek3_checkpoint};
use crate::equivalence::gemma::{GgufKv, listed_gguf, write_gguf};
use crate::equivalence::glm5::{GLM53_MINI, Glm5Layout, glm5_checkpoint};
use crate::equivalence::nanbeige4::{nanbeige4_checkpoint, nanbeige43_3b};
use crate::equivalence::qwen::{Qwen, QwenLayout, qwen_checkpoint};
use crate::equivalence::{
    Layout, Qwen35, Scratch, added_tokens, models, qwen35_checkpoint, qwen35_checkpoint_with,
};
use crate::every_qwen35_entry_is_served_as_pinned::PINS;

/// The entries whose releases are stored alike, at one shape: Qwen 3.6's and
/// Qwen 3.8's 27B, Qwen 3.5's and Qwen 3.6's 35B-A3B, and Qwen 3.5's
/// 397B-A17B and Ornith 1.5.
const TWINS: [&[&str]; 4] = [
    &["qwen36_27b", "qwen38_27b"],
    &["qwen36_27b_mini", "qwen38_27b_mini"],
    &["qwen35(size=a3b)", "qwen36_35b_a3b"],
    &["ornith15_397b", "qwen35(size=397b_a17b)"],
];

/// The programs Qwen 3.5's entry makes of its sizes' arguments, beside the
/// entries taking none: what a host that names no arguments chooses among.
const QWEN35_SIZES: [&str; 10] = [
    "qwen35(size=tiny)",
    "qwen35(size=d0p8b)",
    "qwen35(size=d2b)",
    "qwen35(size=d3b)",
    "qwen35(size=d4b)",
    "qwen35(size=d9b)",
    "qwen35(size=a3b)",
    "qwen35(size=122b_a10b)",
    "qwen35(experts=16,layers=8,size=122b_a10b,vision=false)",
    "qwen35(size=397b_a17b)",
];

/// The programs a checkpoint is identified among, in order: each entry
/// taking no arguments, and in Qwen 3.5's place each of [`QWEN35_SIZES`].
fn candidates() -> Vec<String> {
    (entries().iter())
        .flat_map(|stem| match stem.as_str() {
            "qwen35" => QWEN35_SIZES.map(str::to_string).to_vec(),
            _ => vec![stem.clone()],
        })
        .collect()
}

fn identified(
    dir: &Scratch,
    src: &ztensor::Source,
    released: Option<BTreeMap<String, u32>>,
) -> Result<Deployment, Unidentified> {
    let metadata = checkpoint::file::read::parse_metadata(dir.path()).unwrap();
    let source = poem::star::Source::dir(models());
    let spellings = candidates();
    let programs = spellings.iter().map(|spelling| {
        let program = poem_compiler::catalog::open_spelled(&source, spelling)
            .unwrap_or_else(|e| panic!("`{spelling}`: {e}"));
        (spelling.as_str(), program)
    });
    // A host loads the release's file by the entry's spec; here, the specials
    // the spec pins against the added tokens the release's spells.
    let ruled_out = |program: &Program| {
        released.as_ref().is_some_and(|ids| {
            program
                .tokenizers()
                .values()
                .any(|(spec, _)| spec.specials.iter().any(|(t, id)| ids.get(t) != Some(id)))
        })
    };
    identify_entry(programs, src, &metadata, ruled_out, Platform::Cuda).map(|found| found.served)
}

#[test]
#[ignore = "identifies each release-size checkpoint the pins store"]
fn every_stored_checkpoint_is_read_by_its_entry_or_listed_among_its_twins() {
    let mut wrong = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for pin in PINS.iter().filter(|p| p.target.is_none()) {
        // Identified among the sizes, drafting by none: the drafter a pin
        // names is its arguments', no checkpoint's.
        let spelled = pin.entry.trim_end_matches(".poem");
        let stem = match pin.drafter {
            Some(d) => spelled.replace(&format!("drafter={d},"), ""),
            None => spelled.to_string(),
        };
        if !seen.insert((
            stem.clone(),
            format!("{:?}", pin.layout),
            pin.parts,
            pin.drafter,
        )) {
            continue;
        }
        let dir = Scratch::new(&format!("identified-{}", pin.older));
        let src = qwen35_checkpoint(dir.path(), &pin.dims, pin.layout);
        let found = identified(&dir, &src, None);
        let says = match &found {
            Ok(served) => format!("`{}`", served.name),
            Err(why) => why.to_string(),
        };
        let right = match &found {
            Ok(served) => {
                served.name == stem
                    && served.deploy.parts
                        == (pin.parts.iter().filter(|p| **p != "mtp" && **p != "eagle"))
                            .copied()
                            .collect::<Vec<_>>()
            }
            Err(Unidentified::Several { entries }) => TWINS
                .iter()
                .any(|twins| twins.contains(&stem.as_str()) && entries.as_slice() == *twins),
            Err(Unidentified::None { .. }) => false,
        };
        if !right {
            wrong.push(format!("{}: {says}", pin.older));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The stored checkpoint of the pin standing for `older`.
fn stored(older: &str) -> (Scratch, ztensor::Source) {
    let pin = PINS.iter().find(|p| p.older == older).expect("a pin");
    let dir = Scratch::new(&format!("identify-{older}"));
    let src = qwen35_checkpoint(dir.path(), &pin.dims, pin.layout);
    (dir, src)
}

#[test]
fn a_miniature_and_a_small_size_are_read_by_their_entries() {
    for (older, entry) in [
        ("qwen35-tiny-u4g64-kv-bf16", "qwen35(size=tiny)"),
        ("qwen35-d0.8b-vision-mtp-bf16-kv-bf16", "qwen35(size=d0p8b)"),
        ("qwen35-d9b-mtp-bf16-kv-bf16", "qwen35(size=d9b)"),
        ("qwen36-35b-a3b-mini-u4g64-kv-bf16", "qwen36_35b_a3b_mini"),
    ] {
        let (dir, src) = stored(older);
        let served = identified(&dir, &src, None).unwrap_or_else(|e| panic!("{older}: {e}"));
        assert_eq!(served.name, entry);
    }
}

#[test]
fn releases_stored_alike_are_refused_by_name_unless_a_tokenizer_tells_them_apart() {
    let (dir, src) = stored("qwen38-27b-vision-mtp-bf16-kv-bf16");
    let why = identified(&dir, &src, None).map(|d| d.name).unwrap_err();
    assert_eq!(
        why,
        Unidentified::Several {
            entries: vec!["qwen36_27b".to_string(), "qwen38_27b".to_string()]
        }
    );
    let said = why.naming_each(|entry| format!("import --spec {entry}"));
    assert!(
        said.contains("`qwen36_27b`, `qwen38_27b`")
            && said.ends_with("name one:\n  import --spec qwen36_27b\n  import --spec qwen38_27b"),
        "{said}"
    );
    // Qwen 3.6's tokenizer spells none of the audio tokens Qwen 3.8 pins.
    let released = added_tokens("qwen35_added_tokens");
    let served = identified(&dir, &src, Some(released)).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(served.name, "qwen36_27b");
    // Qwen 3.8's spells every token Qwen 3.6 pins beside them: still two.
    let released = added_tokens("qwen38_tokenizer");
    assert!(matches!(
        identified(&dir, &src, Some(released)),
        Err(Unidentified::Several { .. })
    ));
}

const QWEN3_4B: Qwen = Qwen {
    vocab: 151_936,
    hidden: 2560,
    layers: 36,
    q_heads: 32,
    kv_heads: 8,
    head_dim: 128,
    inter: 9728,
    tied: true,
    biased: false,
    qk_norm: true,
    experts: None,
    mtp: false,
    prefix: "model.",
};

const QWEN3_30B_A3B: Qwen = Qwen {
    hidden: 2048,
    layers: 48,
    kv_heads: 4,
    inter: 768,
    tied: false,
    experts: Some(128),
    ..QWEN3_4B
};

const QWEN3_235B_A22B: Qwen = Qwen {
    hidden: 4096,
    layers: 94,
    q_heads: 64,
    inter: 1536,
    ..QWEN3_30B_A3B
};

/// The rope thetas the releases' config.json files state. Qwen3-Coder-30B's
/// file is 30B-A3B-Instruct-2507's word for word.
#[test]
fn releases_stored_alike_are_told_apart_by_the_theta_their_configuration_states() {
    use ztensor::format::cbor::Value;
    let map = |key: &str, value| Value::Map(vec![(Value::Text(key.into()), value)]);
    let a3b_2507: &[&str] = &["qwen3_30b_a3b_2507", "qwen3_coder_30b_a3b"];
    for (dims, layout, all, told) in [
        (
            QWEN3_4B,
            QwenLayout::Hf,
            &["qwen3_4b", "qwen3_4b_2507"][..],
            [
                (1_000_000, &["qwen3_4b"][..]),
                (5_000_000, &["qwen3_4b_2507"]),
            ],
        ),
        (
            QWEN3_30B_A3B,
            QwenLayout::MlxU4,
            &["qwen3_30b_a3b", "qwen3_30b_a3b_2507", "qwen3_coder_30b_a3b"],
            [(1_000_000, &["qwen3_30b_a3b"]), (10_000_000, a3b_2507)],
        ),
        (
            QWEN3_235B_A22B,
            QwenLayout::Hf,
            &["qwen3_235b_a22b", "qwen3_235b_a22b_2507"],
            [
                (1_000_000, &["qwen3_235b_a22b"]),
                (5_000_000, &["qwen3_235b_a22b_2507"]),
            ],
        ),
    ] {
        let dir = Scratch::new(&format!("identify-{}", all[0]));
        let read_by = |config: Option<Value>| {
            let src = qwen_checkpoint(dir.path(), &dims, layout);
            let src = match config {
                Some(config) => src.with_attribute("config", config),
                None => src,
            };
            match identified(&dir, &src, None) {
                Ok(served) => vec![served.name],
                Err(Unidentified::Several { entries }) => entries,
                Err(none) => panic!("{}: {none}", all[0]),
            }
        };
        assert_eq!(read_by(None), all, "no configuration rules none out");
        for (theta, entries) in told {
            let theta = || map("rope_theta", Value::Uint(theta));
            assert_eq!(read_by(Some(theta())), entries);
            // As Transformers 5 writes it.
            assert_eq!(read_by(Some(map("rope_parameters", theta()))), entries);
        }
    }
}

#[test]
fn an_entry_named_for_its_twin_s_release_is_refused_with_both_thetas() {
    use ztensor::format::cbor::Value;
    let dir = Scratch::new("named-twin");
    let src = qwen_checkpoint(dir.path(), &QWEN3_4B, QwenLayout::Hf).with_attribute(
        "config",
        Value::Map(vec![(
            Value::Text("rope_theta".into()),
            Value::Uint(5_000_000),
        )]),
    );
    let named = |entry: &str| {
        crate::equivalence::served(entry, &src)
            .unwrap_or_else(|e| panic!("{entry}: {}", e.0))
            .contract(&src, Platform::Cuda)
            .map(|_| ())
            .map_err(|why| why.to_string())
    };
    assert_eq!(named("qwen3_4b_2507.poem"), Ok(()));
    let why = named("qwen3_4b.poem").unwrap_err();
    assert!(
        why.contains("`rope_theta` as 5000000") && why.contains("built for 1000000"),
        "{why}"
    );
}

#[test]
fn an_entry_stating_no_tower_is_listed_where_the_checkpoint_holds_one() {
    // Qwen 3.5 35B-A3B's entry states no tower, and its release ships one:
    // Qwen 3.6's reading more of it is no word that it is Qwen 3.6's.
    let (dir, src) = stored("qwen36-35b-a3b-vision-bf16-kv-bf16");
    assert_eq!(
        identified(&dir, &src, None).map(|d| d.name).unwrap_err(),
        Unidentified::Several {
            entries: vec!["qwen35(size=a3b)".to_string(), "qwen36_35b_a3b".to_string()]
        }
    );
}

#[test]
fn no_other_family_s_format_recognizes_a_qwen_3_5_checkpoint() {
    let tiny = PINS
        .iter()
        .find(|p| p.entry == "qwen35(size=tiny).poem")
        .unwrap();
    for layout in [Layout::Hf, Layout::Mlx] {
        let dir = Scratch::new(&format!("recognized-{layout:?}"));
        let src = qwen35_checkpoint(dir.path(), &tiny.dims, layout);
        let mut shelf = Shelf::over(poem::star::Source::dir(models()));
        for stem in entries() {
            let program = shelf.open(&format!("{stem}.poem")).unwrap();
            let own = program.files().any(|f| f == "qwen35.poem");
            let foreign = matches!(program.fits(&src), Fit::Foreign);
            assert!(foreign || own, "{layout:?}: `{stem}`");
        }
    }
}

/// Names each family's release stores, those other families store too among
/// them, by the library its entries load, or the libraries of families that
/// store one set of names.
const RELEASES: &[(&str, &[&str])] = &[
    (
        "muse_glimmer",
        &[
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.self_attn.gate_proj.weight",
            "model.language_model.layers.0.mlp.gate_proj.weight",
            "lm_head.weight",
        ],
    ),
    (
        "muse_glimmer",
        &[
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "language_model.model.layers.0.self_attn.gate_proj.weight",
            "language_model.model.layers.0.mlp.gate_proj.weight",
            "language_model.lm_head.weight",
        ],
    ),
    (
        "muse_spark",
        &[
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.self_attn.gate_proj.weight",
            "model.language_model.layers.0.post_attention_residual_gate.gate",
            "model.language_model.layers.0.mlp.gate.weight",
            "lm_head.weight",
        ],
    ),
    (
        "z_image",
        &[
            "dit.all_x_embedder.2-1.weight",
            "dit.cap_embedder.0.weight",
            "dit.layers.0.attention.to_q.weight",
            "vae.decoder.conv_in.weight",
        ],
    ),
    (
        "wan2",
        &[
            "dit.patch_embedding.weight",
            "dit.condition_embedder.text_embedder.linear_1.weight",
            "dit.blocks.0.attn1.to_q.weight",
            "te.shared.weight",
            "te.encoder.block.0.layer.0.SelfAttention.q.weight",
        ],
    ),
    (
        "ltx2",
        &[
            "dit.proj_in.weight",
            "dit.transformer_blocks.0.attn1.to_q.weight",
            "dit.transformer_blocks.0.audio_to_video_attn.to_q.weight",
        ],
    ),
    (
        "flux",
        &[
            "dit.x_embedder.weight",
            "dit.context_embedder.weight",
            "dit.transformer_blocks.0.attn.to_q.weight",
            "dit.transformer_blocks.0.attn.add_q_proj.weight",
            "dit.single_transformer_blocks.0.attn.to_q.weight",
            "te.text_model.embeddings.token_embedding.weight",
            "te2.shared.weight",
        ],
    ),
    (
        "flux2",
        &[
            "dit.x_embedder.weight",
            "dit.context_embedder.weight",
            "dit.double_stream_modulation_img.linear.weight",
            "dit.transformer_blocks.0.attn.to_q.weight",
            "dit.transformer_blocks.0.attn.add_q_proj.weight",
            "dit.single_transformer_blocks.0.attn.to_out.weight",
        ],
    ),
    (
        "hunyuan_video",
        &[
            "dit.x_embedder.proj.weight",
            "dit.context_embedder.proj_in.weight",
            "dit.transformer_blocks.0.attn.to_q.weight",
            "dit.single_transformer_blocks.0.attn.to_q.weight",
        ],
    ),
    (
        "sd35",
        &[
            "dit.pos_embed.proj.weight",
            "dit.pos_embed.pos_embed",
            "dit.context_embedder.weight",
            "dit.transformer_blocks.0.attn.to_q.weight",
            "dit.transformer_blocks.0.attn.add_q_proj.weight",
        ],
    ),
    (
        "p_image",
        &[
            "dit.transformer_blocks.0.attn.to_q.weight",
            "dit.transformer_blocks.0.adaln_proj.linear.weight",
            "dit.norm_out.norm.weight",
        ],
    ),
    (
        "sdxl",
        &[
            "unet.down_blocks.0.resnets.0.conv1.weight",
            "unet.down_blocks.2.resnets.0.conv1.weight",
            "unet.add_embedding.linear_1.weight",
        ],
    ),
    (
        "sd15",
        &[
            "unet.down_blocks.0.resnets.0.conv1.weight",
            "unet.down_blocks.3.resnets.0.conv1.weight",
        ],
    ),
    (
        "chronos",
        &[
            "shared.weight",
            "input_patch_embedding.hidden_layer.weight",
            "output_patch_embedding.output_layer.weight",
            "encoder.block.0.layer.0.SelfAttention.q.weight",
            "decoder.block.0.layer.1.EncDecAttention.q.weight",
        ],
    ),
    (
        "gemma2",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.pre_feedforward_layernorm.weight",
            "model.layers.0.self_attn.q_proj.weight",
        ],
    ),
    (
        "gemma3",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.pre_feedforward_layernorm.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
        ],
    ),
    (
        "gemma3",
        &[
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.input_layernorm.weight",
            "language_model.model.layers.0.pre_feedforward_layernorm.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "language_model.model.layers.0.self_attn.q_norm.weight",
        ],
    ),
    (
        "gemma4",
        &[
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.pre_feedforward_layernorm.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.language_model.layers.0.layer_scalar",
        ],
    ),
    (
        "gemma4",
        &[
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.input_layernorm.weight",
            "language_model.model.layers.0.pre_feedforward_layernorm.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "language_model.model.layers.0.self_attn.q_norm.weight",
            "language_model.model.layers.0.layer_scalar",
        ],
    ),
    (
        "gemma4_diffusion",
        &[
            "model.decoder.embed_tokens.weight",
            "model.decoder.layers.0.input_layernorm.weight",
            "model.decoder.layers.0.pre_feedforward_layernorm.weight",
            "model.decoder.layers.0.self_attn.q_proj.weight",
            "model.decoder.layers.0.self_attn.q_norm.weight",
            "model.decoder.layers.0.layer_scalar",
            "model.decoder.self_conditioning.pre_norm.weight",
        ],
    ),
    (
        "kimi_k3",
        &[
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "language_model.model.layers.0.self_attn.f_a_proj.weight",
            "language_model.model.layers.1.block_sparse_moe.gate.weight",
        ],
    ),
    (
        "kimi_k3",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.f_a_proj.weight",
            "model.layers.1.block_sparse_moe.gate.weight",
        ],
    ),
    (
        "minimax_h3",
        &[
            "dit.audio_patch_proj.weight",
            "dit.video_patch_proj.weight",
            "dit.blocks.0.attn.qkv.weight",
        ],
    ),
    (
        "minimax_h3",
        &[
            "dit.video_patch_proj.weight",
            "dit.blocks.0.attn.qkv.weight",
        ],
    ),
    (
        "esm_c",
        &[
            "embed.weight",
            "transformer.blocks.0.attn.layernorm_qkv.1.weight",
            "transformer.blocks.0.ffn.0.weight",
            "transformer.norm.weight",
            "sequence_head.3.weight",
        ],
    ),
    (
        "deepseek4",
        &[
            "embed.weight",
            "hc_head_base",
            "layers.0.attn.wq_a.weight",
            "layers.0.hc_attn_base",
        ],
    ),
    // DeepSeek V4's GGUF, refused by the architecture it states: no entry
    // takes it by its names.
    (
        "",
        &[
            "token_embd.weight",
            "output_norm.weight",
            "blk.0.attn_q_a.weight",
            "blk.0.hc_attn_base.weight",
        ],
    ),
    // A dense Llama's, Llama 3's, Mistral's or Nanbeige's: the same names, told
    // apart by shape.
    (
        "llama llama3 mistral3 nanbeige4",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.norm.weight",
        ],
    ),
    // Mixtral's.
    (
        "llama",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.block_sparse_moe.gate.weight",
            "model.layers.0.block_sparse_moe.experts.0.w1.weight",
        ],
    ),
    (
        "mistral3",
        &[
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "vision_tower.patch_conv.weight",
        ],
    ),
    (
        "llama4",
        &[
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "language_model.model.layers.1.feed_forward.router.weight",
        ],
    ),
    (
        "phi2",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.dense.weight",
            "model.final_layernorm.weight",
            "lm_head.bias",
        ],
    ),
    (
        "phi4",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.qkv_proj.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
        ],
    ),
    // Falcon 7B's, then 40B's.
    (
        "falcon",
        &[
            "transformer.word_embeddings.weight",
            "transformer.h.0.self_attention.query_key_value.weight",
            "transformer.h.0.input_layernorm.weight",
        ],
    ),
    (
        "falcon",
        &[
            "transformer.word_embeddings.weight",
            "transformer.h.0.self_attention.query_key_value.weight",
            "transformer.h.0.ln_attn.weight",
        ],
    ),
    (
        "qwen25_vl",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.bias",
            "visual.patch_embed.proj.weight",
            "visual.blocks.0.mlp.gate_proj.weight",
            "visual.merger.ln_q.weight",
        ],
    ),
    (
        "qwen3_vl",
        &[
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.visual.patch_embed.proj.weight",
            "model.visual.deepstack_merger_list.0.norm.weight",
        ],
    ),
    (
        "qwen3_vl",
        &[
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "language_model.model.layers.0.self_attn.q_norm.weight",
            "vision_tower.patch_embed.proj.weight",
            "vision_tower.deepstack_merger_list.0.norm.weight",
        ],
    ),
    (
        "paddleocr_vl",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "visual.vision_model.embeddings.patch_embedding.weight",
            "mlp_AR.linear_1.weight",
        ],
    ),
    (
        "unlimited_ocr",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.experts.0.down_proj.weight",
            "model.sam_model.neck.0.weight",
        ],
    ),
    (
        "moondream2",
        &[
            "model.text.wte",
            "model.text.blocks.0.attn.qkv.weight",
            "model.vision.patch_emb.weight",
        ],
    ),
    (
        "granite_docling",
        &[
            "model.text_model.embed_tokens.weight",
            "model.text_model.layers.0.self_attn.q_proj.weight",
            "model.vision_model.embeddings.patch_embedding.weight",
        ],
    ),
    (
        "smolvla",
        &[
            "model.action_in_proj.weight",
            "model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight",
        ],
    ),
    (
        "florence2",
        &[
            "language_model.model.shared.weight",
            "vision_tower.convs.0.proj.weight",
        ],
    ),
    (
        "whisper",
        &[
            "model.encoder.conv1.weight",
            "model.decoder.embed_positions.weight",
            "model.decoder.embed_tokens.weight",
        ],
    ),
    (
        "moonshine",
        &[
            "model.encoder.conv3.weight",
            "model.encoder.groupnorm.weight",
            "model.decoder.embed_tokens.weight",
            "model.decoder.norm.weight",
        ],
    ),
    (
        "parakeet",
        &[
            "encoder.subsampling.layers.0.weight",
            "encoder_projector.weight",
            "joint.head.weight",
            "decoder.lstm.weight_ih_l0",
        ],
    ),
    (
        "cohere_transcribe",
        &[
            "encoder_decoder_proj.weight",
            "transf_decoder._embedding.token_embedding.weight",
        ],
    ),
    (
        "qwen3_asr",
        &[
            "thinker.audio_tower.conv_out.weight",
            "thinker.model.embed_tokens.weight",
        ],
    ),
    (
        "qwen3_tts",
        &[
            "talker.model.embed_tokens.weight",
            "talker.code_predictor.lm_head.0.weight",
            "talker.code_predictor.small_to_mtp_projection.weight",
        ],
    ),
    (
        "csm",
        &[
            "backbone_model.layers.0.self_attn.q_proj.weight",
            "depth_decoder.codebooks_head.weight",
            "codec_model.upsample.conv.weight",
        ],
    ),
    (
        "voxcpm2",
        &[
            "base_lm.embed_tokens.weight",
            "feat_decoder.estimator.out_proj.weight",
            "residual_lm.norm.weight",
        ],
    ),
    (
        "omnivoice",
        &[
            "audio_embeddings.weight",
            "audio_heads.weight",
            "llm.embed_tokens.weight",
        ],
    ),
    (
        "haru",
        &["lm.embed_tokens.weight", "head.latent_proj.weight"],
    ),
    (
        "fish_drama3",
        &[
            "model.language_model.embed_tokens.weight",
            "audio_decoder_mtp_shared.layers.0.enorm.weight",
        ],
    ),
    // GPT-OSS's, whose own format asks for its codes' dtype too.
    (
        "",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.mlp.router.weight",
            "model.layers.0.mlp.experts.gate_up_proj_blocks",
        ],
    ),
    (
        "infix",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.self_attn.softmax_offset",
        ],
    ),
    (
        "lfm3",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.conv.conv.weight",
            "model.layers.10.self_attn.q_norm.weight",
            "model.layers.0.operator_norm.weight",
            "model.layers.0.post_operator_norm.weight",
            "model.embedding_norm.weight",
        ],
    ),
    (
        "minimax_m2",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.block_sparse_moe.gate.weight",
            "model.layers.0.block_sparse_moe.e_score_correction_bias",
        ],
    ),
    (
        "qwen3_moe",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.experts.0.down_proj.weight",
        ],
    ),
    (
        "mimo2",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.qkv_proj.weight",
            "model.layers.1.mlp.gate.weight",
        ],
    ),
    (
        "nemotron_asr",
        &[
            "encoder.subsampling.conv_in.weight",
            "encoder_projector.weight",
            "prompt_projector.linear_1.weight",
            "joint.head.weight",
            "decoder.lstm.weight_ih_l0",
        ],
    ),
    (
        "qwen3 qwen3_embed",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.mlp.gate_proj.weight",
        ],
    ),
    // A Llama's GGUF, which no entry reads.
    (
        "",
        &[
            "token_embd.weight",
            "output_norm.weight",
            "blk.0.attn_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.ffn_gate.weight",
        ],
    ),
    // GLM-4.5-Air's, whose last layer is the 46th.
    (
        "glm4",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.gate.e_score_correction_bias",
            "model.layers.45.mlp.gate.e_score_correction_bias",
        ],
    ),
    (
        "minicpm5",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.gate.e_score_correction_bias",
        ],
    ),
];

/// Releases of families that store the same names, told apart by what their
/// configuration states alone: a checkpoint at an entry's own extents, and
/// the rope theta of the release it is not.
#[test]
fn a_release_stored_alike_is_refused_by_the_theta_its_configuration_states() {
    use ztensor::format::cbor::Value;
    let dir = Scratch::new("stored-alike");
    let sub = |name: &str| {
        let sub = dir.path().join(name);
        std::fs::create_dir_all(&sub).unwrap();
        sub
    };
    let map = |key: &str, value| Value::Map(vec![(Value::Text(key.into()), value)]);
    let glm5 = || glm5_checkpoint(&sub("glm5"), &GLM53_MINI, Glm5Layout::Bf16);
    let deepseek = || deepseek3_checkpoint(&sub("v32"), &V32_MINI, Deepseek3Layout::Bf16);
    let nanbeige = || nanbeige4_checkpoint(&sub("nanbeige"), &nanbeige43_3b(4), |_| {});
    let mut wrong = Vec::new();
    for (entry, src, own, others) in [
        // GLM-5's own, at GLM-5.3's extents; DeepSeek-V3.2's.
        (
            "glm53_mini.poem",
            &glm5 as &dyn Fn() -> ztensor::Source,
            8_000_000,
            [1_000_000, 10_000],
        ),
        // GLM-5's and GLM-5.3's.
        (
            "deepseek_v3p2_mini.poem",
            &deepseek,
            10_000,
            [1_000_000, 8_000_000],
        ),
        // Llama 2's and Llama 3's.
        (
            "nanbeige43_3b_mini.poem",
            &nanbeige,
            120_000_000,
            [10_000, 500_000],
        ),
    ] {
        let read = |config: Option<Value>| {
            let src = match config {
                Some(config) => src().with_attribute("config", config),
                None => src(),
            };
            crate::equivalence::served(entry, &src)
                .unwrap_or_else(|e| panic!("{entry}: {}", e.0))
                .contract(&src, Platform::Cuda)
                .map(|_| ())
                .map_err(|why| why.to_string())
        };
        assert_eq!(read(None), Ok(()), "{entry}: none stated");
        for (theta, reads) in [(own, true), (others[0], false), (others[1], false)] {
            let theta_of = || map("rope_theta", Value::Uint(theta));
            for config in [theta_of(), map("rope_parameters", theta_of())] {
                match read(Some(config)) {
                    Ok(()) if !reads => wrong.push(format!("{entry} reads theta {theta}")),
                    Err(why) if reads => wrong.push(format!("{entry}: {why}")),
                    Err(why) if !why.contains("rope_theta") => {
                        wrong.push(format!("{entry}: {why}"))
                    }
                    _ => {}
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_format_recognizes_its_own_family_s_release_and_no_other_s() {
    let rows = RELEASES.iter().map(|(family, names)| Release {
        name: format!("{family}'s"),
        family: (*family).into(),
        tensors: names.iter().map(|name| (*name).into()).collect(),
        bytes: Vec::new(),
    });
    misrecognized(rows.collect());
}

/// The same of the names the releases themselves hold: a row written from
/// what a family reads has the reader's mistakes in it.
#[test]
fn a_format_recognizes_the_names_its_own_releases_hold_and_no_other_s() {
    let held: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/release_tensor_names.json")).unwrap();
    let text = |value: &serde_json::Value| value.as_str().unwrap().to_string();
    let texts = |value: &serde_json::Value| value.as_array().unwrap().iter().map(text).collect();
    let rows = held["releases"].as_array().unwrap().iter();
    misrecognized(
        rows.map(|row| Release {
            name: text(&row["release"]),
            family: text(&row["family"]),
            tensors: texts(&row["tensors"]),
            bytes: texts(&row["u8"]),
        })
        .collect(),
    );
}

/// A checkpoint's tensor names, and the libraries of the families that read
/// it, separated by spaces: none where no entry does, two where they store the
/// same names and the configuration tells them apart.
struct Release {
    name: String,
    family: String,
    tensors: Vec<String>,
    /// Those of them stored as bytes: codes.
    bytes: Vec<String>,
}

/// Fails with each release that another family's entry recognizes, and each
/// that none of its own does.
fn misrecognized(releases: Vec<Release>) {
    let mut shelf = Shelf::over(poem::star::Source::dir(models()));
    let programs: Vec<Program> = entries()
        .iter()
        .map(|stem| shelf.open(&format!("{stem}.poem")).unwrap())
        .collect();
    let mut wrong = Vec::new();
    for Release {
        name,
        family,
        mut tensors,
        bytes,
    } in releases
    {
        let dir = Scratch::new(&format!("names-{}", name.replace('/', "-")));
        let path = dir.path().join("model.zt");
        let mut writer = ztensor::Writer::create(&path).unwrap();
        tensors.sort_unstable();
        for tensor in &tensors {
            let (leaf, held): (_, &[u8]) = match bytes.contains(tensor) {
                true => (ztensor::Leaf::U8, &[0]),
                false => (ztensor::Leaf::BF16, &[0, 0]),
            };
            writer.add(tensor, vec![1u64, 1], leaf, held).unwrap();
        }
        writer.finish().unwrap();
        let src = ztensor::Source::open(&path).unwrap();
        // A family's file, under `lib/` or beside the entries.
        let libraries: Vec<String> = family
            .split_whitespace()
            .flat_map(|family| [format!("lib/{family}.poem"), format!("{family}.poem")])
            .collect();
        let mut read = false;
        for program in &programs {
            let own = program.files().any(|f| libraries.iter().any(|l| f == *l));
            let recognized = !matches!(program.fits(&src), Fit::Foreign);
            read |= own && recognized;
            if recognized && !own {
                wrong.push(format!("{name} is recognized by `{}`", program.entry()));
            }
        }
        if !read && !family.is_empty() {
            wrong.push(format!("{name} is recognized by no entry of its own"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_checkpoint_no_entry_reads_names_the_nearest_and_what_it_misses() {
    let tiny = PINS
        .iter()
        .find(|p| p.entry == "qwen35(size=tiny).poem")
        .unwrap();
    // Nothing of a format the entries read.
    let dir = Scratch::new("identify-foreign");
    let src = qwen35_checkpoint_with(dir.path(), &tiny.dims, Layout::Hf, |tensors| {
        for t in tensors.iter_mut() {
            t.0 = format!("elsewhere.{}", t.0);
        }
    });
    assert_eq!(
        identified(&dir, &src, None).map(|d| d.name),
        Err(Unidentified::None { closest: None })
    );
    // The tiny model, one tensor lost.
    let dir = Scratch::new("identify-lost");
    let lost = "model.language_model.layers.2.mlp.up_proj.weight";
    let src = qwen35_checkpoint_with(dir.path(), &tiny.dims, Layout::Hf, |tensors| {
        tensors.retain(|t| t.0 != lost);
    });
    let Err(Unidentified::None {
        closest: Some((entry, miss)),
    }) = identified(&dir, &src, None).map(|d| d.name)
    else {
        panic!("a checkpoint missing a weight is read");
    };
    assert_eq!(entry, "qwen35(size=tiny)");
    assert!(miss.contains(lost), "{miss}");
    // A size no entry states.
    let dir = Scratch::new("identify-other-size");
    let other = Qwen35 {
        inter: 1024,
        ..tiny.dims
    };
    let src = qwen35_checkpoint(dir.path(), &other, Layout::Hf);
    let Err(Unidentified::None {
        closest: Some((entry, miss)),
    }) = identified(&dir, &src, None).map(|d| d.name)
    else {
        panic!("a checkpoint of another size is read");
    };
    assert_eq!(entry, "qwen35(size=tiny)");
    assert!(miss.contains("mlp"), "{miss}");
}

#[test]
fn kimi_k3_s_published_gguf_is_refused_by_name_and_read_by_no_family() {
    // `releases/kimi_k3_gguf.txt` is its header's: the names and shapes.
    let dir = Scratch::new("identify-kimi-gguf");
    let path = dir.path().join("model.gguf");
    write_gguf(
        &path,
        &[("general.architecture", GgufKv::Str("kimi-k3"))],
        &listed_gguf("kimi_k3_gguf"),
    );
    let src = ztensor_compat::index(&path).unwrap();
    let refusal = "Kimi-K3's GGUF format is not supported";
    let mut shelf = Shelf::over(poem::star::Source::dir(models()));
    let mut refusing = 0;
    for stem in entries() {
        let program = shelf.open(&format!("{stem}.poem")).unwrap();
        let fit = program.fits(&src);
        if program.files().any(|f| f == "lib/kimi_k3.poem") {
            let Fit::Misfit(why) = fit else {
                panic!("`{stem}` takes the GGUF for its own");
            };
            assert!(why.contains(refusal), "`{stem}`: {why}");
            refusing += 1;
        } else {
            assert!(matches!(fit, Fit::Foreign), "`{stem}` recognizes it");
        }
    }
    assert_eq!(refusing, 7);
    let why = identified(&dir, &src, None).map(|d| d.name).unwrap_err();
    assert!(why.to_string().contains(refusal), "{why}");
}
