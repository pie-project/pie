//! MOSS's audio tokenizer is a release of its own: alone it reads as the
//! codec, and in the folder `audio_tokenizer` of a speech model's release as
//! that model's, which is refused by the codec's name without it.

use crate::release_values::{Held, Scratch, contract_as_stored, write_sparse};

/// The header of the 24 kHz codec, 32 books.
fn codec() -> Vec<Held> {
    let mut t: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: &[u64]| t.push((name, shape.to_vec(), "F32"));
    let mut stage = |at: String, layers: u64, d: u64, input: Option<u64>, output: Option<u64>| {
        if let Some(from) = input {
            put(format!("{at}.input_proj.weight"), &[d, from]);
        }
        if let Some(to) = output {
            put(format!("{at}.output_proj.weight"), &[to, d]);
        }
        for l in 0..layers {
            let mut leaf = |name: &str, shape: &[u64]| {
                put(format!("{at}.transformer.layers.{l}.{name}"), shape);
            };
            for i in 1..=2 {
                leaf(&format!("norm{i}.weight"), &[d]);
                leaf(&format!("norm{i}.bias"), &[d]);
                leaf(&format!("layer_scale_{i}.scale"), &[d]);
            }
            leaf("self_attn.in_projs.0.weight", &[3 * d, d]);
            leaf("self_attn.out_projs.0.weight", &[d, d]);
            leaf("linear1.weight", &[4 * d, d]);
            leaf("linear2.weight", &[d, 4 * d]);
        }
    };
    stage("decoder.0".into(), 32, 1280, Some(768), None);
    stage("decoder.2".into(), 12, 768, Some(640), None);
    stage("decoder.4".into(), 12, 768, Some(384), None);
    stage("decoder.6".into(), 12, 768, Some(384), Some(240));
    stage("encoder.1".into(), 12, 768, Some(240), Some(384));
    stage("encoder.3".into(), 12, 768, None, Some(384));
    stage("encoder.5".into(), 12, 768, None, Some(640));
    stage("encoder.7".into(), 32, 1280, None, Some(768));
    let mut normed = |at: String, to: u64, from: u64| {
        let leg = |i| format!("quantizer.{at}.parametrizations.weight.original{i}");
        put(leg(0), &[to, 1, 1]);
        put(leg(1), &[to, from, 1]);
        put(format!("quantizer.{at}.bias"), &[to]);
    };
    normed("input_proj".into(), 512, 768);
    normed("output_proj".into(), 768, 512);
    for i in 0..32 {
        normed(format!("quantizers.{i}.in_proj"), 8, 512);
        normed(format!("quantizers.{i}.out_proj"), 512, 8);
    }
    for i in 0..32 {
        put(
            format!("quantizer.quantizers.{i}.codebook.weight"),
            &[1024, 8],
        );
    }
    t
}

/// A Qwen3 stack of `layers` layers, 2048 wide, under `at`.
fn qwen3(t: &mut Vec<Held>, at: &str, layers: u64) {
    let mut put =
        |name: String, shape: &[u64]| t.push((at.to_string() + &name, shape.to_vec(), "BF16"));
    put("norm.weight".into(), &[2048]);
    for l in 0..layers {
        for (leaf, shape) in [
            ("input_layernorm", &[2048][..]),
            ("post_attention_layernorm", &[2048]),
            ("self_attn.q_proj", &[2048, 2048]),
            ("self_attn.k_proj", &[1024, 2048]),
            ("self_attn.v_proj", &[1024, 2048]),
            ("self_attn.o_proj", &[2048, 2048]),
            ("self_attn.q_norm", &[128]),
            ("self_attn.k_norm", &[128]),
            ("mlp.gate_proj", &[6144, 2048]),
            ("mlp.up_proj", &[6144, 2048]),
            ("mlp.down_proj", &[2048, 6144]),
        ] {
            put(format!("layers.{l}.{leaf}.weight"), shape);
        }
    }
}

/// A table for each of `names`' first `count`, `rows` by 2048.
fn tables(t: &mut Vec<Held>, name: &str, from: u64, count: u64, rows: u64) {
    t.extend(
        (from..from + count)
            .map(|i| (name.replace("{}", &i.to_string()), vec![rows, 2048], "BF16")),
    );
}

#[test]
fn moss_s_speech_models_read_the_codec_beside_them() {
    let dir = Scratch::new("moss-codec");
    write_sparse(&dir.0.join("model.safetensors"), &codec());
    contract_as_stored("moss_codec(size=v1)", None, &dir.0).expect("the codec alone");

    let mut delayed = Vec::new();
    qwen3(&mut delayed, "language_model.", 28);
    tables(
        &mut delayed,
        "language_model.embed_tokens.weight",
        0,
        1,
        155_648,
    );
    tables(&mut delayed, "emb_ext.{}.weight", 0, 16, 1025);
    tables(&mut delayed, "lm_heads.{}.weight", 0, 1, 155_648);
    tables(&mut delayed, "lm_heads.{}.weight", 1, 16, 1025);

    let mut local = Vec::new();
    qwen3(&mut local, "language_model.", 28);
    qwen3(&mut local, "local_transformer.model.", 4);
    tables(&mut local, "embed_tokens.{}.weight", 0, 1, 151_936);
    tables(&mut local, "embed_tokens.{}.weight", 1, 16, 1027);
    tables(
        &mut local,
        "local_transformer.model.embed_tokens.{}.weight",
        0,
        15,
        1027,
    );
    tables(
        &mut local,
        "local_transformer.local_lm_heads.{}.weight",
        0,
        16,
        1027,
    );

    for (entry, held) in [
        ("moss_tts(size=voice_1p7b)", delayed),
        ("moss_tts_local(size=realtime)", local),
    ] {
        let dir = Scratch::new("moss-speech");
        std::fs::write(dir.0.join("config.json"), "{}").unwrap();
        write_sparse(&dir.0.join("model.safetensors"), &held);
        let why = contract_as_stored(entry, None, &dir.0).expect_err("no codec beside it");
        assert!(
            why.contains("OpenMOSS-Team/MOSS-Audio-Tokenizer"),
            "{entry}: {why}"
        );
        std::fs::create_dir(dir.0.join("audio_tokenizer")).unwrap();
        write_sparse(&dir.0.join("audio_tokenizer/model.safetensors"), &codec());
        contract_as_stored(entry, None, &dir.0).unwrap_or_else(|why| panic!("{entry}: {why}"));
    }
}
