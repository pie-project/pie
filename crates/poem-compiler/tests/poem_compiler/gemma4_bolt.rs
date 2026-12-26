//! The two Gemma-shaped Bolt releases are told apart by their template.
use poem::star::{Program, Source};
use poem_compiler::{catalog::models_dir, identify::identify_entry};
use ztensor::Leaf;
use ztensor::format::cbor::Value;
use ztensor::provide::{Catalog, Entry, Location, Store, StoreId};

// One layer of the release, in each importer's names and shapes. The file
// is sparse; only its tensor headers are consulted during identification.
fn miniature(path: &std::path::Path, prefix: &str, h: u64, kv: u64) -> ztensor::Source {
    let (mut catalog, mut offset) = (Catalog::new(), 0);
    let gguf = prefix.is_empty();
    let mut add = |hf: &str, gg: &str, shape: &[u64]| {
        let len = shape.iter().product::<u64>() * 2;
        let name = if gguf {
            format!("{gg}.weight")
        } else {
            format!("{prefix}{hf}")
        };
        let at = Location {
            store: StoreId(0),
            offset,
            len,
        };
        catalog.insert(name, Entry::leaf(shape.to_vec(), Leaf::BF16, at));
        offset += len;
    };
    add("layers.0.layer_scalar", "blk.0.layer_output_scale", &[1]);
    let mut weight = |hf: &str, gg: &str, shape: &[u64]| add(&format!("{hf}.weight"), gg, shape);
    let roots: [(&str, &str, &[u64]); 5] = [
        ("embed_tokens", "token_embd", &[262144, h]),
        ("norm", "output_norm", &[h]),
        (
            "per_layer_model_projection",
            "per_layer_model_proj",
            &[if gguf { 256 } else { 512 }, h],
        ),
        ("per_layer_projection_norm", "per_layer_proj_norm", &[256]),
        (
            "embed_tokens_per_layer",
            "per_layer_token_embd",
            &[262144, 512],
        ),
    ];
    for (hf, gg, shape) in roots {
        weight(hf, gg, shape);
    }
    let mut layer = |hf: &str, gg: &str, shape: &[u64]| {
        weight(&format!("layers.0.{hf}"), &format!("blk.0.{gg}"), shape);
    };
    for (hf, gg) in [
        ("input_layernorm", "attn_norm"),
        ("post_attention_layernorm", "post_attention_norm"),
        ("pre_feedforward_layernorm", "ffn_norm"),
        ("post_feedforward_layernorm", "post_ffw_norm"),
        ("post_per_layer_input_norm", "post_norm"),
    ] {
        layer(hf, gg, &[h]);
    }
    layer("self_attn.q_norm", "attn_q_norm", &[256]);
    layer("self_attn.k_norm", "attn_k_norm", &[256]);
    layer("self_attn.q_proj", "attn_q", &[2048, h]);
    layer("self_attn.k_proj", "attn_k", &[kv, h]);
    layer("self_attn.v_proj", "attn_v", &[kv, h]);
    layer("self_attn.o_proj", "attn_output", &[h, 2048]);
    layer("mlp.gate_proj", "ffn_gate", &[4 * h, h]);
    layer("mlp.up_proj", "ffn_up", &[4 * h, h]);
    layer("mlp.down_proj", "ffn_down", &[h, 4 * h]);
    layer("per_layer_input_gate", "inp_gate", &[256, h]);
    layer("per_layer_projection", "proj", &[h, 256]);
    let file = std::fs::File::create(path).unwrap();
    file.set_len(offset).unwrap();
    let store = Store::index(path, if gguf { "gguf" } else { "safetensors" }).unwrap();
    let src = ztensor::Source::from_parts(vec![store], catalog).unwrap();
    if gguf {
        src.with_attribute("general.architecture", Value::Text("gemma4".into()))
    } else {
        src
    }
}

#[test]
fn every_bolt_and_gemma_checkpoint_is_told_apart() {
    let dir = tempfile::tempdir().unwrap();
    let family = Source::dir(models_dir());
    let args = poem::Args::parse(["layers=1", "vision=false"]).unwrap();
    let marker = "if role == 'model' and message.get('tool_calls')";
    for (size, hidden, kv) in [("e2b", 1536, 256), ("e4b", 2560, 512)] {
        let bolt_size = format!("bolt_{size}");
        for (prefix, key) in [
            ("model.language_model.", "chat_template"),
            ("language_model.model.", "chat_template"),
            ("", "tokenizer.chat_template"),
        ] {
            let cases = [
                (Some(Value::Text(marker.into())), bolt_size.as_str()),
                (Some(Value::Text("ordinary".into())), size),
                (None, size),
                (Some(Value::Uint(7)), size),
            ];
            for (template, want) in cases {
                let mut source = miniature(&dir.path().join("checkpoint"), prefix, hidden, kv);
                if let Some(template) = template {
                    source = source.with_attribute(key, template);
                }
                let metadata = checkpoint::file::zt::describe(&source).unwrap();
                let program = Program::open_with_args(&family, "gemma4.poem", &args).unwrap();
                let found =
                    identify_entry([("gemma4", program)], &source, &metadata, |_| false).unwrap();
                let actual = found.served.program().program.argument("size");
                assert_eq!(
                    actual,
                    Some(&poem::Arg::Str(want.into())),
                    "{prefix} {want}"
                );
            }
        }
    }
}
