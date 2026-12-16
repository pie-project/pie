//! `mlx-community/Qwen3.5-35B-A3B-4bit` quantizes its router and shared-expert
//! gate at u4g64, as everything else; the Qwen3.6 releases store them at
//! u8g64. Each is identified as a deployment that reads its gates at the
//! width they are stored, so neither is quantized again on the way in.

use std::path::{Path, PathBuf};

use poem::Platform;
use ztensor::Leaf;
use ztensor::provide::{Catalog, Entry, Location, Store, StoreId};

type Named = (String, Vec<u64>, Leaf);

/// The text tensors of the MLX Qwen3.5/3.6-35B-A3B releases, the router and
/// shared-expert gate at `gate_bits`.
fn mlx_checkpoint(gate_bits: u64) -> Vec<Named> {
    let mut out: Vec<Named> = Vec::new();
    // [.., rows, cols] at `bits` under groups of 64.
    let mut affine = |stem: String, lead: &[u64], rows: u64, cols: u64, bits: u64| {
        let at = |last: u64| [lead, &[rows, last]].concat();
        out.push((format!("{stem}.weight"), at(cols * bits / 32), Leaf::U32));
        out.push((format!("{stem}.scales"), at(cols / 64), Leaf::BF16));
        out.push((format!("{stem}.biases"), at(cols / 64), Leaf::BF16));
    };
    let p = "language_model.model";
    affine(format!("{p}.embed_tokens"), &[], 248_320, 2048, 4);
    affine("language_model.lm_head".into(), &[], 248_320, 2048, 4);
    for l in 0..40 {
        let n = |what: &str| format!("{p}.layers.{l}.{what}");
        if l % 4 == 3 {
            affine(n("self_attn.q_proj"), &[], 8192, 2048, 4);
            affine(n("self_attn.k_proj"), &[], 512, 2048, 4);
            affine(n("self_attn.v_proj"), &[], 512, 2048, 4);
            affine(n("self_attn.o_proj"), &[], 2048, 4096, 4);
        } else {
            affine(n("linear_attn.in_proj_qkv"), &[], 8192, 2048, 4);
            affine(n("linear_attn.in_proj_z"), &[], 4096, 2048, 4);
            affine(n("linear_attn.in_proj_a"), &[], 32, 2048, 4);
            affine(n("linear_attn.in_proj_b"), &[], 32, 2048, 4);
            affine(n("linear_attn.out_proj"), &[], 2048, 4096, 4);
        }
        affine(n("mlp.gate"), &[], 256, 2048, gate_bits);
        affine(n("mlp.shared_expert_gate"), &[], 1, 2048, gate_bits);
        affine(n("mlp.shared_expert.gate_proj"), &[], 512, 2048, 4);
        affine(n("mlp.shared_expert.up_proj"), &[], 512, 2048, 4);
        affine(n("mlp.shared_expert.down_proj"), &[], 2048, 512, 4);
        affine(n("mlp.switch_mlp.gate_proj"), &[256], 512, 2048, 4);
        affine(n("mlp.switch_mlp.up_proj"), &[256], 512, 2048, 4);
        affine(n("mlp.switch_mlp.down_proj"), &[256], 2048, 512, 4);
    }
    out.push((format!("{p}.norm.weight"), vec![2048], Leaf::BF16));
    for l in 0..40 {
        let n = |what: &str| format!("{p}.layers.{l}.{what}");
        out.push((n("input_layernorm.weight"), vec![2048], Leaf::BF16));
        out.push((n("post_attention_layernorm.weight"), vec![2048], Leaf::BF16));
        if l % 4 == 3 {
            out.push((n("self_attn.q_norm.weight"), vec![256], Leaf::BF16));
            out.push((n("self_attn.k_norm.weight"), vec![256], Leaf::BF16));
        } else {
            out.push((n("linear_attn.conv1d.weight"), vec![8192, 4, 1], Leaf::BF16));
            out.push((n("linear_attn.dt_bias"), vec![32], Leaf::BF16));
            out.push((n("linear_attn.A_log"), vec![32], Leaf::F32));
            out.push((n("linear_attn.norm.weight"), vec![128], Leaf::BF16));
        }
    }
    out
}

/// The plane `deployment` would quantize again to read `src`, if any.
fn requantized(deployment: &str, src: &ztensor::Source) -> Option<String> {
    let listed = poem_compiler::catalog::deployment(deployment)
        .unwrap_or_else(|| panic!("`{deployment}` is not listed"));
    assert!(
        listed.may_read(src, Platform::Metal),
        "`{deployment}` does not take the release"
    );
    let contract = listed
        .contract(src, Platform::Metal)
        .unwrap_or_else(|why| panic!("`{deployment}` does not read the release: {why}"));
    poem_compiler::catalog::requantizes(&contract)
}

#[test]
fn each_mlx_release_is_read_at_the_width_it_stores_its_gates() {
    const UNIFORM: &str = "qwen35-a3b-u4g64-u4g64-kv-bf16";
    const GATES_U8: &str = "qwen36-35b-a3b-u4g64-kv-bf16";
    for (gate_bits, as_stored, other) in [(4, UNIFORM, GATES_U8), (8, GATES_U8, UNIFORM)] {
        let dir = scratch(gate_bits);
        let src = synthetic(&dir, &mlx_checkpoint(gate_bits));
        assert_eq!(
            requantized(as_stored, &src),
            None,
            "`{as_stored}` lands the {gate_bits}-bit gates as stored"
        );
        assert_eq!(
            requantized(other, &src).as_deref(),
            Some("layers.0.mlp.router"),
            "`{other}` reads its gates at another width than {gate_bits} bits"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

fn bytes_of(leaf: Leaf) -> u64 {
    match leaf {
        Leaf::BF16 => 2,
        Leaf::U32 | Leaf::F32 => 4,
        other => panic!("no synthetic tensor here is {other:?}"),
    }
}

fn synthetic(dir: &Path, tensors: &[Named]) -> ztensor::Source {
    let path = dir.join("synthetic.bin");
    let mut catalog = Catalog::new();
    let mut offset = 0u64;
    for (name, shape, leaf) in tensors {
        let len = shape.iter().product::<u64>() * bytes_of(*leaf);
        catalog.insert(
            name.clone(),
            Entry::leaf(
                shape.clone(),
                *leaf,
                Location {
                    store: StoreId(0),
                    offset,
                    len,
                },
            ),
        );
        offset += len;
    }
    let file =
        std::fs::File::create(&path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    file.set_len(offset.max(1))
        .unwrap_or_else(|why| panic!("{}: a sparse file of {offset} bytes: {why}", path.display()));
    drop(file);
    let store = Store::index(&path, "safetensors").unwrap_or_else(|why| panic!("{why}"));
    ztensor::Source::from_parts(vec![store], catalog).unwrap_or_else(|why| panic!("{why}"))
}

fn scratch(gate_bits: u64) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "qwen35_mlx_identify_{}_{gate_bits}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("{}: {why}", dir.display()));
    dir
}
