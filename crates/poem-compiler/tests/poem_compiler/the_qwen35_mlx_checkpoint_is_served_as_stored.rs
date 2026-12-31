//! `mlx-community/Qwen3.5-35B-A3B-4bit` quantizes its router and shared-expert
//! gate at u4g64, as everything else; the Qwen3.6 releases store them at
//! u8g64. Either entry serves either release as it stores it, its gates at
//! the width they are stored, so neither is quantized again on the way in.

use std::path::{Path, PathBuf};

use poem::Platform;
use poem::star::{Program, Source};
use poem_compiler::catalog::Deployment;
use poem_compiler::identify::args_told;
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

/// The plane `entry`, serving `src` as stored, would quantize again, if any.
fn requantized((entry, args): (&str, &[&str]), src: &ztensor::Source) -> Option<String> {
    let args = poem::Args::parse(args.iter().copied()).expect("the args parse");
    let program = Program::open_with_args(&Source::dir(crate::programs::models()), entry, &args)
        .unwrap_or_else(|e| panic!("`{entry}` does not open: {e:#}"));
    let served = Deployment::of_program(program, entry, src, None, None, 1, 1)
        .unwrap_or_else(|why| panic!("`{entry}` does not serve the release: {}", why.0));
    let contract = served
        .contract(src, Platform::Metal)
        .unwrap_or_else(|why| panic!("`{entry}` does not read the release: {why}"));
    poem_compiler::catalog::requantizes(&contract)
}

#[test]
fn each_mlx_release_is_read_at_the_width_it_stores_its_gates() {
    for gate_bits in [4, 8] {
        let dir = scratch(gate_bits);
        let src = synthetic(&dir, &mlx_checkpoint(gate_bits));
        for (entry, args) in [
            ("qwen35.poem", &["size=a3b"][..]),
            ("qwen35.poem", &["size=3p6_35b_a3b"][..]),
        ] {
            assert_eq!(
                requantized((entry, args), &src),
                None,
                "`{entry}` lands the {gate_bits}-bit gates as stored"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Ornith 1.5's sizes are Qwen 3.5's in all but what they learned: a release is
/// one by the turn its own template writes, and a copy of Qwen 3.5 whose
/// template was changed is none.
#[test]
fn a_release_is_ornith_s_by_the_turn_its_template_writes() {
    const TURN: &str = "reasoning_content|trim %}\n        {{- '<|im_start|>'";
    let dir = scratch(99);
    let tensors = mlx_checkpoint(4);
    let family = crate::programs::program("qwen35");
    for (template, ornith) in [
        (TURN, true),
        ("loop.index0 > ns.last_query_index", false),
        ("another's words", false),
    ] {
        let src = synthetic(&dir, &tensors).with_attribute("chat_template", template.into());
        let metadata = checkpoint::file::zt::describe(&src).unwrap();
        let told = args_told(
            "qwen35",
            &family,
            &src,
            &metadata,
            false,
            |_| false,
            |_| false,
        );
        let told = told.ok().flatten();
        let size = told.as_ref().and_then(|args| args.get("size"));
        let ornith_s = poem::Arg::Str("ornith1p5_35b_a3b".into());
        assert_eq!(size == Some(&ornith_s), ornith, "{template}: {size:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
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
