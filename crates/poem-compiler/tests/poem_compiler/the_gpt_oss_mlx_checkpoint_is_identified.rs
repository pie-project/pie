//! `mlx-community/gpt-oss-20b-MXFP4-Q4`, which nothing named an entry for:
//! its affine u4g64 trunk beside the experts split into `gate_proj`,
//! `up_proj` and `down_proj` MXFP4 words, read by gpt-oss 20B's entry as it
//! is stored.

use std::io::Write;
use std::path::{Path, PathBuf};

use poem::star::Shelf;
use poem_compiler::catalog::entries;
use poem_compiler::identify::identify_entry;
use poem_ir::Platform;

/// A tensor as a safetensors header states it: name, shape, dtype.
type Named = (String, Vec<u64>, &'static str);

const LAYERS: u64 = 24;
const EXPERTS: u64 = 32;
const VOCAB: u64 = 201_088;
const HIDDEN: u64 = 2880;
const Q_WIDTH: u64 = 64 * 64;
const KV_WIDTH: u64 = 8 * 64;
const INTER: u64 = 2880;

/// The tensors the release stores: each matrix of the trunk affine 4-bit
/// codes in groups of 64, the router 8-bit, the experts MXFP4 words.
fn mlx_checkpoint() -> Vec<Named> {
    let mut out: Vec<Named> = Vec::new();
    let affine = |out: &mut Vec<Named>, stem: String, rows: u64, cols: u64, bits: u64| {
        out.push((
            format!("{stem}.weight"),
            vec![rows, cols * bits / 32],
            "U32",
        ));
        out.push((format!("{stem}.scales"), vec![rows, cols / 64], "BF16"));
        out.push((format!("{stem}.biases"), vec![rows, cols / 64], "BF16"));
    };
    affine(&mut out, "model.embed_tokens".into(), VOCAB, HIDDEN, 4);
    affine(&mut out, "lm_head".into(), VOCAB, HIDDEN, 4);
    out.push(("model.norm.weight".into(), vec![HIDDEN], "BF16"));
    for l in 0..LAYERS {
        let ck = |what: &str| format!("model.layers.{l}.{what}");
        out.push((ck("input_layernorm.weight"), vec![HIDDEN], "BF16"));
        out.push((ck("post_attention_layernorm.weight"), vec![HIDDEN], "BF16"));
        for (proj, rows, cols) in [
            ("q_proj", Q_WIDTH, HIDDEN),
            ("k_proj", KV_WIDTH, HIDDEN),
            ("v_proj", KV_WIDTH, HIDDEN),
            ("o_proj", HIDDEN, Q_WIDTH),
        ] {
            affine(&mut out, ck(&format!("self_attn.{proj}")), rows, cols, 4);
            out.push((ck(&format!("self_attn.{proj}.bias")), vec![rows], "BF16"));
        }
        out.push((ck("self_attn.sinks"), vec![64], "BF16"));
        affine(&mut out, ck("mlp.router"), EXPERTS, HIDDEN, 8);
        out.push((ck("mlp.router.bias"), vec![EXPERTS], "BF16"));
        for (leg, rows, cols) in [
            ("gate_proj", INTER, HIDDEN),
            ("up_proj", INTER, HIDDEN),
            ("down_proj", HIDDEN, INTER),
        ] {
            let x = |what: &str| ck(&format!("mlp.experts.{leg}.{what}"));
            out.push((x("weight"), vec![EXPERTS, rows, cols / 8], "U32"));
            out.push((x("scales"), vec![EXPERTS, rows, cols / 32], "U8"));
            out.push((x("bias"), vec![EXPERTS, rows], "BF16"));
        }
    }
    out
}

/// `tensors` written as one safetensors file at `path`, its values zero
/// and its body sparse: what is identified is the names, extents and
/// encodings alone.
fn write_sparse(path: &Path, mut tensors: Vec<Named>) -> ztensor::Source {
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    let mut header = serde_json::Map::new();
    let mut at = 0u64;
    for (name, shape, dtype) in &tensors {
        let width = match *dtype {
            "U32" => 4,
            "U8" => 1,
            _ => 2,
        };
        let end = at + shape.iter().product::<u64>() * width;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, end]}),
        );
        at = end;
    }
    let mut text = serde_json::to_string(&header).expect("a header serializes");
    while !text.len().is_multiple_of(8) {
        text.push(' ');
    }
    let mut file = std::fs::File::create(path).expect("the checkpoint is written");
    file.write_all(&(text.len() as u64).to_le_bytes())
        .and_then(|()| file.write_all(text.as_bytes()))
        .expect("its header is written");
    file.set_len(8 + text.len() as u64 + at)
        .expect("the checkpoint is sized");
    drop(file);
    ztensor_compat::index(path).expect("the checkpoint opens")
}

/// A directory of this test's own, removed with it.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_split_experts_of_mlx_lm_are_recognized() {
    let dir = Scratch(
        std::env::temp_dir().join(format!("pie-gpt-oss-mlx-identify-{}", std::process::id())),
    );
    std::fs::create_dir_all(&dir.0).expect("the scratch directory is made");
    let src = write_sparse(&dir.0.join("model.safetensors"), mlx_checkpoint());
    let metadata = checkpoint::file::read::parse_metadata(&dir.0).unwrap();
    let mut shelf = Shelf::over(poem::star::Source::dir(crate::programs::models()));
    let programs = entries().iter().map(|stem| {
        let program = shelf
            .open(&format!("{stem}.poem"))
            .unwrap_or_else(|e| panic!("`{stem}`: {e:#}"));
        (stem.as_str(), program)
    });
    let found = identify_entry(programs, &src, &metadata, |_| false, Platform::Cuda)
        .unwrap_or_else(|why| panic!("no entry reads the mlx_lm checkpoint: {why}"));
    assert_eq!(found.served.name, "gpt_oss_20b");
    assert!(
        found.served.deploy.parts.is_empty(),
        "{:?}",
        found.served.deploy
    );
}
