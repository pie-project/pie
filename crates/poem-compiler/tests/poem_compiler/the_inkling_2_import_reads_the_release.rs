//! Inkling 2 Mini's import reads its release as transformers' loader does,
//! against a synthetic partition of the release's text tower (every tensor
//! at its released shape and encoding, no bytes): the whole model, which
//! reads every one of its 128 experts (a slice of a whole axis would denote
//! its operand) and widens the MXFP8 experts of its last layers as well as
//! the NVFP4 ones of the rest; the miniature of every layer, which widens
//! both kinds for a prefix of the experts; and the 12-layer miniature, which
//! reads NVFP4 alone. Each contract types and lowers to a load plan.

use std::path::{Path, PathBuf};

use checkpoint::contract::infer::{CheckpointTypes, Resolver};
use checkpoint::contract::{ModelContract, Partition, TensorType};
use checkpoint::plan::StorageTarget;
use poem::Platform;
use ztensor::Leaf;
use ztensor::provide::{Catalog, Entry, Location, Store, StoreId};

const FULL: &str = "inkling2-mini-bf16-kv-bf16";
const MINI: &str = "inkling2-mini-l12-e16-bf16-kv-bf16";
const MINI_WHOLE: &str = "inkling2-mini-l24-e16-bf16-kv-bf16";

const LAYERS: u64 = 24;
const HIDDEN: u64 = 2304;
const VOCAB: u64 = 201_024;
const EXPERTS: u64 = 128;
const INTER: u64 = 1152;
/// The release's MXFP8 layers; NVFP4 before them.
const MX_FROM: u64 = 20;

type Named = (String, Vec<u64>, Leaf);

fn release() -> Vec<Named> {
    let mut out: Vec<Named> = Vec::new();
    let mut push = |name: String, shape: Vec<u64>, leaf: Leaf| {
        out.push((format!("model.llm.{name}"), shape, leaf))
    };
    let full = |l: u64| (l + 1).is_multiple_of(6);
    push("embed.weight".into(), vec![VOCAB, HIDDEN], Leaf::BF16);
    push("unembed.weight".into(), vec![VOCAB, HIDDEN], Leaf::BF16);
    push("embed_norm.weight".into(), vec![HIDDEN], Leaf::BF16);
    push("norm.weight".into(), vec![HIDDEN], Leaf::BF16);
    push("attn_res.output_query".into(), vec![HIDDEN], Leaf::F32);
    push(
        "middle_cycle_cross_pass_queries".into(),
        vec![24, HIDDEN],
        Leaf::F32,
    );
    push(
        "middle_cycle_cross_pass_kv_queries".into(),
        vec![24, HIDDEN],
        Leaf::F32,
    );
    for l in 0..LAYERS {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        if l > 0 {
            let shape = if full(l) {
                vec![3, HIDDEN]
            } else {
                vec![HIDDEN]
            };
            push(format!("attn_res.attn_queries.{}", l - 1), shape, Leaf::F32);
        }
        push(format!("attn_res.mlp_queries.{l}"), vec![HIDDEN], Leaf::F32);
        push(
            n("attn.attn_sink_proj.weight"),
            vec![24, HIDDEN],
            Leaf::BF16,
        );
        push(n("attn.gate_attn.weight"), vec![3072, HIDDEN], Leaf::BF16);
        push(n("attn.q_l2_clip.scale"), vec![24, 128], Leaf::BF16);
        push(n("attn.rel_l2_clip.scale"), vec![24, 16], Leaf::BF16);
        push(n("attn.rel_logits_proj.proj"), vec![16, 1024], Leaf::BF16);
        push(n("attn.wq_du.weight"), vec![3072, HIDDEN], Leaf::BF16);
        push(n("attn.wk_dv.weight"), vec![1024, HIDDEN], Leaf::BF16);
        push(n("attn.wv_dv.weight"), vec![1024, HIDDEN], Leaf::BF16);
        push(n("attn.wr_du.weight"), vec![384, HIDDEN], Leaf::BF16);
        push(n("attn.wo_ud.weight"), vec![HIDDEN, 3072], Leaf::BF16);
        push(n("attn_sconv.weight"), vec![HIDDEN, 1, 4], Leaf::BF16);
        push(n("mlp_sconv.weight"), vec![HIDDEN, 1, 4], Leaf::BF16);
        push(n("mlp_norm.weight"), vec![HIDDEN], Leaf::BF16);
        push(n("mlp.gate.weight"), vec![EXPERTS, HIDDEN], Leaf::BF16);
        push(n("mlp.gate.bias"), vec![EXPERTS], Leaf::F32);
        if full(l) {
            for kv in ["k", "v"] {
                push(
                    n(&format!("attn.{kv}_sconv.static_w")),
                    vec![4, 1024],
                    Leaf::BF16,
                );
                push(
                    n(&format!("attn.{kv}_sconv.weight_proj")),
                    vec![32, HIDDEN],
                    Leaf::BF16,
                );
            }
            for x in ["q", "k", "v"] {
                push(
                    n(&format!("{x}_input_norm.weight")),
                    vec![HIDDEN],
                    Leaf::BF16,
                );
            }
        } else {
            push(n("attn.k_sconv.weight"), vec![1024, 1, 4], Leaf::BF16);
            push(n("attn.v_sconv.weight"), vec![1024, 1, 4], Leaf::BF16);
            push(n("attn_norm.weight"), vec![HIDDEN], Leaf::BF16);
        }
        if (6..18).contains(&l) {
            for g in ["attn", "k", "v", "mlp"] {
                push(
                    n(&format!("controllers.{g}.down_weight")),
                    vec![64, 2 * HIDDEN],
                    Leaf::BF16,
                );
                push(
                    n(&format!("controllers.{g}.forget_weight")),
                    vec![HIDDEN, 64],
                    Leaf::BF16,
                );
                push(
                    n(&format!("controllers.{g}.gain_weight")),
                    vec![HIDDEN, 64],
                    Leaf::BF16,
                );
            }
        }
        for (stem, rows, cols) in [("w13", 2 * INTER, HIDDEN), ("w2", HIDDEN, INTER)] {
            let e = |leaf: &str| n(&format!("mlp.experts.{stem}_weight{leaf}"));
            if l < MX_FROM {
                push(e(""), vec![EXPERTS, rows, cols / 2], Leaf::U8);
                push(e("_scale"), vec![EXPERTS, rows, cols / 16], Leaf::E4M3);
                push(e("_amax"), vec![EXPERTS], Leaf::F32);
                push(e("_outer_scale_denominator"), vec![1], Leaf::F32);
            } else {
                push(e(""), vec![EXPERTS, rows, cols], Leaf::E4M3);
                push(e("_scale"), vec![EXPERTS, rows, cols / 32], Leaf::U8);
            }
        }
    }
    out
}

fn bytes_of(leaf: Leaf) -> u64 {
    match leaf {
        Leaf::F32 => 4,
        Leaf::BF16 => 2,
        Leaf::E4M3 => 1,
        l if l == Leaf::U8 => 1,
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

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("inkling_2_import_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("{}: {why}", dir.display()));
    dir
}

struct Types<'a>(&'a ztensor::Source);

impl CheckpointTypes for Types<'_> {
    fn tensor_type(&self, name: &str) -> Option<TensorType> {
        let tensor = self.0.get(name)?;
        let encoding = checkpoint::file::encoding_of(&tensor).ok()?;
        Some(TensorType {
            shape: tensor.shape().iter().map(|&n| n as i64).collect(),
            encoding,
        })
    }
}

fn type_checks(
    deployment: &str,
    contract: &ModelContract,
    src: &ztensor::Source,
) -> checkpoint::plan::LoadPlan {
    let types = Types(src);
    let mut resolver = Resolver::new(&types, Partition::WHOLE);
    for tensor in &contract.tensors {
        let ty = resolver
            .infer(&tensor.expr, &tensor.name)
            .unwrap_or_else(|why| panic!("{deployment}: `{}` does not type: {why}", tensor.name));
        if let Some(shape) = &tensor.shape {
            assert_eq!(&ty.shape, shape, "{deployment}: `{}`'s shape", tensor.name);
        }
        assert_eq!(
            ty.encoding, tensor.encoding,
            "{deployment}: `{}`'s encoding",
            tensor.name
        );
        resolver.publish(&tensor.name, ty);
    }
    let metadata = checkpoint::file::zt::describe(src)
        .unwrap_or_else(|why| panic!("the source does not describe: {why}"));
    let plan = checkpoint::plan::compile(&metadata, contract, StorageTarget::default())
        .unwrap_or_else(|why| {
            panic!("{deployment}: the contract does not lower to a load plan: {why}")
        });
    assert!(!plan.instrs.is_empty());
    plan
}

/// The release's bytes: (its routed experts', the rest's).
fn source_bytes(tensors: &[Named]) -> (u64, u64) {
    let mut experts = 0;
    let mut rest = 0;
    for (name, shape, leaf) in tensors {
        let bytes = shape.iter().product::<u64>() * bytes_of(*leaf);
        if name.contains(".mlp.experts.") {
            experts += bytes;
        } else {
            rest += bytes;
        }
    }
    (experts, rest)
}

#[test]
fn the_inkling_2_import_reads_the_release() {
    let dir = scratch();
    let tensors = release();
    let src = synthetic(&dir, &tensors);
    let (expert_source, rest_source) = source_bytes(&tensors);
    for deployment in [FULL, MINI, MINI_WHOLE] {
        let row = poem_compiler::catalog::deployment(deployment)
            .unwrap_or_else(|| panic!("the catalog ships `{deployment}`"));
        let contract = row
            .contract(&src, Platform::Metal)
            .unwrap_or_else(|why| panic!("`{deployment}` does not read the release: {why}"));
        let plan = type_checks(deployment, &contract, &src);
        if deployment == FULL {
            // What an import lands (and a dry run states): every expert
            // widened to bf16, not the NVFP4 and MXFP8 bytes it reads.
            let experts = LAYERS * EXPERTS * (2 * INTER * HIDDEN + HIDDEN * INTER) * 2;
            let published = plan.published_bytes();
            assert!(
                published >= experts && published <= experts + 2 * rest_source,
                "{deployment} publishes {published} bytes: its widened experts ({experts}) \
                 and at most twice the rest of the release ({rest_source})"
            );
            assert!(
                published > 2 * expert_source,
                "the widened experts outweigh their stored codes ({expert_source}) by far"
            );
        }
        let widened_mx = contract
            .tensors
            .iter()
            .any(|t| t.name.ends_with(".exps_f32"));
        assert_eq!(
            widened_mx,
            deployment != MINI,
            "`{deployment}` widens MXFP8 experts only where it reads the release's last layers"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
