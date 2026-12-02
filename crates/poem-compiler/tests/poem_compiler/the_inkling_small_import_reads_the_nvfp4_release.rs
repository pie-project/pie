//! Inkling-Small's 4-bit deployments read the NVFP4 release
//! (thinkingmachines/Inkling-Small-NVFP4) as it is laid out, against a
//! synthetic partition of its text tower (every tensor at its released
//! name, shape and encoding, no bytes): the routed experts of layers 3-41
//! NVFP4 (e2m1 codes, an e4m3 scale a 16, an f32 scale an expert), layer 2's
//! bf16, the dense, shared and attention projections bf16. The whole model
//! and its miniature each type and lower to a load plan, and the whole
//! model's published bytes are its MLPs at u4g64 and the rest at bf16, or,
//! keeping the release's NVFP4 (its shared experts and layer 2's encoded),
//! its experts at NVFP4 and the rest at bf16.

use std::path::{Path, PathBuf};

use checkpoint::contract::infer::{CheckpointTypes, Resolver};
use checkpoint::contract::{ModelContract, Partition, TensorType};
use checkpoint::plan::StorageTarget;
use poem::Platform;
use ztensor::Leaf;
use ztensor::provide::{Catalog, Entry, Location, Store, StoreId};

const FULL: &str = "inkling-small-bf16-u4g64-kv-bf16";
const MINI: &str = "inkling-small-mini-l7-e8-bf16-u4g64-kv-bf16";
const NATIVE: &str = "inkling-small-bf16-nvfp4-kv-bf16";
const NATIVE_MINI: &str = "inkling-small-mini-l7-e8-bf16-nvfp4-kv-bf16";

const LAYERS: u64 = 42;
const HIDDEN: u64 = 4096;
const VOCAB: u64 = 201_024;
const EXPERTS: u64 = 256;
const SHARED: u64 = 2;
const INTER: u64 = 2048;
const DENSE_INTER: u64 = 16_384;
const DENSE: u64 = 2;
/// The first layer whose routed experts the release stores as NVFP4.
const NVFP4_FROM: u64 = 3;

type Named = (String, Vec<u64>, Leaf);

fn release() -> Vec<Named> {
    let mut out: Vec<Named> = Vec::new();
    let mut push = |name: String, shape: Vec<u64>, leaf: Leaf| {
        out.push((format!("model.llm.{name}"), shape, leaf))
    };
    push("embed.weight".into(), vec![VOCAB, HIDDEN], Leaf::BF16);
    push("unembed.weight".into(), vec![VOCAB, HIDDEN], Leaf::BF16);
    push("embed_norm.weight".into(), vec![HIDDEN], Leaf::BF16);
    push("norm.weight".into(), vec![HIDDEN], Leaf::BF16);
    for l in 0..LAYERS {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        let global = (l + 1) % 6 == 0;
        push(n("attn.wq_du.weight"), vec![HIDDEN, HIDDEN], Leaf::BF16);
        push(n("attn.wk_dv.weight"), vec![1024, HIDDEN], Leaf::BF16);
        push(n("attn.wv_dv.weight"), vec![1024, HIDDEN], Leaf::BF16);
        push(n("attn.wo_ud.weight"), vec![HIDDEN, HIDDEN], Leaf::BF16);
        push(n("attn.wr_du.weight"), vec![512, HIDDEN], Leaf::BF16);
        push(n("attn.q_norm.weight"), vec![128], Leaf::BF16);
        push(n("attn.k_norm.weight"), vec![128], Leaf::BF16);
        push(n("attn.k_sconv.weight"), vec![1024, 1, 4], Leaf::BF16);
        push(n("attn.v_sconv.weight"), vec![1024, 1, 4], Leaf::BF16);
        push(
            n("attn.rel_logits_proj.proj"),
            vec![16, if global { 1024 } else { 512 }],
            Leaf::BF16,
        );
        push(n("attn_norm.weight"), vec![HIDDEN], Leaf::BF16);
        push(n("attn_sconv.weight"), vec![HIDDEN, 1, 4], Leaf::BF16);
        push(n("mlp_norm.weight"), vec![HIDDEN], Leaf::BF16);
        push(n("mlp_sconv.weight"), vec![HIDDEN, 1, 4], Leaf::BF16);
        if l < DENSE {
            push(
                n("mlp.w13_dn.weight"),
                vec![2 * DENSE_INTER, HIDDEN],
                Leaf::BF16,
            );
            push(n("mlp.w2_md.weight"), vec![HIDDEN, DENSE_INTER], Leaf::BF16);
            push(n("mlp.global_scale"), vec![1], Leaf::BF16);
            continue;
        }
        push(
            n("mlp.gate.weight"),
            vec![EXPERTS + SHARED, HIDDEN],
            Leaf::BF16,
        );
        push(n("mlp.gate.bias"), vec![EXPERTS], Leaf::F32);
        push(n("mlp.gate.global_scale"), vec![1], Leaf::F32);
        push(
            n("mlp.shared_experts.shared_w13_weight"),
            vec![SHARED, 2 * INTER, HIDDEN],
            Leaf::BF16,
        );
        push(
            n("mlp.shared_experts.shared_w2_weight"),
            vec![SHARED, HIDDEN, INTER],
            Leaf::BF16,
        );
        for (stem, rows, cols) in [("w13", 2 * INTER, HIDDEN), ("w2", HIDDEN, INTER)] {
            let e = |leaf: &str| n(&format!("mlp.experts.{stem}_weight{leaf}"));
            if l < NVFP4_FROM {
                push(e(""), vec![EXPERTS, rows, cols], Leaf::BF16);
            } else {
                push(e(""), vec![EXPERTS, rows, cols / 2], Leaf::U8);
                push(e(".scale"), vec![EXPERTS, rows, cols / 16], Leaf::E4M3);
                push(e(".scale2"), vec![EXPERTS], Leaf::F32);
                push(e(".input_amax"), vec![1], Leaf::BF16);
                push(e(".original_shape"), vec![3], Leaf::I64);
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
        l if l == Leaf::I64 => 8,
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
    let dir = std::env::temp_dir().join(format!("inkling_small_import_{}", std::process::id()));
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
        // An NVFP4 encode lands its e4m3 scales and f32 tensor scales beside
        // it, under its name, as the plan builder publishes them.
        if let checkpoint::types::Encoding::Quant(spec) = &ty.encoding
            && spec.scheme == checkpoint::types::QuantScheme::Nvfp4E2M1E4M3
            && let Some((cols, lead)) = ty.shape.split_last()
        {
            let raw = |dtype| checkpoint::types::Encoding::Raw(dtype);
            let mut scales = lead.to_vec();
            scales.push(cols / 16);
            resolver.publish(
                &format!("{}.scales", tensor.name),
                TensorType {
                    shape: scales,
                    encoding: raw(checkpoint::types::DType::E4m3),
                },
            );
            resolver.publish(
                &format!("{}.global_scales", tensor.name),
                TensorType {
                    shape: lead.to_vec(),
                    encoding: raw(checkpoint::types::DType::F32),
                },
            );
        }
        resolver.publish(&tensor.name, ty);
    }
    let metadata = checkpoint::file::zt::describe(src)
        .unwrap_or_else(|why| panic!("the source does not describe: {why}"));
    // As `pie model import` lowers it: a streaming decode that encodes the
    // u4g64 codes on the way in (a serving plan never converts).
    let target = StorageTarget {
        tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
        max_tile_bytes: 64 << 20,
        ..StorageTarget::default()
    };
    let plan =
        checkpoint::plan::compile_streaming(&metadata, contract, target).unwrap_or_else(|why| {
            panic!("{deployment}: the contract does not lower to a load plan: {why}")
        });
    assert!(!plan.instrs.is_empty());
    plan
}

#[test]
fn the_inkling_small_import_reads_the_nvfp4_release() {
    let dir = scratch();
    let src = synthetic(&dir, &release());
    for deployment in [FULL, MINI, NATIVE, NATIVE_MINI] {
        let row = poem_compiler::catalog::deployment(deployment)
            .unwrap_or_else(|| panic!("the catalog ships `{deployment}`"));
        let contract = row
            .contract(&src, Platform::Metal)
            .unwrap_or_else(|why| panic!("`{deployment}` does not read the release: {why}"));
        let plan = type_checks(deployment, &contract, &src);
        let native = deployment == NATIVE || deployment == NATIVE_MINI;
        assert_eq!(
            contract
                .tensors
                .iter()
                .any(|t| t.name.ends_with(".w13_weight.bf16")),
            !native,
            "`{deployment}` widens the NVFP4 experts unless it keeps them"
        );
        if deployment == NATIVE {
            // NVFP4 experts: half a byte a weight, an e4m3 scale a 16, an f32
            // tensor scale a row and an input scale an expert; the dense
            // MLPs, attention and tables bf16.
            let banks = (LAYERS - DENSE) * 3 * (EXPERTS + SHARED) * INTER * HIDDEN;
            let rows = (LAYERS - DENSE) * (EXPERTS + SHARED) * (2 * INTER + HIDDEN);
            let nvfp4 =
                banks / 2 + banks / 16 + rows * 4 + (LAYERS - DENSE) * 2 * (EXPERTS + SHARED) * 4;
            let dense = DENSE * 3 * DENSE_INTER * HIDDEN * 2;
            let attention = LAYERS * (2 * HIDDEN * HIDDEN + 2 * 1024 * HIDDEN + 512 * HIDDEN) * 2;
            let tables = (VOCAB + 200_058) * HIDDEN * 2;
            let want = nvfp4 + dense + attention + tables;
            let published = plan.published_bytes();
            assert!(
                published >= want && published < want + (1 << 30),
                "{deployment} publishes {published} bytes; its experts at NVFP4, the rest at \
                 bf16 come to {want}"
            );
        }
        if deployment == FULL {
            // u4g64: half a byte a weight, a bf16 scale and bias a 64.
            let u4g64 = |elements: u64| elements / 2 + elements / 64 * 4;
            let mlps = (LAYERS - DENSE) * 3 * (EXPERTS + SHARED) * INTER * HIDDEN
                + DENSE * 3 * DENSE_INTER * HIDDEN;
            let attention = LAYERS * (2 * HIDDEN * HIDDEN + 2 * 1024 * HIDDEN + 512 * HIDDEN) * 2;
            let tables = (VOCAB + 200_058) * HIDDEN * 2;
            let want = u4g64(mlps) + attention + tables;
            let published = plan.published_bytes();
            assert!(
                published >= want && published < want + (1 << 30),
                "{deployment} publishes {published} bytes; its MLPs at u4g64, its \
                 attention and tables at bf16 come to {want}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
