//! `Expr::Sum`: a tensor summed over some of its axes, each kept at extent 1
//! and the sum held in f32, read back through a per-block scale (a weight
//! norm's `g / ‖v‖` broadcast over the axes it summed).

use checkpoint::contract::{Expr, ModelContract, TensorContract, UnaryOp};
use checkpoint::file::{File, Metadata, RawTensor};
use checkpoint::plan::StorageTarget;
use checkpoint::plan::compile as compile_load_plan;
use checkpoint::types::{BackendKind, CheckpointFormat, DType, Encoding, FileId, TensorId};

/// A safetensors-like file of f32 planes laid end to end in `dir`.
fn planes(dir: &std::path::Path, planes: &[(&str, Vec<i64>, Vec<f32>)]) -> Metadata {
    let mut bytes = Vec::new();
    let mut tensors = Vec::new();
    for (id, (name, shape, values)) in planes.iter().enumerate() {
        let at = bytes.len() as u64;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        tensors.push(RawTensor {
            id: TensorId(id as u32),
            name: (*name).to_string(),
            file_id: FileId(0),
            file_offset: at,
            span_bytes: bytes.len() as u64 - at,
            shape: shape.clone(),
            encoding: Encoding::Raw(DType::F32),
            profile: None,
            factors: None,
        });
    }
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
    Metadata {
        files: vec![File {
            id: FileId(0),
            path: "model.safetensors".to_string(),
            size_bytes: bytes.len() as u64,
            format: CheckpointFormat::Safetensors,
        }],
        tensors,
    }
}

fn contract(tensors: Vec<TensorContract>) -> ModelContract {
    ModelContract {
        groups: Vec::new(),
        alignment: 1,
        tensors,
        factors: Default::default(),
    }
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn scratch(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("pie_sum_{tag}_{}", std::process::id()))
}

/// `v` of shape [2, 2, 3], row-major.
const V: [f32; 12] = [
    1.0, -2.0, 0.5, 3.0, 4.0, -1.5, 0.0, 2.0, 2.5, -1.0, 1.0, 3.5,
];

#[test]
fn a_sum_keeps_each_summed_axis_at_extent_one() {
    let dir = scratch("axes");
    let metadata = planes(&dir, &[("v", vec![2, 2, 3], V.to_vec())]);
    let plan = compile_load_plan(
        &metadata,
        &contract(vec![
            TensorContract::new(
                "over_taps",
                Expr::src("v").sum(vec![0, 1]),
                vec![1, 1, 3],
                Encoding::Raw(DType::F32),
            ),
            TensorContract::new(
                "over_rows",
                Expr::src("v").sum(vec![2]),
                vec![2, 2, 1],
                Encoding::Raw(DType::F32),
            ),
        ]),
        StorageTarget::default(),
    )
    .unwrap();
    let storage = checkpoint::executor::Execution::new(&plan, &dir)
        .run()
        .expect("the sums execute");
    let at = |name: &str| f32s(storage.tensors.get(name).expect("materialized"));
    // Over the first two axes: each tap's four values.
    assert_eq!(at("over_taps"), vec![3.0, 5.0, 5.0]);
    // Over the last: each row's three.
    assert_eq!(at("over_rows"), vec![-0.5, 5.5, 4.5, 3.5]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_weight_norm_scales_through_the_sum_it_takes() {
    let dir = scratch("norm");
    let g = vec![2.0_f32, 0.5, 3.0];
    let metadata = planes(
        &dir,
        &[
            ("v", vec![2, 2, 3], V.to_vec()),
            ("g", vec![1, 1, 3], g.clone()),
        ],
    );
    let f32_raw = || Encoding::Raw(DType::F32);
    let plan = compile_load_plan(
        &metadata,
        &contract(vec![
            TensorContract::new(
                "v.sq",
                Expr::src("v").unary(UnaryOp::Square),
                vec![2, 2, 3],
                f32_raw(),
            ),
            TensorContract::new(
                "v.ss",
                Expr::out("v.sq").sum(vec![0, 1]),
                vec![1, 1, 3],
                f32_raw(),
            ),
            TensorContract::new(
                "v.rnorm",
                Expr::out("v.ss").unary(UnaryOp::Rsqrt),
                vec![1, 1, 3],
                f32_raw(),
            ),
            TensorContract::new(
                "v.unit",
                Expr::src("v").scale_per_block(Expr::out("v.rnorm")),
                vec![2, 2, 3],
                f32_raw(),
            ),
            TensorContract::new("g.held", Expr::src("g"), vec![1, 1, 3], f32_raw()),
            TensorContract::new(
                "w",
                Expr::out("v.unit").scale_per_block(Expr::out("g.held")),
                vec![2, 2, 3],
                f32_raw(),
            ),
        ]),
        StorageTarget::default(),
    )
    .unwrap();
    let storage = checkpoint::executor::Execution::new(&plan, &dir)
        .run()
        .expect("the weight norm executes");
    let w = f32s(storage.tensors.get("w").expect("materialized"));
    // torch's weight_norm(dim=2): w[:, :, k] = g[k] * v[:, :, k] / ‖v[:, :, k]‖.
    for (at, (&v, &got)) in V.iter().zip(&w).enumerate() {
        let k = at % 3;
        let norm = (0..4).map(|r| V[r * 3 + k].powi(2)).sum::<f32>().sqrt();
        let want = g[k] * v / norm;
        assert!((got - want).abs() < 1e-5, "element {at}: {got} not {want}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_sum_of_bf16_values_is_held_in_f32() {
    let dir = scratch("bf16");
    let metadata = planes(&dir, &[("v", vec![2, 2, 3], V.to_vec())]);
    let summed = contract(vec![
        TensorContract::new(
            "v.bf16",
            Expr::src("v").cast(Encoding::Raw(DType::Bf16)),
            vec![2, 2, 3],
            Encoding::Raw(DType::Bf16),
        ),
        TensorContract::new(
            "s",
            Expr::out("v.bf16").sum(vec![0, 1]),
            vec![1, 1, 3],
            Encoding::Raw(DType::Bf16),
        ),
    ]);
    let err = compile_load_plan(&metadata, &summed, StorageTarget::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("F32"), "a sum declared bf16 is refused: {err}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_sum_refuses_an_axis_out_of_range_or_named_twice() {
    let dir = scratch("refuse");
    let metadata = planes(&dir, &[("v", vec![2, 2, 3], V.to_vec())]);
    for (axes, why) in [
        (vec![3], "Sum over axis 3 of a rank-3 tensor"),
        (vec![0, 0], "Sum names axis 0 twice"),
        (vec![], "Sum names no axis"),
    ] {
        let err = compile_load_plan(
            &metadata,
            &contract(vec![TensorContract::new(
                "s",
                Expr::src("v").sum(axes.clone()),
                vec![1, 2, 3],
                Encoding::Raw(DType::F32),
            )]),
            StorageTarget::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains(why), "{axes:?}: {err}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_serving_target_without_the_sum_refuses_it_at_plan_time() {
    let dir = scratch("mask");
    let metadata = planes(&dir, &[("v", vec![2, 2, 3], V.to_vec())]);
    let summed = contract(vec![TensorContract::new(
        "s",
        Expr::src("v").sum(vec![0, 1]),
        vec![1, 1, 3],
        Encoding::Raw(DType::F32),
    )]);
    let target = |backend, tile_map_mask| StorageTarget {
        backend,
        tile_map_mask,
        ..StorageTarget::default()
    };
    for (backend, mask) in [
        (BackendKind::Vulkan, checkpoint::plan::VULKAN_TILE_MAP_MASK),
        (BackendKind::Wgpu, checkpoint::plan::WGPU_TILE_MAP_MASK),
    ] {
        let err = compile_load_plan(&metadata, &summed, target(backend, mask))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("would sum a weight over axes"),
            "{backend:?}: {err}"
        );
    }
    for (backend, mask) in [
        (BackendKind::Cuda, checkpoint::plan::CUDA_TILE_MAP_MASK),
        (BackendKind::Metal, checkpoint::plan::METAL_TILE_MAP_MASK),
        (
            BackendKind::Unknown,
            checkpoint::plan::CONVERT_TILE_MAP_MASK,
        ),
    ] {
        compile_load_plan(&metadata, &summed, target(backend, mask))
            .unwrap_or_else(|err| panic!("{backend:?} compiles the sum: {err}"));
    }
    std::fs::remove_dir_all(&dir).ok();
}
