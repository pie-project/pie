#![cfg(all(feature = "device", feature = "cuda"))]

//! Zero-rebuild `.star` drop-in kernel overlay & live-GPU execution gate (`N6.0`):
//! 1. Evaluates a drop-in user `patterns/*.star` + `cuda/optim.star` folder via
//!    [`poem_compiler::kernels::overlay_user_dir`] (the exact loader `$PIE_HOME/kernels/`
//!    runs at native startup, with zero `.piepack` binary format and zero Rust rebuilds).
//! 2. Verifies Pattern-by-Tracing binds canonical `BoundCall` covers on `qwen3-micro-text`,
//!    infers `ExecCapability::CaptureSafe` vs `ExecCapability::EagerOnly` from `abi`,
//!    and updates `plan_consensus_digest`.
//! 3. Runs live-GPU inference on `qwen3-micro-text` comparing primitive (`fuse_chains = false`,
//!    `synth_regions = false`) baseline vs `.star`-catalog `fused.residual_add_rmsnorm` with
//!    CUDA Graphs armed, verifying exact logit parity within bf16 tolerance.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::common::fnv;
use backend_cuda::{Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::{ExecCapability, ParamSource, Trace, plan_consensus_digest};

const CEILING: u32 = 256;
const OPS_ONLY: &str = "[compiler]\nsynth_regions = false\nsynth_anchors = false\n";

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const USER_PATTERN_STAR: &str = r#"
load("//lib/elemwise.poem", "residual_add")
load("//lib/norm.poem", "rmsnorm", "rmsnorm_plus_one")

def _pat_custom_res_norm(plus_one):
    def trace(p):
        x, y, w = p.rows("x", 64), p.rows("y", 64), p.weight("weight", [64])
        eps = p.f32("eps")
        s = residual_add(x, y)
        p.export("y_out", s)
        out = rmsnorm_plus_one(s, w, eps) if plus_one else rmsnorm(s, w, eps)
        p.export("out", out)
        p.const_bool("plus_one", plus_one)
    return trace

pattern_def(
    symbol = "custom.star_residual_rmsnorm",
    patterns = [_pat_custom_res_norm(False), _pat_custom_res_norm(True)],
    ins = ["x", "y", "weight"],
    outs = ["y_out", "out"],
    attrs = ["plus_one", "eps"],
    priority = 500,
)
"#;

const USER_OPTIM_STAR: &str = r#"
optim(
    symbol = "custom.star_residual_rmsnorm",
    target = "cuda",
    stage = "pre",
    priority = 500,
    unconditional = True,
    inplace = {"y_out": "y"},
    abi = [TENSOR_OR_SCALAR, BUCKET_ROWS, DEVICE_WINDOW_PTR],
    cost_us = 0.75,
)

optim(
    symbol = "fused.softcap",
    target = "cuda",
    stage = "post_chain",
    unconditional = False,
    abi = [HOST_LIVE_ROWS],
    cost_us = 0.5,
)
"#;

fn write_checkpoint(path: &Path, trace: &Trace) {
    let mut writer = ztensor::Writer::create(path).expect("checkpoint writer");
    let mut planes: Vec<_> = trace
        .params
        .iter()
        .filter(|param| param.source == ParamSource::Checkpoint)
        .collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    for param in planes {
        let wide = match param.dtype {
            Dtype::Bf16 => false,
            Dtype::F32 => true,
            other => panic!("unexpected param dtype {other:?}"),
        };
        let count: usize = param.shape.iter().product::<u64>() as usize;
        let norm = crate::common::is_norm_plane(&param.name);
        let mut seed = fnv(&param.name);
        let mut bytes = Vec::with_capacity(count * if wide { 4 } else { 2 });
        for _ in 0..count {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let value = if norm { 1.0 + 0.05 * unit } else { 0.08 * unit };
            if wide {
                bytes.extend_from_slice(&value.to_le_bytes());
            } else {
                bytes.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        writer
            .add(
                param.name.as_str(),
                param.shape.clone(),
                if wide {
                    ztensor::Leaf::F32
                } else {
                    ztensor::Leaf::BF16
                },
                &bytes,
            )
            .expect("write param");
    }
    writer.finish().expect("finish checkpoint");
}

#[test]
fn a_star_piepack_loads_without_rebuilding_rust() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    let dir = std::env::temp_dir().join(format!("pie-n6-star-overlay-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _scratch = Scratch(dir.clone());
    let kernels_dir = dir.join("kernels");
    std::fs::create_dir_all(kernels_dir.join("patterns")).expect("mkdir patterns");
    std::fs::create_dir_all(kernels_dir.join("cuda")).expect("mkdir cuda");
    std::fs::write(
        kernels_dir.join("patterns/custom_res_norm.poem"),
        USER_PATTERN_STAR,
    )
    .expect("write pattern poem");
    std::fs::write(kernels_dir.join("cuda/optim.poem"), USER_OPTIM_STAR).expect("write optim poem");

    // 1. Overlay user `.star` drop-ins onto the built-in static catalog (zero Rust rebuild).
    let mut patterns = poem_compiler::kernels::builtin_patterns().to_vec();
    let mut specs = poem_compiler::kernels::builtin_specs("cuda").to_vec();
    poem_compiler::kernels::try_overlay_user_dir(&kernels_dir, "cuda", &mut patterns, &mut specs)
        .expect("overlay user .star dir");

    let custom_spec = specs
        .iter()
        .find(|s| s.symbol == "custom.star_residual_rmsnorm")
        .expect("user custom pattern spec overlaid");
    assert_eq!(
        custom_spec.abi.infer_capability(),
        ExecCapability::CaptureSafe
    );

    let eager_spec = specs
        .iter()
        .find(|s| s.symbol == "fused.softcap")
        .expect("overlaid fused.softcap present");
    assert_eq!(eager_spec.abi.infer_capability(), ExecCapability::EagerOnly);

    let base_trace = poem_compiler::catalog::trace_of(
        "qwen3-micro-text",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );

    let builtin_cat = poem_compiler::kernels::builtin_catalog("cuda");
    let builtin_fused = poem_compiler::fuse::select::annotate_specs(
        base_trace.clone(),
        &builtin_cat,
        &BTreeMap::new(),
    );
    let builtin_digest = plan_consensus_digest(&builtin_fused, &builtin_cat.specs);

    let overlaid_cat = poem_compiler::fuse::select::CompiledCatalog::compile(patterns, specs);
    let overlaid_fused = poem_compiler::fuse::select::annotate_specs(
        base_trace.clone(),
        &overlaid_cat,
        &BTreeMap::new(),
    );
    let custom_covers = overlaid_fused
        .covers
        .iter()
        .filter(|c| {
            c.candidates.iter().any(|cand| {
                cand.call
                    .as_ref()
                    .is_some_and(|call| call.symbol == "custom.star_residual_rmsnorm")
            })
        })
        .count();
    assert!(
        custom_covers > 0,
        "Pattern-by-Tracing overlay must match custom.star_residual_rmsnorm on qwen3-micro-text"
    );
    let overlaid_digest = plan_consensus_digest(&overlaid_fused, &overlaid_cat.specs);
    assert_ne!(
        overlaid_digest, builtin_digest,
        "plan consensus digest must change when user .star overlay supersedes built-in covers"
    );

    // 2. Live-GPU verification on `qwen3-micro-text`: primitive baseline vs static `.star`
    //    catalog (`fused.residual_add_rmsnorm` active, CUDA Graphs armed).
    let container = dir.join("model.zt");
    write_checkpoint(&container, &base_trace);

    let run_shell = |fuse_chains: bool| -> (Vec<f32>, usize, usize) {
        let source = ztensor::Source::open(&container).expect("open checkpoint");
        let contract = poem::import::own_contract(&source, &base_trace.params, 1, Platform::Cuda)
            .expect("contract");
        drop(source);
        let mut knobs = backend_cuda::Knobs {
            chip: Some(backend_cuda::chip::profile(OPS_ONLY)),
            profiles: Some(dir.clone()),
            ..Default::default()
        };
        knobs.diagnostics.fuse_chains = fuse_chains;
        let mut shell = Shell::load(backend_cuda::Boot {
            knobs,
            ..crate::common::boot(
                base_trace.clone(),
                &contract,
                &container,
                Budget::new(1, CEILING),
                CEILING,
                1,
            )
        })
        .expect("shell loads");

        let res_norm_covers = shell
            .trace()
            .covers
            .iter()
            .filter(|c| {
                c.candidates.iter().any(|cand| {
                    cand.call
                        .as_ref()
                        .is_some_and(|call| call.symbol == "fused.residual_add_rmsnorm")
                })
            })
            .count();
        let armed = shell.armed_buckets().len();

        shell.open(0).expect("open slot 0");
        let prompt = [11u32, 23, 37, 41, 53];
        let word = base_trace
            .facts
            .word(&Request::new(prompt.len() as u32, false));
        let mut out = shell
            .fire(&[Lane {
                slot: 0,
                word,
                tokens: &prompt,
            }])
            .expect("fire");
        (out.remove(0), res_norm_covers, armed)
    };

    let (base_logits, base_covers, _) = run_shell(false);
    assert_eq!(base_covers, 0);

    let (star_logits, star_covers, armed_count) = run_shell(true);
    assert!(
        star_covers > 0,
        "built-in .star catalog must attach fused.residual_add_rmsnorm covers"
    );
    assert!(
        armed_count > 0,
        "CUDA graphs must arm with CaptureSafe .star covers"
    );
    assert_eq!(base_logits.len(), star_logits.len());

    let max_diff = base_logits
        .iter()
        .zip(&star_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 5e-2,
        "logits from .star catalog diverged: max_diff={max_diff} (star_covers={star_covers})"
    );
}
