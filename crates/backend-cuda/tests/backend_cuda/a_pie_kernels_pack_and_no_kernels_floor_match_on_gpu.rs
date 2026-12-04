#![cfg(all(feature = "device", feature = "cuda"))]

//! Real L40S GPU verification of `N6.2`:
//! 1. `--no-kernels` Reference Floor (`Knobs::no_kernels = true`) attaches **0**
//!    `Binding::Pack` covers and executes `qwen3-micro-text` purely on the
//!    Reference Floor with CUDA Graphs armed.
//! 2. Consolidated `pie-kernels-cuda` `PieKernelVtable` pack registers its
//!    entries (`fused.rmsnorm`, `fused.residual_add`, `fused.residual_add_rmsnorm`,
//!    `fused.softcap`) in `LoadedPacks`, dispatches through `PieKernelVtable` +
//!    borrowed `PieBackendHandles`, and matches Reference Floor logits on real L40S!

use std::path::{Path, PathBuf};

use crate::common::fnv;
use backend_cuda::{Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::{Binding, ParamSource, Trace};

const CEILING: u32 = 256;
const OPS_ONLY: &str = "[compiler]\nsynth_regions = false\nsynth_anchors = false\n";

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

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
fn a_pie_kernels_pack_and_no_kernels_floor_match_on_gpu() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    let dir = std::env::temp_dir().join(format!("pie-n62-floor-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let _scratch = Scratch(dir.clone());
    let ckpt = dir.join("qwen3-micro-text.zt");

    let base_trace = poem_compiler::catalog::trace_of(
        "qwen3-micro-text",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );
    write_checkpoint(&ckpt, &base_trace);

    let source = ztensor::Source::open(&ckpt).expect("open checkpoint");
    let contract = poem::import::own_contract(&source, &base_trace.params, 1, Platform::Cuda)
        .expect("contract");
    drop(source);

    let prompt = [7u32, 13, 19, 29];
    let word = base_trace
        .facts
        .word(&Request::new(prompt.len() as u32, false));

    // 1. `--no-kernels` Reference Floor (`0` Binding::Pack covers).
    let floor_logits = {
        let knobs = backend_cuda::Knobs {
            chip: Some(backend_cuda::chip::profile(OPS_ONLY)),
            profiles: Some(dir.clone()),
            no_kernels: true,
            ..Default::default()
        };
        let mut shell = Shell::load(backend_cuda::Boot {
            knobs,
            ..crate::common::boot(
                base_trace.clone(),
                &contract,
                &ckpt,
                Budget::new(1, CEILING),
                CEILING,
                1,
            )
        })
        .expect("--no-kernels Reference Floor Shell::load");

        let pack_covers = shell
            .trace()
            .covers
            .iter()
            .filter(|c| {
                c.candidates
                    .iter()
                    .any(|cand| matches!(cand.binding, Binding::Pack(_)))
            })
            .count();
        assert_eq!(
            pack_covers, 0,
            "--no-kernels Reference Floor MUST attach 0 Binding::Pack covers"
        );
        assert!(
            !shell.armed_buckets().is_empty(),
            "--no-kernels Reference Floor must still arm CUDA Graphs"
        );

        shell.open(0).expect("open slot 0");
        shell
            .fire(&[Lane {
                slot: 0,
                word,
                tokens: &prompt,
            }])
            .expect("Reference Floor fire")
            .remove(0)
    };

    // 2. Consolidated `pie-kernels-cuda` pack active (`PieKernelVtable` dispatch).
    let pack_logits = {
        let knobs = backend_cuda::Knobs {
            chip: Some(backend_cuda::chip::profile(OPS_ONLY)),
            profiles: Some(dir.clone()),
            no_kernels: false,
            ..Default::default()
        };
        let mut shell = Shell::load(backend_cuda::Boot {
            knobs,
            ..crate::common::boot(
                base_trace.clone(),
                &contract,
                &ckpt,
                Budget::new(1, CEILING),
                CEILING,
                1,
            )
        })
        .expect("pie-kernels-cuda Shell::load");

        assert!(
            shell.plugin_count() >= 4,
            "expected consolidated pie-kernels-cuda static vtables registered, got {}",
            shell.plugin_count()
        );
        let pack_covers = shell
            .trace()
            .covers
            .iter()
            .filter(|c| {
                c.candidates
                    .iter()
                    .any(|cand| matches!(cand.binding, Binding::Pack(_)))
            })
            .count();
        assert!(pack_covers > 0, "expected active Binding::Pack covers");

        shell.open(0).expect("open slot 0");
        shell
            .fire(&[Lane {
                slot: 0,
                word,
                tokens: &prompt,
            }])
            .expect("pie-kernels-cuda fire")
            .remove(0)
    };

    assert_eq!(floor_logits.len(), pack_logits.len());
    let max_diff = floor_logits
        .iter()
        .zip(&pack_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 5e-2,
        "--no-kernels Reference Floor vs pie-kernels-cuda diverged: max_diff={max_diff}"
    );
}
