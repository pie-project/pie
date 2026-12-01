#![cfg(all(feature = "device", feature = "cuda"))]

//! Phase K4 Hard Exit Gate on L40S GPU:
//! 1. Broken `$PIE_HOME/kernels/` `.poem` overlay atomically rolls back to the
//!    clean built-in catalog so `Shell::load` + `fire` succeeds on L40S GPU
//!    matching baseline logits (`cos >= 0.999999`).
//! 2. Non-compiling `.cu` overlay overriding `fused.rmsnorm` fails cleanly at
//!    NVRTC compile time (`Shell::load` returns `Err(...)`, zero panic/crash),
//!    and `no_kernels: true` falls back cleanly to Layer-0 Reference Floor.

use std::path::{Path, PathBuf};

use crate::common::fnv;
use backend_cuda::{Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::{ParamSource, Trace};

const CEILING: u32 = 256;
const OPS_ONLY: &str = "[compiler]\nsynth_regions = false\nsynth_anchors = false\n";

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct EnvGuard {
    prev: Option<std::ffi::OsString>,
}

impl EnvGuard {
    fn set_pie_home(dir: &Path) -> Self {
        let prev = std::env::var_os("PIE_HOME");
        #[allow(unsafe_code)]
        // SAFETY: test-only serialized environment mutation restored on Drop.
        unsafe {
            std::env::set_var("PIE_HOME", dir);
        }
        Self { prev }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        #[allow(unsafe_code)]
        // SAFETY: restores the prior `PIE_HOME` value captured before the test mutated it.
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var("PIE_HOME", v),
                None => std::env::remove_var("PIE_HOME"),
            }
        }
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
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
        let norm = param.name.ends_with("norm");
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
fn a_k4_broken_user_overlay_falls_back_safely_on_gpu() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    let dir = std::env::temp_dir().join(format!("pie-k4-overlay-gpu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let _scratch = Scratch(dir.clone());

    let base_trace = poem_compiler::catalog::trace_of(
        "qwen3-micro-text",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );
    let ckpt = dir.join("qwen3-micro-text.zt");
    write_checkpoint(&ckpt, &base_trace);

    let source = ztensor::Source::open(&ckpt).expect("open checkpoint");
    let contract = poem::import::own_contract(&source, &base_trace.params, 1, Platform::Cuda)
        .expect("contract");
    drop(source);

    let prompt = [7u32, 13, 19, 29];
    let word = base_trace
        .facts
        .word(&Request::new(prompt.len() as u32, false));

    let fire_with = |no_kernels: bool| -> Result<Vec<f32>, String> {
        let knobs = backend_cuda::Knobs {
            chip: Some(backend_cuda::chip::profile(OPS_ONLY)),
            profiles: Some(dir.clone()),
            no_kernels,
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
        .map_err(|e| e.to_string())?;
        shell.open(0).map_err(|e| e.to_string())?;
        shell
            .fire(&[Lane {
                slot: 0,
                word,
                tokens: &prompt,
            }])
            .map(|mut out| out.remove(0))
            .map_err(|e| e.to_string())
    };

    // Baseline clean built-in run.
    let baseline = fire_with(false).expect("baseline fire");

    // 1. Broken `.poem` syntax in `$PIE_HOME/kernels/` -> atomic rollback to built-in!
    let bad_poem_home = dir.join("bad_poem_home");
    std::fs::create_dir_all(bad_poem_home.join("kernels/cuda/elemwise")).unwrap();
    std::fs::write(
        bad_poem_home.join("kernels/cuda/elemwise/broken.poem"),
        "def invalid_syntax(:\n    ???\n",
    )
    .unwrap();
    {
        let _guard = EnvGuard::set_pie_home(&bad_poem_home);
        let recovered =
            fire_with(false).expect("broken .poem overlay must atomically roll back to built-ins");
        let cos = cosine(&baseline, &recovered);
        eprintln!("[K4 Overlay Fallback] broken .poem -> built-in cos={cos:.6}");
        assert!(
            cos >= 0.999999,
            "expected exact built-in recovery, got cos={cos}"
        );
    }

    // 2. Non-compiling `.cu` overlay overriding `fused.rmsnorm` -> returns clean
    //    error on load (no crash/panic), and `no_kernels: true` falls back cleanly
    //    to the Layer-0 Reference Floor!
    let bad_cu_home = dir.join("bad_cu_home");
    std::fs::create_dir_all(bad_cu_home.join("kernels/cuda/elemwise")).unwrap();
    std::fs::write(
        bad_cu_home.join("kernels/cuda/elemwise/bad_norm.cu"),
        "extern \"C\" __global__ void pie_bad_norm() { THIS_WILL_NOT_COMPILE_INTENTIONALLY; }\n",
    )
    .unwrap();
    std::fs::write(
        bad_cu_home.join("kernels/cuda/elemwise/bad_norm.poem"),
        r#"
def _bad_norm(call, dev):
    return launch(
        source = "bad_norm.cu",
        entry = "pie_bad_norm",
        grid = [call.bucket_rows, 1, 1],
        block = [32, 1, 1],
        args = [],
    )

kernel(
    "fused.rmsnorm",
    target = "cuda",
    stage = "post_chain",
    unconditional = True,
    variants = [variant(when = {"x.dtype": dtype.bf16}, configure = _bad_norm)],
)
"#,
    )
    .unwrap();
    {
        let _guard = EnvGuard::set_pie_home(&bad_cu_home);
        let err = fire_with(false).expect_err("broken .cu overlay must return clean NVRTC error");
        eprintln!("[K4 Overlay Failure] broken .cu cleanly rejected at load: {err}");

        let floor = fire_with(true).expect("no_kernels Reference Floor must bypass broken overlay");
        let cos = cosine(&baseline, &floor);
        eprintln!("[K4 Overlay Fallback] --no-kernels Reference Floor cos={cos:.6}");
        assert!(cos >= 0.9999, "Reference Floor fallback cos={cos}");
    }
}
