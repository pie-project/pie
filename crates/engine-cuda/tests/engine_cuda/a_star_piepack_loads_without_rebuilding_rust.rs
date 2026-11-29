#![cfg(all(feature = "device", feature = "cuda"))]

//! M8 Gate Test (Axiom 4.3 — `.star` -> `.piepack` AOT compiler & external pack loader):
//! 1. Compiles a `.star` manifest defining a brand-new custom fused kernel
//!    (`custom.star_residual_rmsnorm` with `BUCKET_ROWS` + `DEVICE_WINDOW_PTR`
//!    and a Tier 2 `spec_eps(1)` scalar, plus an `EagerOnly` `HOST_LIVE_ROWS`
//!    binding) offline into a BLAKE3-verified `.piepack` binary.
//! 2. Loads the external `.piepack` into a live `Shell` via `Knobs::piepack`
//!    with 0 lines of Rust rebuilt (and built-in rules/synth disabled so ONLY
//!    the `.star`-compiled kernel fuses `ResidualAdd + Rmsnorm`), verifying:
//!    - the matcher attaches `Cover`s referencing `custom.star_residual_rmsnorm`,
//!    - M5 types it `CaptureSafe` (and the `HOST_LIVE_ROWS` binding `EagerOnly`),
//!    - CUDA Graphs arm cleanly, and
//!    - live L40S logits match the primitive baseline within bf16 tolerance.
//! 3. Runs the M5 CUDA Graph Sanitizer Gate directly on the `.star`-compiled
//!    kernel: captures at `BucketRows(16)`, replays `live=7, offset=5` with
//!    NaN-poisoned padding rows via `DeviceWindowPtr`, verifying exact live
//!    outputs and untouched poison padding.

use std::path::{Path, PathBuf};

use crate::common::fnv;
use engine_cuda::{Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_exec::sanitize::{POISON_F32_BITS, SanitizerWindow};
use poem_ir::{Binding, BucketRows, DeviceWindowPtr, ExecCapability, ParamSource, Piepack, Trace};

const CEILING: u32 = 256;
const OPS_ONLY: &str = "[compiler]\nsynth_regions = false\nsynth_anchors = false\n";

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const CUSTOM_STAR_MANIFEST: &str = r#"
TARGET = "cuda"

RESIDUAL_RMSNORM_BODY = """
struct Body {
  unsigned spec[2];
  template <class F>
  __device__ __forceinline__ void operator()(F f) const {
    float h[F::N];
    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < F::N; e += 2) {
      h[e]     = f.st(0, e,     f.ld(0, e)     + f.ld(1, e));
      h[e + 1] = f.st(0, e + 1, f.ld(0, e + 1) + f.ld(1, e + 1));
      if (f.valid(e)) ss += h[e] * h[e] + h[e + 1] * h[e + 1];
    }
    f.template flush<0>();
    const float eps = __uint_as_float(this->spec[0]);
    const float w_off = __uint_as_float(this->spec[1]);
    const float r = rsqrtf(f.reduce_sum(ss) / static_cast<float>(f.width) + eps);
#pragma unroll
    for (int e = 0; e < F::N; ++e) {
      f.st(1, e, h[e] * r * (w_off + f.ld(2, e)));
    }
    f.template flush<1>();
  }
};
"""

BINDINGS = [
    binding(
        symbol = "custom.star_residual_rmsnorm",
        ops = [
            "elemwise.cast",
            "elemwise.cast",
            "elemwise.binary",
            "elemwise.cast",
            "elemwise.cast",
            "elemwise.binary",
            "elemwise.reduce",
            "elemwise.fill",
            "elemwise.binary",
            "elemwise.fill",
            "elemwise.binary",
            "elemwise.unary",
            "elemwise.binary",
            "elemwise.binary",
            "elemwise.binary",
            "elemwise.cast",
        ],
        abi = [TENSOR_OR_SCALAR, BUCKET_ROWS, DEVICE_WINDOW_PTR],
        cost_us = 0.75,
        forbids_aliasing = True,
        unconditional = True,
        passes = 2,
        shares = False,
        stem = "star_residual_rmsnorm_v1",
        specs = [spec_eps(4), spec_plus_one(4)],
        ins = 3,
        outs = 2,
        cuda_row_body = RESIDUAL_RMSNORM_BODY,
    ),
    binding(
        symbol = "custom.star_eager_only",
        ops = ["elemwise.softcap"],
        abi = [HOST_LIVE_ROWS],
        cost_us = 0.5,
        builtin = "fused.softcap",
    ),
]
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

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (round >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// Runs the M5 CUDA Graph Sanitizer Gate directly on the `.star`-compiled
/// `custom.star_residual_rmsnorm` kernel:
/// - Capture at `BucketRows(16)` with `DeviceWindowPtr`
/// - Replay at `live = 7, offset = 5` with NaN-poisoned padding rows
/// - Verify live outputs match exact host reference and padding rows stay poison!
fn run_star_kernel_sanitizer_gate(pack: &Piepack) {
    let binding = pack
        .by_symbol("custom.star_residual_rmsnorm")
        .expect("custom binding present");
    assert_eq!(binding.mode, ExecCapability::CaptureSafe);
    let Some(poem_ir::PackPayload::CudaRowBody {
        source,
        passes,
        shares,
        stem,
        ..
    }) = &binding.payload
    else {
        panic!("expected CudaRowBody payload");
    };

    let device = engine_cuda::device::Context::bind(0, None).expect("bind cuda device 0");
    let win = SanitizerWindow::default(); // bucket=16, live=7, offset=5, width=64
    let width = win.width as u32;
    let eps: f32 = 1e-6;
    let hash = kernels_ir::fnv1a64(source.as_bytes());
    let body = kernels_cuda::synth::Body {
        hash,
        source: source.clone(),
        stem: kernels_ir::ShapeStem {
            stem_hash: kernels_ir::fnv1a64(stem.as_bytes()) ^ hash,
            width,
            param_count: 3,
            result_count: 2,
            spec_count: 2,
        },
        specs: vec![
            kernels_ir::SpecScalar::F32(eps),
            kernels_ir::SpecScalar::F32(0.0),
        ],
        passes: *passes,
        shares: *shares,
        table: 0,
        late: 0,
        packed: None,
    };
    let ins_desc = [
        kernels_cuda::synth::In::Rows(Dtype::Bf16),
        kernels_cuda::synth::In::Rows(Dtype::Bf16),
        kernels_cuda::synth::In::Shared(Dtype::Bf16),
    ];
    let outs_desc = [
        kernels_cuda::synth::Out::Rows(Dtype::Bf16),
        kernels_cuda::synth::Out::Rows(Dtype::Bf16),
    ];
    let synth = kernels_cuda::synth::synth_body_typed(&body, &ins_desc, &outs_desc, width, false)
        .expect("synth star body");
    synth.load().expect("NVRTC compile & load star body");

    let poison_bf16: u16 = (POISON_F32_BITS >> 16) as u16; // quiet NaN in bf16
    let mut host_x = vec![poison_bf16; win.bucket * win.width];
    let mut host_y = vec![poison_bf16; win.bucket * win.width];
    let host_w: Vec<u16> = (0..win.width)
        .map(|c| f32_to_bf16(0.9 + (c as f32) * 0.005))
        .collect();
    for r in 0..win.live {
        let dst = (win.offset + r) * win.width;
        for c in 0..win.width {
            host_x[dst + c] = f32_to_bf16(((r * 7 + c) as f32) * 0.015 - 0.5);
            host_y[dst + c] = f32_to_bf16(((r * 3 + c) as f32) * 0.01 - 0.25);
        }
    }
    let to_bytes = |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let poison_out = vec![poison_bf16; win.bucket * win.width];

    let bytes = win.bucket * win.width * 2;
    let mut d_x = engine_cuda::device::Buffer::zeroed(bytes).expect("d_x");
    let mut d_y = engine_cuda::device::Buffer::zeroed(bytes).expect("d_y");
    let mut d_w = engine_cuda::device::Buffer::zeroed(win.width * 2).expect("d_w");
    let mut d_yout = engine_cuda::device::Buffer::zeroed(bytes).expect("d_yout");
    let mut d_norm = engine_cuda::device::Buffer::zeroed(bytes).expect("d_norm");
    let mut d_win = engine_cuda::device::Buffer::zeroed(16).expect("d_win");
    let win_ptr = DeviceWindowPtr(d_win.ptr());
    let bucket_rows = BucketRows(win.bucket as u32);

    d_x.write(0, &to_bytes(&host_x)).expect("upload x");
    d_y.write(0, &to_bytes(&host_y)).expect("upload y");
    d_w.write(0, &to_bytes(&host_w)).expect("upload w");
    d_yout.write(0, &to_bytes(&poison_out)).expect("poison yout");
    d_norm.write(0, &to_bytes(&poison_out)).expect("poison norm");

    let write_win = |d_win: &mut engine_cuda::device::Buffer, live: u32, offset: u32| {
        let raw: Vec<u8> = [live, offset, 1u32, 0u32]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        d_win.write(0, &raw).expect("upload win");
    };

    let t_x = kernels_cuda::Tensor::new(d_x.ptr(), bucket_rows.0, width, Dtype::Bf16);
    let t_y = kernels_cuda::Tensor::new(d_y.ptr(), bucket_rows.0, width, Dtype::Bf16);
    let t_w = kernels_cuda::Tensor::new(d_w.ptr(), 1, width, Dtype::Bf16);
    let t_yout = kernels_cuda::Tensor::new(d_yout.ptr(), bucket_rows.0, width, Dtype::Bf16);
    let t_norm = kernels_cuda::Tensor::new(d_norm.ptr(), bucket_rows.0, width, Dtype::Bf16);
    let ins_planes = [
        kernels_cuda::synth::Plane::rows(&t_x),
        kernels_cuda::synth::Plane::rows(&t_y),
        kernels_cuda::synth::Plane::shared(&t_w),
    ];
    let outs_planes = [
        kernels_cuda::synth::Plane::rows(&t_yout),
        kernels_cuda::synth::Plane::rows(&t_norm),
    ];

    // Warm once before capture, then capture CUDA Graph at BucketRows(16) reading DeviceWindowPtr.
    write_win(&mut d_win, bucket_rows.0, 0);
    device.ctx().arm_stage(win_ptr.0);
    synth
        .fire(device.ctx(), &ins_planes, &outs_planes, bucket_rows.0)
        .expect("warm .star kernel");
    device.synchronize().expect("sync warm");

    let graph = engine_cuda::device::graph::Graph::capture(device.stream(), || {
        device.ctx().arm_stage(win_ptr.0);
        synth
            .fire(device.ctx(), &ins_planes, &outs_planes, bucket_rows.0)
            .map_err(|e| engine_cuda::Fault::Unbound { what: e.to_string() })
    })
    .expect("capture .star kernel in CUDA Graph");
    let exec = graph
        .instantiate(device.stream())
        .expect("instantiate captured .star graph");

    // Re-poison outputs and replay with live=7, offset=5 (padding stays poison!).
    d_yout.write(0, &to_bytes(&poison_out)).expect("re-poison yout");
    d_norm.write(0, &to_bytes(&poison_out)).expect("re-poison norm");
    write_win(&mut d_win, win.live as u32, win.offset as u32);
    exec.launch(device.stream()).expect("replay .star graph");
    device.synchronize().expect("sync");
    device.ctx().arm_stage(0);

    let mut raw_yout = vec![0u8; bytes];
    let mut raw_norm = vec![0u8; bytes];
    d_yout.read(0, &mut raw_yout).expect("read yout");
    d_norm.read(0, &mut raw_norm).expect("read norm");
    let got_yout: Vec<u16> = raw_yout
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let got_norm: Vec<u16> = raw_norm
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();

    for r in 0..win.bucket {
        let base = r * win.width;
        if r < win.offset || r >= win.offset + win.live {
            for c in 0..win.width {
                assert_eq!(
                    got_yout[base + c],
                    poison_bf16,
                    "padding row {r} col {c} in y_out clobbered"
                );
                assert_eq!(
                    got_norm[base + c],
                    poison_bf16,
                    "padding row {r} col {c} in norm clobbered"
                );
            }
        } else {
            let mut ss = 0.0f32;
            let mut hs = Vec::with_capacity(win.width);
            for c in 0..win.width {
                let h = bf16_to_f32(f32_to_bf16(
                    bf16_to_f32(host_x[base + c]) + bf16_to_f32(host_y[base + c]),
                ));
                ss += h * h;
                hs.push(h);
            }
            let inv = (ss / (win.width as f32) + eps).sqrt().recip();
            for c in 0..win.width {
                let got_h = bf16_to_f32(got_yout[base + c]);
                let got_n = bf16_to_f32(got_norm[base + c]);
                assert!(got_h.is_finite() && got_n.is_finite(), "NaN in live row {r} col {c}");
                assert!(
                    (got_h - hs[c]).abs() <= 1e-2,
                    "y_out mismatch at ({r},{c}): got {got_h}, want {}",
                    hs[c]
                );
                let want_n = hs[c] * inv * bf16_to_f32(host_w[c]);
                assert!(
                    (got_n - want_n).abs() <= 2e-2,
                    "norm mismatch at ({r},{c}): got {got_n}, want {want_n}"
                );
            }
        }
    }
}

#[test]
fn a_star_piepack_loads_without_rebuilding_rust() {
    if !engine_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    let dir = std::env::temp_dir().join(format!("pie-m8-star-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _scratch = Scratch(dir.clone());
    std::fs::create_dir_all(&dir).expect("mkdir");

    // 1. Offline AOT compile `.star` -> `.piepack` binary on disk.
    let star_path = dir.join("custom_fused.star");
    let pack_path = dir.join("custom_fused.piepack");
    std::fs::write(&star_path, CUSTOM_STAR_MANIFEST).expect("write .star");
    let (compiled_pack, bytes, digest) =
        poem::pack_star::compile_star_file(&star_path).expect("compile .star -> .piepack");
    std::fs::write(&pack_path, &bytes).expect("write .piepack");

    // Zero-Starlark decode + M5 capability typing verification.
    let (decoded_pack, decoded_digest) = Piepack::decode(&bytes).expect("decode .piepack");
    assert_eq!(decoded_digest, digest);
    assert_eq!(decoded_pack, compiled_pack);
    assert_eq!(
        decoded_pack
            .by_symbol("custom.star_residual_rmsnorm")
            .expect("custom kernel")
            .mode,
        ExecCapability::CaptureSafe
    );
    assert_eq!(
        decoded_pack
            .by_symbol("custom.star_eager_only")
            .expect("eager kernel")
            .mode,
        ExecCapability::EagerOnly
    );

    // 2. M5 Sanitizer gate directly on the `.star`-compiled custom fused kernel.
    run_star_kernel_sanitizer_gate(&decoded_pack);

    // 3. Full live-Shell inference comparison on `qwen3-micro-text`:
    //    primitive baseline (no fusions) vs external `.piepack` (ONLY our
    //    `.star`-compiled `custom.star_residual_rmsnorm` kernel active!).
    let base_trace =
        poem_compiler::catalog::trace_of("qwen3-micro-text", Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
    let container = dir.join("model.zt");
    write_checkpoint(&container, &base_trace);

    let run_shell = |ext_pack: Option<PathBuf>| -> (Vec<f32>, usize, usize) {
        let source = ztensor::Source::open(&container).expect("open checkpoint");
        let contract =
            poem::import::own_contract(&source, &base_trace.params, 1, Platform::Cuda)
                .expect("contract");
        drop(source);
        let mut knobs = engine_cuda::Knobs {
            chip: Some(engine_cuda::chip::profile(OPS_ONLY)),
            profiles: Some(dir.clone()),
            piepack: ext_pack,
            ..Default::default()
        };
        // Disable built-in Rust fuse rules so ONLY our `.star` `.piepack` fuses!
        knobs.diagnostics.fuse_chains = false;
        let mut shell = Shell::load(engine_cuda::Boot {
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

        let star_covers = shell
            .pack()
            .by_symbol("custom.star_residual_rmsnorm")
            .map(|b| {
                shell
                    .trace()
                    .covers
                    .iter()
                    .filter(|c| {
                        c.candidates
                            .iter()
                            .any(|cand| cand.binding == Binding::Pack(b.id))
                    })
                    .count()
            })
            .unwrap_or(0);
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
        (out.remove(0), star_covers, armed)
    };

    let (base_logits, base_covers, _) = run_shell(None);
    assert_eq!(base_covers, 0);

    let (star_logits, star_covers, armed_count) = run_shell(Some(pack_path));
    assert!(
        star_covers > 0,
        "matcher must pick custom.star_residual_rmsnorm from external .piepack"
    );
    assert!(armed_count > 0, "CUDA graphs must arm with CaptureSafe .star kernel");
    assert_eq!(base_logits.len(), star_logits.len());

    let max_diff = base_logits
        .iter()
        .zip(&star_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 5e-2,
        "logits from .star-compiled custom fused kernel diverged: max_diff={max_diff} (star_covers={star_covers})"
    );
}
