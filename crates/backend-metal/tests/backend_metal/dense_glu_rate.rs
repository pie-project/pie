#![cfg(target_vendor = "apple")]

//! The fused gate-up unit's time (`gemm::matmul_glu`) against the
//! `[gate | up]` product and its packed launch, on each `kernel.dense` rung,
//! trials alternated: a measurement, not a check (`--ignored`).
//! `PIE_GLU_SHAPES` narrows it (`k,inter;k,inter`), `PIE_GLU_ROWS` the row
//! counts and `PIE_GLU_TRIALS` the alternations.

use crate::common::noise;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::linear::{gemm, mlp};
use poem_ir::Dtype;

#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn dense_glu_rate() {
    let _device = crate::device_alone();
    let device = Context::bind().expect("a device");
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let upload = |bytes: &[u8]| {
        let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
        buffer.write(0, bytes).expect("upload");
        buffer
    };
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("bind");
    let small = |at: u64| {
        let v = (f32::from(noise(at)) - 127.5) / 512.0;
        ((v.to_bits() >> 16) as u16).to_le_bytes()
    };
    let shapes: Vec<(u32, u32)> = std::env::var("PIE_GLU_SHAPES")
        .map(|s| {
            s.split(';')
                .map(|t| {
                    let v: Vec<u32> = t.split(',').map(|x| x.parse().unwrap()).collect();
                    (v[0], v[1])
                })
                .collect()
        })
        .unwrap_or_else(|_| vec![(1152, 6912), (2048, 6144)]);
    for (k, inter) in shapes {
        let w: Vec<u8> = (0..u64::from(2 * inter) * u64::from(k))
            .flat_map(small)
            .collect();
        // Copies the reps walk in turn, enough of them that the weight streams from memory
        // as a served model's does rather than from the system cache.
        let copies: usize = std::env::var("PIE_GLU_COPIES")
            .map(|c| c.parse().unwrap())
            .unwrap_or(1);
        let wbs: Vec<Buffer> = (0..copies).map(|_| upload(&w)).collect();
        let wanted = std::env::var("PIE_GLU_RUNGS").unwrap_or_else(|_| "rows,mpp,tile".into());
        for (rung, text) in [
            ("default", ""),
            ("rows", "[kernel]\ndense = [{ use = \"rows\" }, \"tile\"]"),
            ("mpp", "[kernel]\ndense = [{ use = \"mpp\" }, \"tile\"]"),
            ("tile", "[kernel]\ndense = [\"tile\"]"),
        ]
        .into_iter()
        .filter(|(rung, _)| wanted.split(',').any(|w| w == *rung))
        {
            let tuning = backend_metal::chip::tuning(text, false).with_family(device.family());
            for m in std::env::var("PIE_GLU_ROWS")
                .map(|s| {
                    s.split(',')
                        .map(|x| x.parse().unwrap())
                        .collect::<Vec<u32>>()
                })
                .unwrap_or_else(|_| vec![1u32, 2, 4, 8, 16, 32, 64, 128, 512, 2048, 8192])
            {
                let a: Vec<u8> = (0..u64::from(m) * u64::from(k))
                    .flat_map(|i| small(i ^ 0x77))
                    .collect();
                let ab = upload(&a);
                let pb = upload(&vec![0; (u64::from(m) * u64::from(2 * inter) * 2) as usize]);
                let yb = upload(&vec![0; (u64::from(m) * u64::from(inter) * 2) as usize]);
                let hws: Vec<_> = wbs.iter().map(bind).collect();
                let (ha, hp, hy) = (bind(&ab), bind(&pb), bind(&yb));
                let reps = (4.0e10 / (4.0 * f64::from(m) * f64::from(inter) * f64::from(k)))
                    .clamp(5.0, 400.0) as u32;
                let time = |fused: bool| {
                    let mut best = f64::MAX;
                    for _ in 0..1 {
                        let frame = device.frame().expect("frame");
                        let sink = Sink::new(&device, &frame, &pipelines, &handles);
                        for rep in 0..reps {
                            let hw = hws[rep as usize % hws.len()];
                            if fused {
                                gemm::matmul_glu(
                                    &sink,
                                    &tuning,
                                    Tensor::new(ha, m, k, Dtype::Bf16),
                                    Tensor::new(hw, 2 * inter, k, Dtype::Bf16),
                                    Tensor::new(hy, m, inter, Dtype::Bf16),
                                    gemm::Glu::GegluTanh,
                                )
                                .expect("unit");
                            } else {
                                gemm::matmul(
                                    &sink,
                                    &tuning,
                                    Tensor::new(ha, m, k, Dtype::Bf16),
                                    Tensor::new(hw, 2 * inter, k, Dtype::Bf16),
                                    Tensor::new(hp, m, 2 * inter, Dtype::Bf16),
                                )
                                .expect("product");
                                mlp::geglu_tanh_packed(
                                    &sink,
                                    Tensor::new(hp, m, 2 * inter, Dtype::Bf16),
                                    inter,
                                    Tensor::new(hy, m, inter, Dtype::Bf16),
                                )
                                .expect("glu");
                            }
                        }
                        best = best.min(frame.commit_timed().expect("commit") / f64::from(reps));
                    }
                    best * 1e6
                };
                let (mut u, mut f) = (f64::MAX, f64::MAX);
                for _ in 0..std::env::var("PIE_GLU_TRIALS")
                    .map(|t| t.parse().unwrap())
                    .unwrap_or(6)
                {
                    u = u.min(time(false));
                    f = f.min(time(true));
                }
                println!(
                    "K={k} I={inter} {rung:4} M={m:5} {:40} unfused {u:9.1} us fused {f:9.1} us  {:+.1}%",
                    gemm::route(&tuning, m, 2 * inter, k, false),
                    (f / u - 1.0) * 100.0
                );
            }
        }
    }
}
