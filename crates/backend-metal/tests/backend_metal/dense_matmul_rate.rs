#![cfg(target_vendor = "apple")]

//! The bf16 dense matmul's rate on each `kernel.dense` rung, over 8B-class
//! layer shapes: a measurement, not a check (`--ignored`). `PIE_DENSE_RATE`
//! narrows it: `rows,n,k;rows,n,k` and `PIE_DENSE_RATE_RUNGS=mpp,tile`.

use crate::common::noise;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::linear::gemm;
use poem_ir::Dtype;

#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn dense_matmul_rate() {
    let _device = crate::device_alone();
    let device = Context::bind().expect("a device");
    let shapes: Vec<(u32, u32, u32)> = std::env::var("PIE_DENSE_RATE")
        .ok()
        .map(|s| {
            s.split(';')
                .map(|t| {
                    let v: Vec<u32> = t
                        .split(',')
                        .map(|x| x.trim().parse().expect("u32"))
                        .collect();
                    (v[0], v[1], v[2])
                })
                .collect()
        })
        .unwrap_or_else(|| {
            vec![
                (2048, 6144, 4096),
                (2048, 4096, 4096),
                (2048, 24576, 4096),
                (2048, 4096, 12288),
                (256, 4096, 4096),
                (512, 4096, 4096),
                (32, 4096, 4096),
                (8, 4096, 4096),
                (16, 4096, 4096),
            ]
        });
    let rungs: Vec<String> = std::env::var("PIE_DENSE_RATE_RUNGS")
        .unwrap_or_else(|_| "mpp,tile".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let upload = |bytes: &[u8]| {
        let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
        buffer.write(0, bytes).expect("upload");
        buffer
    };
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("bind");
    for &(m, n, k) in &shapes {
        let small = |at: u64| {
            let v = (f32::from(noise(at)) - 127.5) / 512.0;
            ((v.to_bits() >> 16) as u16).to_le_bytes()
        };
        let w: Vec<u8> = (0..u64::from(n) * u64::from(k)).flat_map(small).collect();
        let a: Vec<u8> = (0..u64::from(m) * u64::from(k))
            .flat_map(|i| small(i ^ 0x77))
            .collect();
        let (wb, ab) = (upload(&w), upload(&a));
        let yb = upload(&vec![0u8; (u64::from(m) * u64::from(n) * 2) as usize]);
        let (hw, ha, hy) = (bind(&wb), bind(&ab), bind(&yb));
        let mut line = format!("M={m:5} N={n:6} K={k:6}");
        for rung in &rungs {
            let tuning = backend_metal::chip::tuning(
                &if rung == "tile" {
                    "[kernel]\ndense = [\"tile\"]".to_string()
                } else {
                    format!("[kernel]\ndense = [{{ use = \"{rung}\" }}, \"tile\"]")
                },
                false,
            )
            .with_family(device.family());
            let reps = (2.0e11 / (2.0 * f64::from(m) * f64::from(n) * f64::from(k)))
                .clamp(3.0, 200.0) as u32;
            let mut best = f64::MAX;
            for _ in 0..3 {
                let frame = device.frame().expect("frame");
                let sink = Sink::new(&device, &frame, &pipelines, &handles);
                for _ in 0..reps {
                    gemm::matmul(
                        &sink,
                        &tuning,
                        Tensor::new(ha, m, k, Dtype::Bf16),
                        Tensor::new(hw, n, k, Dtype::Bf16),
                        Tensor::new(hy, m, n, Dtype::Bf16),
                    )
                    .expect("matmul");
                }
                drop(sink);
                best = best.min(frame.commit_timed().expect("commit") / f64::from(reps));
            }
            let got = handles
                .read(hy, u64::from(m) * u64::from(n) * 2)
                .expect("read");
            let value = |bytes: &[u8], at: usize| {
                f64::from(f32::from_bits(
                    u32::from(u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]])) << 16,
                ))
            };
            let mut worst = 0.0f64;
            for row in (0..m as usize).step_by(((m / 7) as usize).max(1)) {
                for col in (0..n as usize).step_by(((n / 13) as usize).max(1)) {
                    let mut want = 0.0f64;
                    let mut scale = 0.0f64;
                    for at in 0..k as usize {
                        let p = value(&a, row * k as usize + at) * value(&w, col * k as usize + at);
                        want += p;
                        scale += p.abs();
                    }
                    let have = value(&got, row * n as usize + col);
                    worst = worst.max((have - want).abs() / (scale / f64::from(k).sqrt() + 1e-6));
                }
            }
            assert!(worst < 0.05, "{rung} at M={m} N={n} K={k}: error {worst}");
            let tflops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k) / best / 1e12;
            let gbs = (f64::from(n) * f64::from(k) * 2.0) / best / 1e9;
            line += &format!(
                "  {rung}: {:8.1} us {tflops:5.1} TF {gbs:5.0} GB/s",
                best * 1e6
            );
        }
        println!("{line}");
    }
}
