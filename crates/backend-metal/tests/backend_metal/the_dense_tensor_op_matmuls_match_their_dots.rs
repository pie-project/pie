#![cfg(target_vendor = "apple")]

use crate::common::noise;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::linear::gemm;
use poem_ir::Dtype;

/// Every row count of the tensor-op rung of `kernel.dense` (the thin blocks
/// to 64 rows, the 64x128 tile past them or the 32x64 one where the columns
/// are not whole 128-wide tiles), each over contractions that split
/// unevenly across the thin kernel's simdgroups and over one or many column
/// blocks, lands each row's dot products and nothing past its rows.
#[test]
fn every_dense_tensor_op_row_count_lands_its_dots() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
    if device.family() < 10 {
        return;
    }
    let tuning =
        backend_metal::chip::tuning("[kernel]\ndense = [{ use = \"mpp\" }, \"tile\"]", false)
            .with_family(device.family());
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let upload = |bytes: &[u8]| {
        let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
        buffer.write(0, bytes).expect("upload");
        buffer
    };
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("bind");
    let small = |at: u64| {
        let v = (f32::from(noise(at)) - 127.5) / 256.0;
        (v.to_bits() >> 16) as u16
    };
    let value = |bits: u16| f64::from(f32::from_bits(u32::from(bits) << 16));
    // (contraction, columns): one step and block; steps that leave some of
    // the four contraction slices one short (5, 7); many blocks.
    for &(k, n) in &[(64u32, 64u32), (320, 192), (448, 128), (4096, 1024)] {
        let w: Vec<u16> = (0..u64::from(n) * u64::from(k)).map(small).collect();
        let wb = upload(&w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        for m in [8u32, 9, 16, 17, 31, 32, 33, 50, 64, 65, 100, 128, 200] {
            let a: Vec<u16> = (0..u64::from(m) * u64::from(k))
                .map(|i| small(i ^ 0x5a5a_0000))
                .collect();
            let ab = upload(&a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
            let out = u64::from(m) * u64::from(n) * 2;
            let yb = upload(&vec![0xa5; out as usize + 256]);
            let (hw, ha, hy) = (bind(&wb), bind(&ab), bind(&yb));
            let frame = device.frame().expect("frame");
            let sink = Sink::new(&device, &frame, &pipelines, &handles);
            gemm::matmul(
                &sink,
                &tuning,
                Tensor::new(ha, m, k, Dtype::Bf16),
                Tensor::new(hw, n, k, Dtype::Bf16),
                Tensor::new(hy, m, n, Dtype::Bf16),
            )
            .expect("matmul");
            drop(sink);
            frame.commit().expect("commit");
            let got = handles.read(hy, out + 256).expect("read");
            assert!(
                got[out as usize..].iter().all(|&b| b == 0xa5),
                "a write past the rows at M={m} K={k} N={n}"
            );
            for row in 0..m as usize {
                for col in 0..n as usize {
                    let (mut want, mut scale) = (0.0f64, 0.0f64);
                    for at in 0..k as usize {
                        let p = value(a[row * k as usize + at]) * value(w[col * k as usize + at]);
                        want += p;
                        scale += p.abs();
                    }
                    let at = 2 * (row * n as usize + col);
                    let have = value(u16::from_le_bytes([got[at], got[at + 1]]));
                    assert!(
                        (have - want).abs() <= 0.008 * want.abs() + 1e-4 * scale + 1e-6,
                        "M={m} K={k} N={n} row={row} col={col}: {have} vs {want}"
                    );
                }
            }
        }
    }
}
