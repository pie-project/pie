#![cfg(target_vendor = "apple")]

use crate::common::noise;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::linear::gemm;
use poem_ir::Dtype;

/// A bf16 product split at a column lands its halves, where every segment
/// boundary is a column tile of the tensor-op tile it routes to, bit for
/// bit as the plain product's columns, and nothing past either half's rows;
/// where a boundary is not (a cut half a tile off, or rows the thin blocks
/// take), it declines and lands nothing, for the product and the split's
/// copy to run as they are.
#[test]
fn the_split_product_lands_its_halves() {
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
    let bytes = |v: &[u16]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    const PAD: usize = 256;
    const UNTOUCHED: u8 = 0xa5;
    let k = 1024u32;
    // (rows, columns, cut, lands): Qwen3.5-0.8B's in-projection (qkv 6144 |
    // z 2048) on the 64x128 tile; on the 32x64 tile (columns not whole
    // 128s); a cut half a 64-wide tile off; rows the thin blocks take.
    let cases = [
        (150u32, 8192u32, 6144u32, true),
        (90, 8192, 6144, true),
        (300, 6208, 6144, true),
        (150, 8192, 6144 + 32, false),
        (8, 8192, 6144, false),
    ];
    for &(m, n, cut, lands) in &cases {
        assert_eq!(
            gemm::split_lands(&tuning, m, n, k, cut).is_some(),
            lands,
            "{m} x {n} cut at {cut}"
        );
        let w: Vec<u16> = (0..u64::from(n) * u64::from(k)).map(small).collect();
        let a: Vec<u16> = (0..u64::from(m) * u64::from(k))
            .map(|i| small(i ^ 0x5a5a_0000))
            .collect();
        let (wb, ab) = (
            upload(&bytes(&w)),
            upload(&a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()),
        );
        let rest = n - cut;
        let sized = |width: u32| (u64::from(m) * u64::from(width) * 2) as usize;
        let yb = upload(&vec![0; sized(n)]);
        let lb = upload(&vec![UNTOUCHED; sized(cut) + PAD]);
        let rb = upload(&vec![UNTOUCHED; sized(rest) + PAD]);
        let (hw, ha, hy, hl, hr) = (bind(&wb), bind(&ab), bind(&yb), bind(&lb), bind(&rb));
        let frame = device.frame().expect("frame");
        let sink = Sink::new(&device, &frame, &pipelines, &handles);
        let (act, weight) = (
            Tensor::new(ha, m, k, Dtype::Bf16),
            Tensor::new(hw, n, k, Dtype::Bf16),
        );
        gemm::matmul(
            &sink,
            &tuning,
            act,
            weight,
            Tensor::new(hy, m, n, Dtype::Bf16),
        )
        .expect("the plain product");
        let landed = gemm::matmul_split(
            &sink,
            &tuning,
            act,
            weight,
            Tensor::new(hl, m, cut, Dtype::Bf16),
            Tensor::new(hr, m, rest, Dtype::Bf16),
        )
        .expect("the split product");
        frame.commit().expect("commit");
        assert_eq!(landed, lands, "{m} x {n} cut at {cut}");
        let plain = handles.read(hy, sized(n) as u64).expect("read");
        let left = handles.read(hl, (sized(cut) + PAD) as u64).expect("read");
        let right = handles.read(hr, (sized(rest) + PAD) as u64).expect("read");
        if !lands {
            assert!(
                left.iter().chain(&right).all(|&b| b == UNTOUCHED),
                "{m} x {n} cut at {cut}: a declined split landed something"
            );
            continue;
        }
        for (half, got, first, width) in [("left", &left, 0u32, cut), ("right", &right, cut, rest)]
        {
            assert!(
                got[sized(width)..].iter().all(|&b| b == UNTOUCHED),
                "{m} x {n} cut at {cut}: the {half} half written past its rows"
            );
            for row in 0..m as usize {
                let from = 2 * (row * n as usize + first as usize);
                let to = 2 * row * width as usize;
                let span = 2 * width as usize;
                assert_eq!(
                    &got[to..to + span],
                    &plain[from..from + span],
                    "{m} x {n} cut at {cut}: the {half} half's row {row}"
                );
            }
        }
    }
}
