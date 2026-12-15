//! Each lane's rows pooled to one f32 row, over bf16 and f32 rows: an empty
//! lane between two, and one of a single row.
#![cfg(target_vendor = "apple")]

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::gather;
use poem_ir::{Dtype, Pooling};

use crate::common::{bf16_bytes, bf16_round, f32s, vals};

const WIDTH: u32 = 96;
const LANES: [usize; 4] = [3, 0, 1, 6];

fn plane(device: &Context, handles: &Handles, bytes: &[u8]) -> (Buffer, u32) {
    let mut buf = Buffer::zeroed(device, bytes.len() as u64).expect("a plane");
    buf.write(0, bytes).expect("write");
    let handle = handles.bind(&buf, 0, buf.bytes()).expect("a handle");
    (buf, handle)
}

#[test]
fn a_segment_pool_answers_the_reference() {
    let _device = crate::device_alone();
    let Some(device) = Context::bind().ok() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();

    let rows: usize = LANES.iter().sum();
    let width = WIDTH as usize;
    // bf16-exact values, so both elements pool the same numbers.
    let x: Vec<f32> = vals(rows * width, 7)
        .iter()
        .map(|v| bf16_round(*v))
        .collect();
    let csr: Vec<i32> = LANES
        .iter()
        .scan(0i32, |at, n| {
            let was = *at;
            *at += *n as i32;
            Some(was)
        })
        .chain(std::iter::once(rows as i32))
        .collect();
    let csr_bytes: Vec<u8> = csr.iter().flat_map(|i| i.to_le_bytes()).collect();
    let (_cb, hc) = plane(&device, &handles, &csr_bytes);
    let xf: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (_xbb, hxb) = plane(&device, &handles, &bf16_bytes(&x));
    let (_xfb, hxf) = plane(&device, &handles, &xf);

    for (dtype, hx) in [(Dtype::Bf16, hxb), (Dtype::F32, hxf)] {
        for pooling in [Pooling::First, Pooling::Last, Pooling::Mean] {
            let out = Buffer::zeroed(&device, (LANES.len() * width * 4) as u64).expect("a plane");
            let hy = handles.bind(&out, 0, out.bytes()).expect("a handle");

            let frame = device.frame().expect("a frame");
            {
                let sink = Sink::new(&device, &frame, &pipelines, &handles);
                gather::segment_pool(
                    &sink,
                    Tensor::new(hx, rows as u32, WIDTH, dtype),
                    Tensor::new(hc, csr.len() as u32, 1, Dtype::I32),
                    pooling,
                    Tensor::new(hy, LANES.len() as u32, WIDTH, Dtype::F32),
                )
                .expect("the pool fires");
            }
            frame.commit().expect("the commit");

            let got = f32s(
                &handles
                    .read(hy, (LANES.len() * width * 4) as u64)
                    .expect("read"),
            );
            for (l, got) in got.chunks_exact(width).enumerate() {
                let (lo, hi) = (csr[l] as usize, csr[l + 1] as usize);
                for (c, got) in got.iter().enumerate() {
                    let row = |r: usize| f64::from(x[r * width + c]);
                    let want = if hi <= lo {
                        0.0
                    } else {
                        match pooling {
                            Pooling::First => row(lo),
                            Pooling::Last => row(hi - 1),
                            Pooling::Mean => (lo..hi).map(row).sum::<f64>() / (hi - lo) as f64,
                        }
                    };
                    assert!(
                        (f64::from(*got) - want).abs() <= 1e-5 * want.abs().max(1e-3),
                        "{dtype:?} {pooling:?} lane {l} column {c}: {got} is not {want}"
                    );
                }
            }
        }
    }
}
