#![cfg(target_vendor = "apple")]

//! `gather.segment_pool`'s kernel (`kernels/metal/gather/rows.metal`)
//! against the host reference: each lane's rows pooled to one f32 row, its
//! first, its last or their mean, zeros for a lane of none, over bf16 and
//! f32 rows.

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::gather;
use poem_ir::{Dtype, Pooling};

const WIDTH: usize = 300;
/// Each lane's rows: an empty lane between two, and one of a single row.
const LANES: [usize; 4] = [3, 0, 1, 6];

fn reference(x: &[f32], at: usize, rows: usize, pooling: Pooling) -> Vec<f32> {
    let of = |r: usize| &x[r * WIDTH..(r + 1) * WIDTH];
    match pooling {
        _ if rows == 0 => vec![0.0; WIDTH],
        Pooling::First => of(at).to_vec(),
        Pooling::Last => of(at + rows - 1).to_vec(),
        Pooling::Mean => (0..WIDTH)
            .map(|c| (at..at + rows).map(|r| of(r)[c]).sum::<f32>() / rows as f32)
            .collect(),
    }
}

#[test]
fn a_segment_pool_answers_the_host_reference() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let mut keep = Vec::new();
    let mut bound = |bytes: &[u8], rows: usize, cols: usize, dtype: Dtype| {
        let mut buffer = Buffer::zeroed(&device, (bytes.len() as u64).max(16)).expect("a buffer");
        buffer.write(0, bytes).expect("written");
        let handle = handles.bind(&buffer, 0, buffer.bytes()).expect("a handle");
        keep.push(buffer);
        Tensor::new(handle, rows as u32, cols as u32, dtype)
    };

    // The seats' rows packed last seat first.
    let rows: usize = LANES.iter().sum();
    let mut end = rows;
    let firsts = LANES.map(|rows| {
        end -= rows;
        end
    });
    // Exact in bf16, so both dtypes pool the same numbers.
    let x: Vec<f32> = (0..rows * WIDTH)
        .map(|i| (i * 37 % 255) as f32 / 64.0 - 2.0)
        .collect();
    let seats: Vec<u8> = (firsts.iter().zip(LANES))
        .flat_map(|(&first, rows)| [first, first + rows])
        .flat_map(|n| (n as i32).to_le_bytes())
        .collect();
    let bounds = bound(&seats, LANES.len(), 2, Dtype::I32);
    let f32s: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bf16s: Vec<u8> = (x.iter())
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let sources = [
        bound(&f32s, rows, WIDTH, Dtype::F32),
        bound(&bf16s, rows, WIDTH, Dtype::Bf16),
    ];
    let bytes = LANES.len() * WIDTH * 4;
    // Read by no lane: what a kernel that skips the empty one leaves.
    let y = bound(&vec![0xff; bytes], LANES.len(), WIDTH, Dtype::F32);

    for source in sources {
        for pooling in [Pooling::First, Pooling::Last, Pooling::Mean] {
            let frame = device.frame().expect("a frame");
            let sink = Sink::new(&device, &frame, &pipelines, &handles);
            gather::segment_pool(&sink, source, bounds, pooling.code(), y).expect("it launches");
            frame.commit().expect("the frame lands");
            let got: Vec<f32> = (handles.read(y.buf, bytes as u64).expect("read back"))
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            for (lane, got) in got.as_chunks::<WIDTH>().0.iter().enumerate() {
                let want = reference(&x, firsts[lane], LANES[lane], pooling);
                assert!(
                    got.iter().zip(&want).all(|(g, w)| (g - w).abs() <= 1e-6),
                    "{:?} {pooling:?} of lane {lane}",
                    source.dtype
                );
            }
        }
    }
}
