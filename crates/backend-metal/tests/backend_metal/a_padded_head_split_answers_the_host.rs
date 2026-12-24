#![cfg(target_vendor = "apple")]

//! A packed row of narrow heads, cut into q, k and v of wider ones, each zero
//! past its width: the queries and keys of one width, the values of another.

use crate::common::{bf16_bytes, bf16_floats};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::gather;
use backend_metal::kernels_metal::tensor::Tensor;
use poem_ir::Dtype;

#[test]
fn a_padded_head_split_answers_the_host() {
    const ROWS: usize = 3;
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let pipelines = Pipelines::new();
    for (heads, widths, wide) in [([4, 2], [16, 16], 32), ([3, 1], [24, 40], 64)] {
        let handles = Handles::new();
        // Each head's first column in the packed row, its width, by output.
        let (mut of, mut at) = (vec![Vec::new(); 3], 0);
        for (out, (count, width)) in [
            (heads[0], widths[0]),
            (heads[1], widths[0]),
            (heads[1], widths[1]),
        ]
        .into_iter()
        .enumerate()
        {
            for _ in 0..count {
                of[out].push((at, width));
                at += width;
            }
        }
        let packed: Vec<f32> = (0..ROWS * at).map(|v| (v % 251 + 1) as f32).collect();
        let bound = |values: &[f32], width: usize| {
            let bytes = bf16_bytes(values);
            let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a buffer");
            buffer.write(0, &bytes).expect("written");
            let handle = handles.bind(&buffer, 0, buffer.bytes()).expect("a handle");
            let t = Tensor::new(handle, ROWS as u32, width as u32, Dtype::Bf16);
            (buffer, t)
        };
        let (_held, src) = bound(&packed, at);
        // Lands start as ones, so a pad left unwritten shows.
        let lands: Vec<_> = (of.iter())
            .map(|o| bound(&vec![1.0; ROWS * o.len() * wide], o.len() * wide))
            .collect();
        let frame = device.frame().expect("a frame");
        gather::split_qkv_padded(
            &Sink::new(&device, &frame, &pipelines, &handles),
            src,
            heads,
            widths.map(|w| w as u32),
            wide as u32,
            lands[0].1,
            lands[1].1,
            lands[2].1,
        )
        .expect("the cut fires");
        frame.commit().expect("commit");
        for ((_, land), of) in lands.iter().zip(&of) {
            let want: Vec<f32> = (0..ROWS)
                .flat_map(|row| of.iter().map(move |head| (row, *head)))
                .flat_map(|(row, (first, width))| {
                    let packed = &packed;
                    (0..wide).map(move |c| {
                        if c < width {
                            packed[row * at + first + c]
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            let bytes = handles.read(land.buf, (want.len() * 2) as u64);
            assert_eq!(bf16_floats(&bytes.expect("read")), want);
        }
    }
}
