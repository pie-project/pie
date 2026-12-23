#![cfg(target_vendor = "apple")]
//! A channel attention answers a host reference: two clips of a fire, one
//! of fewer rows than a simdgroup holds.

use crate::common::{bytes, f32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::attn::channel::attention;
use poem_ir::Dtype;

#[test]
fn a_channel_attention_answers_its_host_reference() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipes = Pipelines::new();
    let upload = |bytes: &[u8]| {
        let mut buffer = Buffer::zeroed(&dev, bytes.len() as u64).unwrap();
        buffer.write(0, bytes).unwrap();
        buffer
    };
    let bound = |b: &Buffer, rows: usize, width: usize, dtype: Dtype| {
        let handle = handles.bind(b, 0, b.bytes()).unwrap();
        Tensor::new(handle, rows as u32, width as u32, dtype)
    };
    let (groups, dim) = (3usize, 32usize);
    let c = groups * dim;
    let clips = [(5usize, 0usize), (77, 5)];
    let rows = 82;
    let [q, k, v] = [3, 5, 11].map(|seed| vals(rows * c, seed));
    let mut want = vec![0f64; rows * c];
    for (n, from) in clips {
        for i in 0..c {
            let group = i / dim * dim;
            let scores: Vec<f64> = (group..group + dim)
                .map(|j| {
                    let dot: f64 = (from..from + n)
                        .map(|r| f64::from(q[r * c + i]) * f64::from(k[r * c + j]))
                        .sum();
                    dot / (n as f64).sqrt()
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = scores.iter().map(|s| (s - top).exp()).sum();
            for r in from..from + n {
                want[r * c + i] = (scores.iter().zip(group..))
                    .map(|(s, j)| (s - top).exp() / total * f64::from(v[r * c + j]))
                    .sum();
            }
        }
    }
    let grid: Vec<u8> = (clips.iter())
        .flat_map(|&(n, from)| [1, 1, n as i32, from as i32])
        .flat_map(i32::to_le_bytes)
        .collect();
    let [qb, kb, vb] = [&q, &k, &v].map(|x| upload(&bytes(x)));
    let gb = upload(&grid);
    let weights = upload(&vec![0xa5; clips.len() * c * dim * 4]);
    let out = upload(&vec![0xa5; rows * c * 2]);
    let frame = dev.frame().unwrap();
    attention(
        &Sink::new(&dev, &frame, &pipes, &handles),
        [&qb, &kb, &vb].map(|b| bound(b, rows, c, Dtype::Bf16)),
        bound(&gb, clips.len(), 4, Dtype::I32),
        dim as u32,
        bound(&weights, clips.len() * c, dim, Dtype::F32),
        bound(&out, rows, c, Dtype::Bf16),
        0,
    )
    .unwrap();
    frame.commit().unwrap();
    let raw = handles
        .read(handles.bind(&out, 0, out.bytes()).unwrap(), out.bytes())
        .unwrap();
    let size = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
    for (cell, (got, want)) in f32s(&raw).iter().zip(&want).enumerate() {
        assert!(
            (f64::from(*got) - want).abs() < 0.02 * size,
            "cell {cell}: {got}, not {want}"
        );
    }
}
