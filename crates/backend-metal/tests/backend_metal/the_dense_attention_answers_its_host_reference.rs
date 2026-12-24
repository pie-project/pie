#![cfg(target_vendor = "apple")]

//! Dense (vision) attention, tiled over query rows, answers a host
//! reference at every tile width: across image boundaries, and rows outside
//! every image left as they were.

use crate::common::{bf16_bytes, bf16_floats, bf16_round};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::attn::dense;
use poem_ir::Dtype;

const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;

fn unit(at: u64) -> f32 {
    let mut x = at.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678_9ABC_DEF0;
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    ((x >> 32) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
}

/// Each query row attends every row of its own image (`segments[s]..
/// segments[s + 1]`); rows outside every image stay NaN, as the
/// test lays them.
fn reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    segments: &[i32],
    rows: usize,
    hd: usize,
) -> Vec<f32> {
    let scale = (hd as f32).sqrt().recip();
    let group = Q_HEADS / KV_HEADS;
    let mut out = vec![f32::NAN; rows * Q_HEADS * hd];
    for s in segments.windows(2) {
        let (b, e) = (s[0] as usize, s[1] as usize);
        for row in b..e {
            for head in 0..Q_HEADS {
                let kvh = head / group;
                let scores: Vec<f32> = (b..e)
                    .map(|j| {
                        (0..hd)
                            .map(|d| {
                                q[(row * Q_HEADS + head) * hd + d]
                                    * k[(j * KV_HEADS + kvh) * hd + d]
                            })
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let w: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let denom: f32 = w.iter().sum();
                for d in 0..hd {
                    let acc: f32 = (b..e)
                        .zip(&w)
                        .map(|(j, w)| w * v[(j * KV_HEADS + kvh) * hd + d])
                        .sum();
                    out[(row * Q_HEADS + head) * hd + d] = acc / denom;
                }
            }
        }
    }
    out
}

#[test]
fn the_dense_attention_answers_its_host_reference() {
    let _device = crate::device_alone();
    let device = Context::bind().expect("a Metal device for the attention launches");
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let plane = |bytes: &[u8]| {
        let mut b = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
        b.write(0, bytes).expect("write");
        let h = handles.bind(&b, 0, b.bytes()).expect("a handle");
        (b, h)
    };
    // Images over rows 3..73 (one empty), three rows past the last.
    let segments = [3i32, 31, 31, 34, 73];
    let rows = 76usize;
    for hd in [40usize, 65, 72, 129] {
        let draw = |n: usize, salt: u64| -> Vec<f32> {
            (0..n as u64)
                .map(|at| bf16_round(unit(at ^ salt)))
                .collect()
        };
        let q = draw(rows * Q_HEADS * hd, 0);
        let k = draw(rows * KV_HEADS * hd, 0xA5A5);
        let v = draw(rows * KV_HEADS * hd, 0x5A5A);
        let out_len = rows * Q_HEADS * hd;
        let (_qb, hq) = plane(&bf16_bytes(&q));
        let (_kb, hk) = plane(&bf16_bytes(&k));
        let (_vb, hv) = plane(&bf16_bytes(&v));
        let seg_bytes: Vec<u8> = segments.iter().flat_map(|i| i.to_le_bytes()).collect();
        let (_sb, hs) = plane(&seg_bytes);
        let (_ob, ho) = plane(&bf16_bytes(&vec![f32::NAN; out_len]));
        let qt = Tensor::new(hq, rows as u32, (Q_HEADS * hd) as u32, Dtype::Bf16);
        let kt = Tensor::new(hk, rows as u32, (KV_HEADS * hd) as u32, Dtype::Bf16);
        let vt = Tensor::new(hv, rows as u32, (KV_HEADS * hd) as u32, Dtype::Bf16);
        let st = Tensor::new(hs, segments.len() as u32, 1, Dtype::I32);
        let ot = Tensor::new(ho, rows as u32, (Q_HEADS * hd) as u32, Dtype::Bf16);
        let frame = device.frame().expect("a frame");
        let sink = Sink::new(&device, &frame, &pipelines, &handles);
        let scale = (hd as f32).sqrt().recip();
        dense::bidirectional(&sink, qt, kt, vt, st, 0, hd as u32, scale, ot)
            .expect("the dense launch");
        frame.commit().expect("the commit");
        let got = bf16_floats(&handles.read(ho, (out_len * 2) as u64).expect("read"));
        let want = reference(&q, &k, &v, &segments, rows, hd);
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert!(
                (w.is_nan() && g.is_nan()) || (w - g).abs() <= 2e-3,
                "d{hd}: output {i} is {g}, the reference {w}"
            );
        }
    }
}
