#![cfg(feature = "device")]
//! Heads narrower than the tensor-core kernel's tile, over groups of unequal
//! length (one of a single row, one past a tile), answer what the scalar
//! kernel and the host answer, each at its own width and scale.

use backend_cuda::device::{Buffer, Context};
use backend_cuda::kernels_cuda::Tensor;
use backend_cuda::kernels_cuda::attn::ragged::{RaggedMask, ragged};
use backend_cuda::kernels_cuda::jit::{Arg, ArgValue, Fire, Launch, kernel};
use poem::Dtype;

const Q_INDPTR: [i32; 4] = [0, 1, 6, 136];
const KV_INDPTR: [i32; 4] = [0, 3, 4, 204];
const HEADS: usize = 4;
const KV_HEADS: usize = 2;

fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn f32_of(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn values(n: usize, seed: u32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 8;
            bf16((h % 2001) as f32 / 1000.0 - 1.0)
        })
        .collect()
}

fn host(q: &[u16], k: &[u16], v: &[u16], head_dim: usize, sm_scale: f32) -> Vec<f32> {
    let mut out = vec![0f32; q.len()];
    for (q_span, kv_span) in Q_INDPTR.windows(2).zip(KV_INDPTR.windows(2)) {
        for r in q_span[0] as usize..q_span[1] as usize {
            for h in 0..HEADS {
                let at = (r * HEADS + h) * head_dim;
                let keys: Vec<usize> = (kv_span[0] as usize..kv_span[1] as usize)
                    .map(|j| (j * KV_HEADS + h * KV_HEADS / HEADS) * head_dim)
                    .collect();
                let scores: Vec<f32> = (keys.iter())
                    .map(|&key| {
                        (0..head_dim)
                            .map(|d| f32_of(q[at + d]) * f32_of(k[key + d]))
                            .sum::<f32>()
                            * sm_scale
                    })
                    .collect();
                let top = scores.iter().copied().fold(f32::MIN, f32::max);
                let total: f32 = scores.iter().map(|s| (s - top).exp()).sum();
                for (&key, score) in keys.iter().zip(&scores) {
                    for d in 0..head_dim {
                        out[at + d] += (score - top).exp() / total * f32_of(v[key + d]);
                    }
                }
            }
        }
    }
    out
}

fn on_device(device: &Context, head_dim: usize) {
    let (rows, keys) = (Q_INDPTR[3] as usize, KV_INDPTR[3] as usize);
    let (qw, kw) = (HEADS * head_dim, KV_HEADS * head_dim);
    let (q, k, v) = (
        values(rows * qw, 1),
        values(keys * kw, 2),
        values(keys * kw, 3),
    );
    let upload = |data: Vec<u8>| {
        let mut buf = Buffer::zeroed(data.len()).expect("a buffer");
        buf.write(0, &data).expect("it lands");
        buf
    };
    let halves = |v: &[u16]| upload(v.iter().flat_map(|b| b.to_le_bytes()).collect());
    let ints = |v: &[i32]| upload(v.iter().flat_map(|n| n.to_le_bytes()).collect());
    let (d_q, d_k, d_v) = (halves(&q), halves(&k), halves(&v));
    let (d_qi, d_ki) = (ints(&Q_INDPTR), ints(&KV_INDPTR));
    let (d_o, d_scalar) = (halves(&vec![0; q.len()]), halves(&vec![0; q.len()]));
    let t = |buf: &Buffer, rows: usize, width: usize, dtype| {
        Tensor::new(buf.ptr(), rows as u32, width as u32, dtype)
    };
    let sm_scale = 1.0 / (head_dim as f32).sqrt();
    let (tq, tk, tv) = (
        t(&d_q, rows, qw, Dtype::Bf16),
        t(&d_k, keys, kw, Dtype::Bf16),
        t(&d_v, keys, kw, Dtype::Bf16),
    );
    let (tqi, tki) = (t(&d_qi, 4, 1, Dtype::I32), t(&d_ki, 4, 1, Dtype::I32));
    let attend = || {
        ragged(
            device.ctx(),
            tq,
            tk,
            tv,
            tqi,
            tki,
            head_dim as u32,
            sm_scale,
            RaggedMask::None,
            &mut t(&d_o, rows, qw, Dtype::Bf16),
        )
        .unwrap_or_else(|why| panic!("head {head_dim}: it launches: {why}"));
    };
    let _scratch = backend_cuda::sizing::laid(attend).expect("the schedule is laid");
    attend();
    (device.ctx())
        .fire(
            "attn.ragged",
            Fire::at(kernel(
                "attn/ragged.cu",
                "::pie::attn::ragged_general<256, 4, 0>",
            ))
            .apply(
                Launch::grid([rows as u32, HEADS as u32, 1], [128, 1, 1])
                    .smem((5 * head_dim as u32 + 8) * 4),
            ),
            &[
                tq.arg(),
                tk.arg(),
                tv.arg(),
                t(&d_scalar, rows, qw, Dtype::Bf16).arg(),
                tqi.arg(),
                tki.arg(),
                3i32.arg(),
                (HEADS as i32).arg(),
                (KV_HEADS as i32).arg(),
                (head_dim as i32).arg(),
                sm_scale.arg(),
                ArgValue::ABSENT,
                ArgValue::ABSENT,
                ArgValue::ABSENT,
                0u32.arg(),
                ArgValue::ABSENT,
            ],
        )
        .expect("the scalar kernel launches");
    device.synchronize().expect("the stream drains");
    let read = |buf: &Buffer| {
        let mut raw = vec![0u8; q.len() * 2];
        buf.read(0, &mut raw).expect("it reads back");
        (raw.chunks(2))
            .map(|b| f32_of(u16::from_le_bytes([b[0], b[1]])))
            .collect::<Vec<f32>>()
    };
    let got = read(&d_o);
    for (whose, want) in [
        ("the scalar kernel's", read(&d_scalar)),
        ("the host's", host(&q, &k, &v, head_dim, sm_scale)),
    ] {
        for (i, (have, want)) in got.iter().zip(&want).enumerate() {
            assert!(
                (have - want).abs() <= 2e-2,
                "head {head_dim}: row {} column {} is {have}, {whose} {want}",
                i / qw,
                i % qw
            );
        }
    }
}

#[test]
fn a_narrow_head_attends_at_its_own_width() {
    if !crate::common::require_device() {
        return;
    }
    let device = Context::bind(0, None).expect("the device binds");
    for head_dim in [40, 72, 80, 160] {
        on_device(&device, head_dim);
    }
}
