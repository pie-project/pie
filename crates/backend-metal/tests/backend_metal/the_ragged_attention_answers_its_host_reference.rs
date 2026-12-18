#![cfg(target_vendor = "apple")]

use crate::common::{bf16_bytes, bf16_floats, bf16_round};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::attn::{
    dense,
    ragged::{self, Arm, RaggedMask},
};
use poem_ir::Dtype;

fn noise(at: u64) -> u32 {
    let mut x = at.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678_9ABC_DEF0;
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    (x >> 32) as u32
}

fn unit(at: u64) -> f32 {
    (noise(at) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

const Q_LENS: [i32; 3] = [40, 9, 20];
const KV_LENS: [i32; 3] = [24, 5, 33];

const Q_HEADS: u32 = 4;
const KV_HEADS: u32 = 2;

fn indptr(lens: &[i32]) -> Vec<i32> {
    let mut v = vec![0i32];
    for l in lens {
        v.push(v.last().unwrap() + l);
    }
    v
}

struct Rig {
    device: Context,
    handles: Handles,
    pipelines: Pipelines,
}

impl Rig {
    fn open() -> Option<Self> {
        Some(Self {
            device: Context::bind().ok()?,
            handles: Handles::new(),
            pipelines: Pipelines::new(),
        })
    }

    fn bf16(&self, data: &[f32]) -> (Buffer, u32) {
        let bytes = bf16_bytes(data);
        let mut b = Buffer::zeroed(&self.device, bytes.len() as u64).expect("a plane");
        b.write(0, &bytes).expect("write");
        let h = self.handles.bind(&b, 0, b.bytes()).expect("a handle");
        (b, h)
    }

    fn i32s(&self, data: &[i32]) -> (Buffer, u32) {
        let bytes: Vec<u8> = data.iter().flat_map(|i| i.to_le_bytes()).collect();
        let mut b = Buffer::zeroed(&self.device, bytes.len() as u64).expect("a plane");
        b.write(0, &bytes).expect("write");
        let h = self.handles.bind(&b, 0, b.bytes()).expect("a handle");
        (b, h)
    }

    fn f32s(&self, data: &[f32]) -> (Buffer, u32) {
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let mut b = Buffer::zeroed(&self.device, bytes.len() as u64).expect("a plane");
        b.write(0, &bytes).expect("write");
        let h = self.handles.bind(&b, 0, b.bytes()).expect("a handle");
        (b, h)
    }

    fn empty_bf16(&self, elements: usize) -> (Buffer, u32) {
        let b = Buffer::zeroed(&self.device, (elements * 2) as u64).expect("a plane");
        let h = self.handles.bind(&b, 0, b.bytes()).expect("a handle");
        (b, h)
    }

    fn read_bf16(&self, handle: u32, elements: usize) -> Vec<f32> {
        bf16_floats(
            &self
                .handles
                .read(handle, (elements * 2) as u64)
                .expect("read"),
        )
    }

    fn fire(&self, f: impl FnOnce(&Sink<'_>)) {
        let frame = self.device.frame().expect("a frame");
        let sink = Sink::new(&self.device, &frame, &self.pipelines, &self.handles);
        f(&sink);
        frame.commit().expect("the commit");
    }
}

#[allow(clippy::too_many_arguments)]
fn reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    qp: &[i32],
    kp: &[i32],
    head_dim: usize,
    sm_scale: f32,
    bias: &dyn Fn(usize, usize, usize, usize) -> f32,
) -> Vec<f32> {
    let qh = Q_HEADS as usize;
    let kh = KV_HEADS as usize;
    let rows = *qp.last().unwrap() as usize;
    let group = qh / kh;
    let mut out = vec![0.0f32; rows * qh * head_dim];
    for s in 0..qp.len() - 1 {
        let (qb, qe) = (qp[s] as usize, qp[s + 1] as usize);
        let (kb, ke) = (kp[s] as usize, kp[s + 1] as usize);
        for row in qb..qe {
            for head in 0..qh {
                let kvh = head / group;
                let mut scores = Vec::with_capacity(ke - kb);
                for j in kb..ke {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot +=
                            q[(row * qh + head) * head_dim + d] * k[(j * kh + kvh) * head_dim + d];
                    }
                    scores.push(dot * sm_scale + bias(s, row, j, head));
                }
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if !m.is_finite() {
                    continue;
                }
                let mut denom = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for (n, j) in (kb..ke).enumerate() {
                    if !scores[n].is_finite() {
                        continue;
                    }
                    let w = (scores[n] - m).exp();
                    denom += w;
                    for d in 0..head_dim {
                        acc[d] += w * v[(j * kh + kvh) * head_dim + d];
                    }
                }
                for d in 0..head_dim {
                    out[(row * qh + head) * head_dim + d] = acc[d] / denom;
                }
            }
        }
    }
    out
}

fn compare(what: &str, want: &[f32], got: &[f32], bar: f32) {
    assert_eq!(want.len(), got.len(), "{what}: length");
    let mut worst = 0.0f32;
    let mut at = 0usize;
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        assert!(g.is_finite(), "{what}: output at {i} is {g}");
        let d = (w - g).abs();
        if d > worst {
            worst = d;
            at = i;
        }
    }
    assert!(
        worst <= bar,
        "{what}: parts from the reference by {worst:.3e} at {at} (want {}, got {})",
        want[at],
        got[at]
    );
}

fn run_case(rig: &Rig, head_dim: usize, mask_kind: &str) {
    let dense = mask_kind == "dense";
    let (qp, kp) = if dense {
        let images = vec![3, 31, 31, 34, 73];
        (images.clone(), images)
    } else {
        (indptr(&Q_LENS), indptr(&KV_LENS))
    };
    let q_rows = *qp.last().unwrap() as usize + if dense { 3 } else { 0 };
    let kv_rows = if dense {
        q_rows
    } else {
        *kp.last().unwrap() as usize
    };
    let qh = Q_HEADS as usize;
    let kh = KV_HEADS as usize;
    let sm_scale = (head_dim as f32).sqrt().recip();

    let q: Vec<f32> = (0..(q_rows * qh * head_dim) as u64)
        .map(|at| bf16_round(unit(at)))
        .collect();
    let k: Vec<f32> = (0..(kv_rows * kh * head_dim) as u64)
        .map(|at| bf16_round(unit(at ^ 0xA5A5)))
        .collect();
    let v: Vec<f32> = (0..(kv_rows * kh * head_dim) as u64)
        .map(|at| bf16_round(unit(at ^ 0x5A5A)))
        .collect();

    let (_qb, hq) = rig.bf16(&q);
    let (_kb, hk) = rig.bf16(&k);
    let (_vb, hv) = rig.bf16(&v);
    let (_qpb, hqp) = rig.i32s(&qp);
    let (_kpb, hkp) = rig.i32s(&kp);
    let output_len = q_rows * qh * head_dim;
    let (_ob, ho) = if dense {
        rig.bf16(&vec![f32::NAN; output_len])
    } else {
        rig.empty_bf16(output_len)
    };

    let qt = Tensor::new(hq, q_rows as u32, (qh * head_dim) as u32, Dtype::Bf16);
    let kt = Tensor::new(hk, kv_rows as u32, (kh * head_dim) as u32, Dtype::Bf16);
    let vt = Tensor::new(hv, kv_rows as u32, (kh * head_dim) as u32, Dtype::Bf16);
    let qpt = Tensor::new(hqp, qp.len() as u32, 1, Dtype::I32);
    let kpt = Tensor::new(hkp, kp.len() as u32, 1, Dtype::I32);
    let ot = Tensor::new(ho, q_rows as u32, (qh * head_dim) as u32, Dtype::Bf16);

    let max_len: u32 = 24;
    let span = (2 * max_len - 1) as usize;
    let table: Vec<f32> = (0..(qh * span) as u64)
        .map(|at| 0.5 * unit(at ^ 0xB1A5))
        .collect();

    let (_tb, htab) = rig.f32s(&table);

    let mask = match mask_kind {
        "segments" => RaggedMask::Segments,
        _ => RaggedMask::RelativeBias {
            table: Tensor::new(htab, qh as u32, span as u32, Dtype::F32),
            max_len,
        },
    };

    let bias = |s: usize, row: usize, j: usize, head: usize| -> f32 {
        if mask_kind != "bias" {
            return 0.0;
        }
        let qi = row as i64 - qp[s] as i64;
        let kj = j as i64 - kp[s] as i64;
        let at = (kj - qi + max_len as i64 - 1).clamp(0, span as i64 - 1) as usize;
        table[head * span + at]
    };
    let mut want = reference(&q, &k, &v, &qp, &kp, head_dim, sm_scale, &bias);

    if dense {
        rig.fire(|s| {
            dense::bidirectional(s, qt, kt, vt, qpt, head_dim as u32, sm_scale, ot)
                .expect("the dense launch")
        });
        let got = rig.read_bf16(ho, output_len);
        let end = want.len();
        want.resize(output_len, 0.0);
        compare(&format!("dense d{head_dim}"), &want, &got, 2e-3);
        assert!(
            got[..qp[0] as usize * qh * head_dim]
                .iter()
                .all(|&x| x == 0.0)
        );
        assert!(got[end..].iter().all(|&x| x == 0.0));
        return;
    }

    for (arm, bar) in [(Arm::Scalar, 3e-3f32), (Arm::Tiled, 4e-3f32)] {
        if arm == Arm::Tiled && !(head_dim == 64 || head_dim == 128) {
            continue;
        }
        rig.fire(|s| {
            ragged::fire(
                s,
                arm,
                qt,
                kt,
                vt,
                qpt,
                kpt,
                head_dim as u32,
                KV_HEADS,
                sm_scale,
                &mask,
                ot,
            )
            .expect("the launch")
        });
        let got = rig.read_bf16(ho, output_len);
        compare(
            &format!("ragged {arm:?} d{head_dim} {mask_kind}"),
            &want,
            &got,
            bar,
        );
    }
}

#[test]
fn the_ragged_attention_answers_its_host_reference_every_case() {
    let _device = crate::device_alone();
    let rig = Rig::open().expect("a Metal device for the attention launches");
    for head_dim in [64usize, 128] {
        for mask in ["segments", "bias"] {
            run_case(&rig, head_dim, mask);
        }
    }
    run_case(&rig, 32, "segments");
    for head_dim in [40, 65, 72, 129] {
        run_case(&rig, head_dim, "dense");
    }
}
