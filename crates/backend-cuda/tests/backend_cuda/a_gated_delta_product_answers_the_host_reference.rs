//! The gated delta product (three updates a row) on the device against a
//! host reference: a decode step (a lane a row) and a prompt (each lane's
//! rows in order), over f32 state rows named out of order.

use backend_cuda::device::Buffer;
use backend_cuda::kernels_cuda::{RecurrentPool, Segments, Snapshots, Tensor};
use poem_ir::Dtype;

const K_HEADS: usize = 2;
const V_HEADS: usize = 4;
const K_DIM: usize = 64;
const V_DIM: usize = 48;
const N: usize = 3;
const QKV: usize = K_HEADS * K_DIM * (1 + N) + V_HEADS * N * V_DIM;
const GATES: usize = V_HEADS * (1 + N);
const STATE: usize = V_HEADS * K_DIM * V_DIM;

/// A deterministic stream in `[-1, 1)`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let unit = (self.0 >> 40) as f32 / (1u64 << 24) as f32;
        2.0 * unit - 1.0
    }
}

fn bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn l2normed(x: &[f32], scale: f32) -> Vec<f32> {
    let inv = (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt().recip() * scale;
    x.iter().map(|v| v * inv).collect()
}

/// One row through a lane's state, `[v_heads, k_dim, v_dim]`: its output.
fn host_row(state: &mut [f32], qkv: &[f32], gates: &[f32]) -> Vec<f32> {
    #[allow(clippy::cast_precision_loss)]
    let q_scale = (K_DIM as f32).sqrt().recip();
    let k_at = K_HEADS * K_DIM;
    let v_at = k_at + K_HEADS * N * K_DIM;
    let mut out = vec![0f32; V_HEADS * V_DIM];
    for h in 0..V_HEADS {
        let hk = h / (V_HEADS / K_HEADS);
        let s = &mut state[h * K_DIM * V_DIM..(h + 1) * K_DIM * V_DIM];
        let decay = gates[h].exp();
        s.iter_mut().for_each(|x| *x *= decay);
        for j in 0..N {
            let k0 = k_at + (hk * N + j) * K_DIM;
            let k = l2normed(&qkv[k0..k0 + K_DIM], 1.0);
            let v0 = v_at + (h * N + j) * V_DIM;
            let beta = gates[V_HEADS + h * N + j];
            for c in 0..V_DIM {
                let kv: f32 = (0..K_DIM).map(|r| s[r * V_DIM + c] * k[r]).sum();
                let delta = beta * (qkv[v0 + c] - kv);
                for r in 0..K_DIM {
                    s[r * V_DIM + c] += k[r] * delta;
                }
            }
        }
        let q = l2normed(&qkv[hk * K_DIM..(hk + 1) * K_DIM], q_scale);
        for c in 0..V_DIM {
            out[h * V_DIM + c] = (0..K_DIM).map(|r| s[r * V_DIM + c] * q[r]).sum();
        }
    }
    out
}

fn upload(bytes: &[u8]) -> Buffer {
    let mut buffer = Buffer::zeroed(bytes.len().max(16)).expect("a device buffer");
    buffer.write(0, bytes).expect("the bytes land");
    buffer
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i32_bytes(xs: &[i32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_f32(buffer: &Buffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; 4 * n];
    buffer.read(0, &mut bytes).expect("the buffer reads");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn close(what: &str, got: &[f32], want: &[f32]) {
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-4 + 1e-4 * w.abs(),
            "{what} {at}: {g} where the host answers {w}"
        );
    }
}

/// Runs lanes of `lens` rows (none: a decode step, a lane a row) over the
/// slots `slots` of a three-slot pool and checks outputs and states.
fn check(lens: Option<&[usize]>, slots: &[i32], seed: u64) {
    let device = backend_cuda::device::ctx::Context::bind(0, None).expect("the device binds");
    let mut rng = Lcg(seed);
    let lane_rows: Vec<usize> = lens.map_or_else(|| vec![1; slots.len()], <[usize]>::to_vec);
    let rows: usize = lane_rows.iter().sum();
    let qkv_bits: Vec<u16> = (0..rows * QKV).map(|_| bf16_bits(rng.next())).collect();
    let qkv: Vec<f32> = qkv_bits.iter().map(|&b| bf16_value(b)).collect();
    let gates: Vec<f32> = (0..rows * GATES)
        .map(|at| {
            let x = rng.next();
            if at % GATES < V_HEADS {
                -0.05 - 0.2 * x.abs()
            } else {
                0.5 + 0.5 * x
            }
        })
        .collect();
    let mut states: Vec<f32> = (0..3 * STATE).map(|_| 0.1 * rng.next()).collect();

    let qkv_buf = upload(
        &qkv_bits
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let gates_buf = upload(&f32_bytes(&gates));
    let state_buf = upload(&f32_bytes(&states));
    let ids_buf = upload(&i32_bytes(slots));
    let y_buf = Buffer::zeroed(4 * rows * V_HEADS * V_DIM).expect("an output");
    let mut indptr = vec![0i32];
    for &len in &lane_rows {
        indptr.push(indptr.last().copied().unwrap_or(0) + i32::try_from(len).unwrap());
    }
    let indptr_buf = upload(&i32_bytes(&indptr));

    let t = |buf: &Buffer, rows: usize, width: usize, dtype| {
        Tensor::new(
            buf.ptr(),
            u32::try_from(rows).unwrap(),
            u32::try_from(width).unwrap(),
            dtype,
        )
    };
    let pool = RecurrentPool {
        slab: t(&state_buf, 3, STATE, Dtype::F32),
        slot_ids: t(&ids_buf, slots.len(), 1, Dtype::I32),
        slot_stride_elems: i64::try_from(STATE).unwrap(),
        conv_slab: Tensor::ABSENT,
        conv_stride: 0,
        write_state: true,
        write_state_mask: Tensor::ABSENT,
        commit_len: Tensor::ABSENT,
        begin_at: Tensor::ABSENT,
        fused_decay: false,
        snapshots: Snapshots::NONE,
        segments: Segments::ONE,
    };
    let mut y = t(&y_buf, rows, V_HEADS * V_DIM, Dtype::F32);
    backend_cuda::kernels_cuda::ssm::gated_delta_product(
        device.ctx(),
        t(&qkv_buf, rows, QKV, Dtype::Bf16),
        t(&gates_buf, rows, GATES, Dtype::F32),
        &pool,
        lens.map(|_| t(&indptr_buf, slots.len() + 1, 1, Dtype::I32)),
        (
            K_HEADS as u32,
            V_HEADS as u32,
            K_DIM as u32,
            V_DIM as u32,
            N as u32,
        ),
        &mut y,
    )
    .expect("the product launches");
    device.synchronize().expect("the stream drains");

    let mut want = Vec::with_capacity(rows * V_HEADS * V_DIM);
    let mut row = 0;
    for (lane, &len) in lane_rows.iter().enumerate() {
        let slot = usize::try_from(slots[lane]).unwrap();
        let state = &mut states[slot * STATE..(slot + 1) * STATE];
        for _ in 0..len {
            want.extend(host_row(
                state,
                &qkv[row * QKV..(row + 1) * QKV],
                &gates[row * GATES..(row + 1) * GATES],
            ));
            row += 1;
        }
    }
    close("output", &read_f32(&y_buf, want.len()), &want);
    close("state", &read_f32(&state_buf, states.len()), &states);
}

#[test]
fn a_gated_delta_product_answers_the_host_reference() {
    if !crate::common::require_device() {
        return;
    }
    check(None, &[2, 0, 1], 0x9e37_79b9_7f4a_7c15);
    check(Some(&[3, 2]), &[1, 0], 0x0bad_cafe_1234_5678);
}
