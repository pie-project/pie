#![cfg(target_vendor = "apple")]

//! The gated delta product (three updates a row) through
//! `backend_metal::kernels_metal::ssm::gated_delta_product` against a host
//! reference: a decode step (a lane a row) and a prompt (each lane's rows in
//! order), over banks named out of order.

use crate::common::bf16_nearest;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::ssm;
use backend_metal::kernels_metal::tensor::RecurrentPool;
use backend_metal::kernels_metal::{StateMap, Tensor};
use poem_ir::Dtype;

const K_HEADS: u32 = 2;
const V_HEADS: u32 = 4;
const K_DIM: u32 = 128;
const V_DIM: u32 = 64;
const N: u32 = 3;
const QKV: u32 = K_HEADS * K_DIM * (1 + N) + V_HEADS * N * V_DIM;
const GATES: u32 = V_HEADS * (1 + N);
const Y: u32 = V_HEADS * V_DIM;
/// A bank, `[v_heads, v_dim, k_dim]`: a value column's keys together.
const BANK: u64 = V_HEADS as u64 * V_DIM as u64 * K_DIM as u64;
const SLOTS: u32 = 3;

/// The degenerate segment table's length in words: its head and one base.
const STATE_MAP: [u64; StateMap::HEAD + 1] = [0; StateMap::HEAD + 1];

fn unit(at: u64) -> f32 {
    let mut x = at.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678_9ABC_DEF0;
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    ((x >> 32) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn as_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn ints(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|i| i.to_le_bytes()).collect()
}

fn l2normed(x: &[f32], scale: f32) -> Vec<f32> {
    let inv = (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt().recip() * scale;
    x.iter().map(|v| v * inv).collect()
}

/// One row through a bank: its output.
fn host_row(bank: &mut [f32], qkv: &[f32], gates: &[f32]) -> Vec<f32> {
    let (kh, vh, dk, dv, n) = (
        K_HEADS as usize,
        V_HEADS as usize,
        K_DIM as usize,
        V_DIM as usize,
        N as usize,
    );
    let keys = kh * dk;
    let values_at = keys * (1 + n);
    let mut out = vec![0f32; vh * dv];
    for h in 0..vh {
        let hk = h / (vh / kh);
        let s = &mut bank[h * dv * dk..(h + 1) * dv * dk];
        let decay = gates[h].exp();
        s.iter_mut().for_each(|x| *x *= decay);
        for j in 0..n {
            let k0 = keys + (hk * n + j) * dk;
            let k = l2normed(&qkv[k0..k0 + dk], 1.0);
            let v0 = values_at + (h * n + j) * dv;
            let beta = gates[vh + h * n + j];
            for c in 0..dv {
                let cell = &mut s[c * dk..(c + 1) * dk];
                let kv: f32 = cell.iter().zip(&k).map(|(a, b)| a * b).sum();
                let delta = (qkv[v0 + c] - kv) * beta;
                cell.iter_mut().zip(&k).for_each(|(a, b)| *a += b * delta);
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let q = l2normed(&qkv[hk * dk..(hk + 1) * dk], (dk as f32).sqrt().recip());
        for c in 0..dv {
            out[h * dv + c] = s[c * dk..(c + 1) * dk]
                .iter()
                .zip(&q)
                .map(|(a, b)| a * b)
                .sum();
        }
    }
    out
}

#[test]
fn the_gated_delta_product_answers_its_host_reference() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    // A decode step of three lanes, then a prompt of two lanes of 3 and 2.
    check(&device, None, &[2, 0, 1], 0x11);
    check(&device, Some(&[3, 2]), &[1, 0], 0x22);
}

/// Lanes of `lens` rows (none: a decode step, a lane a row) over the banks
/// `slots` name; the outputs and banks against the host's.
fn check(device: &Context, lens: Option<&[u32]>, slots: &[i32], seed: u64) {
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let lane_rows: Vec<u32> = lens.map_or_else(|| vec![1; slots.len()], <[u32]>::to_vec);
    let rows: u32 = lane_rows.iter().sum();

    let qkv_bits: Vec<[u8; 2]> = (0..u64::from(rows * QKV))
        .map(|at| bf16_nearest(unit(at ^ (seed << 40))))
        .collect();
    let qkv: Vec<f32> = qkv_bits
        .iter()
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
        .collect();
    let gates: Vec<f32> = (0..u64::from(rows * GATES))
        .map(|at| {
            let x = unit(at ^ (seed << 44) ^ 0xA5A5);
            if at % u64::from(GATES) < u64::from(V_HEADS) {
                -0.05 - 0.2 * x.abs()
            } else {
                0.5 + 0.5 * x
            }
        })
        .collect();
    let mut banks: Vec<f32> = (0..u64::from(SLOTS) * BANK)
        .map(|at| 0.1 * unit(at ^ (seed << 48) ^ 0xC3C3))
        .collect();
    // The slot table a row: each row its lane's bank.
    let row_slots: Vec<i32> = lane_rows
        .iter()
        .zip(slots)
        .flat_map(|(&len, &slot)| std::iter::repeat_n(slot, len as usize))
        .collect();
    let mut indptr = vec![0i32];
    for &len in &lane_rows {
        indptr.push(indptr.last().copied().unwrap_or(0) + len as i32);
    }

    let upload = |bytes: &[u8]| {
        let mut b = Buffer::zeroed(device, bytes.len().max(16) as u64).expect("a buffer");
        b.write(0, bytes).expect("the bytes land");
        b
    };
    let qkv_b = upload(&qkv_bits.concat());
    let gates_b = upload(&as_bytes(&gates));
    let state_b = upload(&as_bytes(&banks));
    let slots_b = upload(&ints(&row_slots));
    let indptr_b = upload(&ints(&indptr));
    let y_b = Buffer::zeroed(device, u64::from(rows * Y) * 4).expect("y");
    let map_b = upload(&StateMap::whole(BANK).bytes());
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");

    let state = Tensor::new(bind(&state_b), SLOTS * V_HEADS * V_DIM, K_DIM, Dtype::F32);
    let pool = RecurrentPool {
        state,
        slots: Tensor::new(bind(&slots_b), rows, 1, Dtype::U32),
        conv_state: state,
        new_conv_state: state,
        segments: Tensor::new(bind(&map_b), 1, STATE_MAP.len() as u32, Dtype::U64),
    };
    let h_y = bind(&y_b);
    let frame = device.frame().expect("a frame");
    let sink = Sink::new(device, &frame, &pipelines, &handles);
    ssm::gated_delta_product(
        &sink,
        Tensor::new(bind(&qkv_b), rows, QKV, Dtype::Bf16),
        lens.map(|_| Tensor::new(bind(&indptr_b), slots.len() as u32 + 1, 1, Dtype::I32)),
        Tensor::new(bind(&gates_b), rows, GATES, Dtype::F32),
        &pool,
        (K_HEADS, V_HEADS, K_DIM, V_DIM, N),
        Tensor::new(h_y, rows, Y, Dtype::F32),
    )
    .expect("the product");
    frame.commit().expect("the commit");

    let mut want = Vec::new();
    let mut row = 0usize;
    for (lane, &len) in lane_rows.iter().enumerate() {
        let at = slots[lane] as usize * BANK as usize;
        let bank = &mut banks[at..at + BANK as usize];
        for _ in 0..len {
            let (q0, g0) = (row * QKV as usize, row * GATES as usize);
            want.extend(host_row(
                bank,
                &qkv[q0..q0 + QKV as usize],
                &gates[g0..g0 + GATES as usize],
            ));
            row += 1;
        }
    }
    let got_y = floats(&handles.read(h_y, u64::from(rows * Y) * 4).expect("read y"));
    let got_banks = floats(
        &handles
            .read(state.buf, u64::from(SLOTS) * BANK * 4)
            .expect("read banks"),
    );
    for (what, got, want) in [("output", &got_y, &want), ("bank", &got_banks, &banks)] {
        for (at, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4 + 1e-4 * w.abs(),
                "{what} {at}: {g} where the host answers {w}"
            );
        }
    }
}
