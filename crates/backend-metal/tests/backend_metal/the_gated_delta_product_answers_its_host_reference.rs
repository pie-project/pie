#![cfg(target_vendor = "apple")]

//! The gated delta product (three updates a row) through
//! `backend_metal::kernels_metal::ssm` against a host reference: a decode
//! step (a lane a row) and a prompt (each lane's rows in order, one lane
//! landing a snapshot), over banks named out of order; a buffering fire's
//! extended rows (a lane's carried rows re-stepped ahead of its own, each
//! lane committing a prefix, one snapshotting), its own rows' keys and
//! corrected values landed; and a beam group's fold of buffered rows read
//! through a page table.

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

/// The key and value heads, their widths and the updates a row.
type Dims = (u32, u32, u32, u32, u32);
const DIMS: Dims = (K_HEADS, V_HEADS, K_DIM, V_DIM, N);

/// The widths of a row of `q k v`, of gates and of a bank.
fn widths((kh, vh, dk, dv, n): Dims) -> (u32, u32, u32) {
    (kh * dk * (1 + n) + vh * n * dv, vh * (1 + n), vh * dv * dk)
}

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

/// One row through a bank: its output; its corrected values pushed on `u`
/// (`householder` a value head).
fn host_row(
    (kh, vh, dk, dv, n): Dims,
    bank: &mut [f32],
    qkv: &[f32],
    gates: &[f32],
    u: &mut Vec<f32>,
) -> Vec<f32> {
    let [kh, vh, dk, dv, n] = [kh, vh, dk, dv, n].map(|d| d as usize);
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
                u.push(delta);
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

/// A buffered row folded into a bank by its stored gates, raw keys and
/// corrected values: `S <- g S`, then `S += k_j u_j^T` each update.
fn host_fold(bank: &mut [f32], gates: &[f32], keys: &[f32], u: &[f32]) {
    let (kh, vh, dk, dv, n) = (
        K_HEADS as usize,
        V_HEADS as usize,
        K_DIM as usize,
        V_DIM as usize,
        N as usize,
    );
    for h in 0..vh {
        let hk = h / (vh / kh);
        let s = &mut bank[h * dv * dk..(h + 1) * dv * dk];
        let decay = gates[h].exp();
        s.iter_mut().for_each(|x| *x *= decay);
        for j in 0..n {
            let k0 = (hk * n + j) * dk;
            let k = l2normed(&keys[k0..k0 + dk], 1.0);
            for c in 0..dv {
                let uc = u[(h * n + j) * dv + c];
                s[c * dk..(c + 1) * dk]
                    .iter_mut()
                    .zip(&k)
                    .for_each(|(a, b)| *a += b * uc);
            }
        }
    }
}

/// `rows` rows of bf16 `q k v` (their bits and values) and of gates.
fn rows_of(dims: Dims, rows: u32, seed: u64) -> (Vec<[u8; 2]>, Vec<f32>, Vec<f32>) {
    let (qkv_width, gates_width, _) = widths(dims);
    let qkv_bits: Vec<[u8; 2]> = (0..u64::from(rows * qkv_width))
        .map(|at| bf16_nearest(unit(at ^ (seed << 40))))
        .collect();
    let qkv: Vec<f32> = qkv_bits
        .iter()
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
        .collect();
    let gates: Vec<f32> = (0..u64::from(rows * gates_width))
        .map(|at| {
            let x = unit(at ^ (seed << 44) ^ 0xA5A5);
            if at % u64::from(gates_width) < u64::from(dims.1) {
                -0.05 - 0.2 * x.abs()
            } else {
                0.5 + 0.5 * x
            }
        })
        .collect();
    (qkv_bits, qkv, gates)
}

fn banks_of(bank: u64, seed: u64) -> Vec<f32> {
    (0..u64::from(SLOTS) * bank)
        .map(|at| 0.1 * unit(at ^ (seed << 48) ^ 0xC3C3))
        .collect()
}

fn agree(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: as many values as the host's"
    );
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-4 + 1e-4 * w.abs(),
            "{what} {at}: {g} where the host answers {w}"
        );
    }
}

/// A lane's snapshot row of the table (`ssm::Snapshots`, one piece a
/// record): its rows (0 ends them), then a slot each.
fn snap_row(snaps: &[(i32, i32)]) -> Vec<i32> {
    let mut row = vec![0i32; 2 * ssm::RS_SNAPSHOTS as usize];
    for (at, &(r, slot)) in snaps.iter().enumerate() {
        row[at] = r;
        row[ssm::RS_SNAPSHOTS as usize + at] = slot;
    }
    row
}

#[test]
fn the_gated_delta_product_answers_its_host_reference() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    // A decode step of three lanes, then a prompt of two lanes of 3 and 2,
    // the first landing its state after 2 rows in slot 2.
    check(&device, DIMS, None, &[2, 0, 1], None, 0x11);
    check(&device, DIMS, Some(&[3, 2]), &[1, 0], Some((0, 2, 2)), 0x22);
    // A long prompt beside short ones, and heads neither of whose widths
    // fills its last simdgroup.
    check(&device, DIMS, Some(&[1, 300, 17]), &[2, 0, 1], None, 0x55);
    // One lane, its state carried from a first pass to a second.
    check(&device, DIMS, Some(&[70]), &[1], None, 0x88);
    for dims in [(2, 2, 40, 6, 2), (1, 3, 200, 9, 3)] {
        check(&device, dims, None, &[1, 2], None, 0x66);
        check(
            &device,
            dims,
            Some(&[9, 33]),
            &[0, 1],
            Some((1, 7, 2)),
            0x77,
        );
    }
    // A buffering fire: lane 0 carries 2 rows ahead of its 2 and commits 3;
    // lane 1 carries none ahead of its 3, commits 1 and snapshots after 2
    // into slot 2.
    committed(&device, 0x33);
    // A beam group's fold of 3 buffered rows into slot 2.
    fold(&device, 0x44);
}

/// Lanes of `lens` rows (none: a decode step, a lane a row) over the banks
/// `slots` name, a lane alone in two passes; the outputs and banks against the host's.
/// `snap`: a lane, the row it lands its state after, and the slot.
fn check(
    device: &Context,
    dims: Dims,
    lens: Option<&[u32]>,
    slots: &[i32],
    snap: Option<(usize, i32, i32)>,
    seed: u64,
) {
    let (_, v_heads, k_dim, v_dim, _) = dims;
    let (qkv_width, gates_width, bank) = widths(dims);
    let (y_width, bank) = (v_heads * v_dim, u64::from(bank));
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let lane_rows: Vec<u32> = lens.map_or_else(|| vec![1; slots.len()], <[u32]>::to_vec);
    let rows: u32 = lane_rows.iter().sum();
    let (qkv_bits, qkv, gates) = rows_of(dims, rows, seed);
    let mut banks = banks_of(bank, seed);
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
    let passes = match indptr[..] {
        [0, end] if end > 1 => vec![vec![0, end / 3], vec![end / 3, end]],
        _ => vec![indptr],
    };
    let indptrs: Vec<Buffer> = passes.iter().map(|p| upload(&ints(p))).collect();
    let y_b = Buffer::zeroed(device, u64::from(rows * y_width) * 4).expect("y");
    let map_b = upload(&StateMap::whole(bank).bytes());
    let snap_table: Vec<i32> = (0..slots.len())
        .flat_map(|lane| match snap {
            Some((at, row, slot)) if at == lane => snap_row(&[(row, slot)]),
            _ => snap_row(&[]),
        })
        .collect();
    let snaps_b = upload(&ints(&snap_table));
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");

    let state = Tensor::new(bind(&state_b), SLOTS * v_heads * v_dim, k_dim, Dtype::F32);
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
    for indptr_b in &indptrs {
        ssm::gated_delta_product(
            &sink,
            Tensor::new(bind(&qkv_b), rows, qkv_width, Dtype::Bf16),
            lens.map(|_| Tensor::new(bind(indptr_b), slots.len() as u32 + 1, 1, Dtype::I32)),
            Tensor::new(bind(&gates_b), rows, gates_width, Dtype::F32),
            &pool,
            dims,
            Tensor::new(h_y, rows, y_width, Dtype::F32),
            snap.map(|_| ssm::Snapshots {
                table: Tensor::new(bind(&snaps_b), snap_table.len() as u32, 1, Dtype::I32),
                lane0: 0,
            }),
        )
        .expect("the product");
    }
    frame.commit().expect("the commit");

    let mut want = Vec::new();
    let mut row = 0usize;
    for (lane, &len) in lane_rows.iter().enumerate() {
        let at = slots[lane] as usize * bank as usize;
        for t in 0..len {
            let (q0, g0) = (row * qkv_width as usize, row * gates_width as usize);
            want.extend(host_row(
                dims,
                &mut banks[at..at + bank as usize],
                &qkv[q0..q0 + qkv_width as usize],
                &gates[g0..g0 + gates_width as usize],
                &mut Vec::new(),
            ));
            if let Some((who, after, slot)) = snap
                && who == lane
                && t + 1 == after as u32
            {
                let to = slot as usize * bank as usize;
                let landed = banks[at..at + bank as usize].to_vec();
                banks[to..to + bank as usize].copy_from_slice(&landed);
            }
            row += 1;
        }
    }
    let got_y = floats(
        &handles
            .read(h_y, u64::from(rows * y_width) * 4)
            .expect("read y"),
    );
    let got_banks = floats(
        &handles
            .read(state.buf, u64::from(SLOTS) * bank * 4)
            .expect("read banks"),
    );
    agree("output", &got_y, &want);
    agree("bank", &got_banks, &banks);
}

/// A buffering fire's extended rows: lane 0 (bank 1) carries 2 rows ahead
/// of its own 2 and commits 3 of its 4; lane 1 (bank 0) carries none ahead
/// of its own 3, commits 1 and lands its state after 2 in bank 2. Every
/// extended row's output, the banks, and the own rows' keys and corrected
/// values against the host's.
fn committed(device: &Context, seed: u64) {
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    // Own rows a lane, carried rows ahead, commit, bank.
    let lanes: [(u32, u32, i32, i32); 2] = [(2, 2, 3, 1), (3, 0, 1, 0)];
    let ext: u32 = lanes.iter().map(|l| l.0 + l.1).sum();
    let own: u32 = lanes.iter().map(|l| l.0).sum();
    let (qkv_bits, qkv, gates) = rows_of(DIMS, ext, seed);
    let mut banks = banks_of(BANK, seed);
    let mut indptr = vec![0i32];
    for l in &lanes {
        indptr.push(indptr.last().copied().unwrap_or(0) + l.0 as i32);
    }
    let replay: Vec<i32> = lanes.iter().map(|l| l.1 as i32).collect();
    let commit: Vec<i32> = lanes.iter().map(|l| l.2).collect();
    let lane_slots: Vec<i32> = lanes.iter().map(|l| l.3).collect();
    let snap_table: Vec<i32> = [snap_row(&[]), snap_row(&[(2, 2)])].concat();

    let upload = |bytes: &[u8]| {
        let mut b = Buffer::zeroed(device, bytes.len().max(16) as u64).expect("a buffer");
        b.write(0, bytes).expect("the bytes land");
        b
    };
    let qkv_b = upload(&qkv_bits.concat());
    let gates_b = upload(&as_bytes(&gates));
    let state_b = upload(&as_bytes(&banks));
    let indptr_b = upload(&ints(&indptr));
    let replay_b = upload(&ints(&replay));
    let commit_b = upload(&ints(&commit));
    let slots_b = upload(&ints(&lane_slots));
    let snaps_b = upload(&ints(&snap_table));
    let map_b = upload(&StateMap::whole(BANK).bytes());
    let work_b = Buffer::zeroed(device, lanes.len() as u64 * BANK * 4).expect("work");
    let y_b = Buffer::zeroed(device, u64::from(ext * Y) * 4).expect("y");
    let key_width = K_HEADS * K_DIM * N;
    let u_width = V_HEADS * V_DIM * N;
    let keys_b = Buffer::zeroed(device, u64::from(own * key_width) * 2).expect("keys");
    let u_b = Buffer::zeroed(device, u64::from(own * u_width) * 4).expect("u");
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");

    let state = Tensor::new(bind(&state_b), SLOTS * V_HEADS * V_DIM, K_DIM, Dtype::F32);
    let lane_slots_t = Tensor::new(bind(&slots_b), lanes.len() as u32, 1, Dtype::I32);
    let pool = RecurrentPool {
        state,
        slots: lane_slots_t,
        conv_state: state,
        new_conv_state: state,
        segments: Tensor::new(bind(&map_b), 1, STATE_MAP.len() as u32, Dtype::U64),
    };
    let replay_t = Tensor::new(bind(&replay_b), lanes.len() as u32, 1, Dtype::I32);
    let committed = ssm::Committed {
        replay: replay_t,
        commit: Tensor::new(bind(&commit_b), lanes.len() as u32, 1, Dtype::I32),
        slots: lane_slots_t,
        lane0: 0,
        ext_replay: replay_t,
    };
    let (h_y, h_keys, h_u) = (bind(&y_b), bind(&keys_b), bind(&u_b));
    let frame = device.frame().expect("a frame");
    let sink = Sink::new(device, &frame, &pipelines, &handles);
    ssm::gated_delta_product_committed(
        &sink,
        Tensor::new(bind(&qkv_b), ext, QKV, Dtype::Bf16),
        Tensor::new(bind(&indptr_b), lanes.len() as u32 + 1, 1, Dtype::I32),
        &committed,
        Tensor::new(bind(&gates_b), ext, GATES, Dtype::F32),
        &pool,
        Tensor::new(bind(&work_b), lanes.len() as u32, BANK as u32, Dtype::F32),
        (K_HEADS, V_HEADS, K_DIM, V_DIM, N),
        Tensor::new(h_y, ext, Y, Dtype::F32),
        ssm::ProductPlanes {
            keys: Tensor::new(h_keys, own, key_width, Dtype::Bf16),
            u: Tensor::new(h_u, own, u_width, Dtype::F32),
        },
        Some(ssm::Snapshots {
            table: Tensor::new(bind(&snaps_b), snap_table.len() as u32, 1, Dtype::I32),
            lane0: 0,
        }),
    )
    .expect("the committed product");
    frame.commit().expect("the commit");

    let (mut want_y, mut want_keys, mut want_u) = (Vec::new(), Vec::new(), Vec::new());
    let mut row = 0usize;
    for (lane, &(own_rows, carried, keep, slot)) in lanes.iter().enumerate() {
        let at = slot as usize * BANK as usize;
        let mut walk = banks[at..at + BANK as usize].to_vec();
        for t in 0..own_rows + carried {
            let (q0, g0) = (row * QKV as usize, row * GATES as usize);
            let mut u = Vec::new();
            want_y.extend(host_row(
                DIMS,
                &mut walk,
                &qkv[q0..q0 + QKV as usize],
                &gates[g0..g0 + GATES as usize],
                &mut u,
            ));
            if t >= carried {
                let k0 = q0 + (K_HEADS * K_DIM) as usize;
                want_keys.extend_from_slice(&qkv[k0..k0 + key_width as usize]);
                want_u.extend(u);
            }
            if lane == 1 && t + 1 == 2 {
                let to = 2 * BANK as usize;
                banks[to..to + BANK as usize].copy_from_slice(&walk);
            }
            if t + 1 == keep as u32 {
                banks[at..at + BANK as usize].copy_from_slice(&walk);
            }
            row += 1;
        }
    }
    let read = |h: u32, n: u32| floats(&handles.read(h, u64::from(n) * 4).expect("a read"));
    agree("extended output", &read(h_y, ext * Y), &want_y);
    agree(
        "committed bank",
        &read(state.buf, (u64::from(SLOTS) * BANK) as u32),
        &banks,
    );
    agree("own corrected values", &read(h_u, own * u_width), &want_u);
    let keys: Vec<f32> = handles
        .read(h_keys, u64::from(own * key_width) * 2)
        .expect("read keys")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
        .collect();
    assert_eq!(keys, want_keys, "the own rows land their raw keys");
}

/// A beam group's fold: lane 0 (bank 2) folds the 3 rows its beams share,
/// buffered in page 0 of each plane's slab (4 rows a page), its page table
/// row starting past them.
fn fold(device: &Context, seed: u64) {
    const PAGE: u32 = 4;
    const FOLDED: u32 = 3;
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let (qkv_bits, qkv, gates) = rows_of(DIMS, FOLDED, seed);
    let mut banks = banks_of(BANK, seed);
    // The rows' corrected values, from a walk of their own.
    let mut walk = banks_of(BANK, seed ^ 0xF00D)[..BANK as usize].to_vec();
    let key_width = (K_HEADS * K_DIM * N) as usize;
    let mut keys_bits: Vec<[u8; 2]> = Vec::new();
    let mut keys: Vec<f32> = Vec::new();
    let mut us: Vec<f32> = Vec::new();
    for t in 0..FOLDED as usize {
        let (q0, g0) = (t * QKV as usize, t * GATES as usize);
        host_row(
            DIMS,
            &mut walk,
            &qkv[q0..q0 + QKV as usize],
            &gates[g0..g0 + GATES as usize],
            &mut us,
        );
        let k0 = q0 + (K_HEADS * K_DIM) as usize;
        keys_bits.extend_from_slice(&qkv_bits[k0..k0 + key_width]);
        keys.extend_from_slice(&qkv[k0..k0 + key_width]);
    }
    let u_width = (V_HEADS * V_DIM * N) as usize;
    let at = 2 * BANK as usize;
    for t in 0..FOLDED as usize {
        host_fold(
            &mut banks[at..at + BANK as usize],
            &gates[t * GATES as usize..(t + 1) * GATES as usize],
            &keys[t * key_width..(t + 1) * key_width],
            &us[t * u_width..(t + 1) * u_width],
        );
    }

    let upload = |bytes: &[u8], len: u64| {
        let mut b = Buffer::zeroed(device, len.max(bytes.len() as u64).max(16)).expect("a buffer");
        b.write(0, bytes).expect("the bytes land");
        b
    };
    let gate_row = u64::from(GATES) * 4;
    let key_row = key_width as u64 * 2;
    let u_row = u_width as u64 * 4;
    let state_b = upload(&as_bytes(&banks_of(BANK, seed)), 0);
    let gates_b = upload(&as_bytes(&gates), u64::from(PAGE) * gate_row);
    let keys_b = upload(&keys_bits.concat(), u64::from(PAGE) * key_row);
    let u_b = upload(&as_bytes(&us), u64::from(PAGE) * u_row);
    let folds_b = upload(&ints(&[0, FOLDED as i32, 0, 0]), 0);
    // Lane 0's page table row: its first extended row's in-page token, then
    // its page.
    let pages_b = upload(&ints(&[FOLDED as i32, 0, 0]), 0);
    let slots_b = upload(&ints(&[2]), 0);
    let map_b = upload(&StateMap::whole(BANK).bytes(), 0);
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");
    let pages = Tensor::new(bind(&pages_b), 1, 3, Dtype::I32);
    let paged = |b: &Buffer, row: u64| ssm::Paged {
        slab: Tensor::new(bind(b), 1, 1, Dtype::U8),
        pages,
        page_tokens: PAGE,
        page_bytes: (u64::from(PAGE) * row) as u32,
        row_bytes: row as u32,
        page_ints: 3,
    };
    let state = Tensor::new(bind(&state_b), SLOTS * V_HEADS * V_DIM, K_DIM, Dtype::F32);
    let slots = Tensor::new(bind(&slots_b), 1, 1, Dtype::I32);
    let pool = RecurrentPool {
        state,
        slots,
        conv_state: state,
        new_conv_state: state,
        segments: Tensor::new(bind(&map_b), 1, STATE_MAP.len() as u32, Dtype::U64),
    };
    let frame = device.frame().expect("a frame");
    let sink = Sink::new(device, &frame, &pipelines, &handles);
    ssm::gated_delta_product_group_fold(
        &sink,
        ssm::GroupFolds {
            table: Tensor::new(bind(&folds_b), 2, 2, Dtype::I32),
            count: 1,
        },
        (0, 1),
        slots,
        [
            paged(&gates_b, gate_row),
            paged(&keys_b, key_row),
            paged(&u_b, u_row),
        ],
        &pool,
        (K_HEADS, V_HEADS, K_DIM, V_DIM, N),
    )
    .expect("the group fold");
    frame.commit().expect("the commit");
    let got = floats(
        &handles
            .read(state.buf, u64::from(SLOTS) * BANK * 4)
            .expect("read banks"),
    );
    agree("folded bank", &got, &banks);
}
