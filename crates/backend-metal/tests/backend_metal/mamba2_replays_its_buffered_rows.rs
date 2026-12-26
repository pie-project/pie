#![cfg(target_vendor = "apple")]

//! Mamba-2 over a buffering fire's extended rows against a host reference: a
//! lane's carried rows re-stepped ahead of its own, each lane committing a
//! prefix and one landing a snapshot, the own rows' `x | B` landed; and a
//! beam group's fold of those rows read through a page table.

use crate::common::bf16_nearest;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::ssm;
use backend_metal::kernels_metal::tensor::RecurrentPool;
use backend_metal::kernels_metal::{StateMap, Tensor};
use poem_ir::Dtype;

const HEADS: usize = 4;
const GROUPS: usize = 2;
const N: usize = 128;
const SLOTS: usize = 3;
const EPS: f32 = 1e-5;

fn unit(at: usize, seed: u64) -> f32 {
    let mut x = (at as u64 ^ (seed << 40)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    ((x >> 32) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
}

/// `n` bf16 values, their bytes and what they hold.
fn bf16(n: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let bits: Vec<[u8; 2]> = (0..n).map(|i| bf16_nearest(unit(i, seed))).collect();
    (
        bits.concat(),
        bits.iter()
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect(),
    )
}

/// Within `far` of the host's: an output rounds to bf16 before its norm and
/// after, a bank is f32.
fn agree(what: &str, far: f32, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= far * w.abs().max(0.2),
            "{what} {at}: {g}, the host's {w}"
        );
    }
}

/// Steps `bank` by one row and returns the row's output before its norm.
fn step(
    bank: &mut [f32],
    xbc: &[f32],
    dt: &[f32],
    a_log: &[f32],
    bias: &[f32],
    p: usize,
) -> Vec<f32> {
    let inner = HEADS * p;
    let mut out = Vec::new();
    for h in 0..HEADS {
        let g = h / (HEADS / GROUPS);
        let dt = (1.0 + (dt[h] + bias[h]).exp()).ln();
        let decay = (-a_log[h].exp() * dt).exp();
        for i in 0..p {
            let x = xbc[h * p + i];
            let mut acc = 0.0;
            for n in 0..N {
                let s = &mut bank[(h * p + i) * N + n];
                *s = *s * decay + dt * x * xbc[inner + g * N + n];
                acc += *s
                    * xbc
                        .get(inner + (GROUPS + g) * N + n)
                        .copied()
                        .unwrap_or(0.0);
            }
            out.push(acc);
        }
    }
    out
}

#[test]
fn mamba2_replays_its_buffered_rows() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    replays(&device, 64);
    replays(&device, 80);
}

fn replays(device: &Context, p: usize) {
    // Own rows a lane, carried rows ahead, commit, bank.
    let lanes = [(2usize, 2usize, 3i32, 1usize), (3, 0, 1, 0)];
    let ext: usize = lanes.iter().map(|l| l.0 + l.1).sum();
    let own: usize = lanes.iter().map(|l| l.0).sum();
    let (inner, bank) = (HEADS * p, HEADS * p * N);
    let (width, kept) = (inner + 2 * GROUPS * N, inner + GROUPS * N);
    let (xbc_b, xbc) = bf16(ext * width, 1);
    let (dt_b, dt) = bf16(ext * HEADS, 2);
    let (z_b, z) = bf16(own * inner, 3);
    let head = |seed| (0..HEADS).map(|h| unit(h, seed)).collect::<Vec<f32>>();
    let (a_log, bias, skip) = (head(4), head(5), head(6));
    let mut banks: Vec<f32> = (0..SLOTS * bank).map(|i| 0.3 * unit(i, 7)).collect();
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let ints = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();

    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let held = std::cell::RefCell::new(Vec::new());
    let bind = |bytes: &[u8], rows: usize, width: usize, dtype: Dtype| {
        let mut b = Buffer::zeroed(device, bytes.len().max(16) as u64).expect("a buffer");
        b.write(0, bytes).expect("the bytes land");
        let handle = handles.bind(&b, 0, b.bytes()).expect("a handle");
        held.borrow_mut().push(b);
        Tensor::new(handle, rows as u32, width as u32, dtype)
    };
    let slots = bind(&ints(&[1, 0]), 2, 1, Dtype::I32);
    let state = bind(&bytes(&banks), SLOTS * inner, N, Dtype::F32);
    let pool = RecurrentPool {
        state,
        slots,
        conv_state: state,
        new_conv_state: state,
        segments: bind(
            &StateMap::whole(bank as u64).bytes(),
            1,
            StateMap::HEAD + 1,
            Dtype::U64,
        ),
    };
    let ones: Vec<u8> = (0..inner).flat_map(|_| bf16_nearest(1.0)).collect();
    let m = ssm::Mamba2 {
        a_log: bind(&bytes(&a_log), HEADS, 1, Dtype::F32),
        dt_bias: bind(&bytes(&bias), HEADS, 1, Dtype::F32),
        d: bind(&bytes(&skip), HEADS, 1, Dtype::F32),
        norm: bind(&ones, 1, inner, Dtype::Bf16),
        eps: EPS,
        heads: HEADS as u32,
        groups: GROUPS as u32,
    };
    let replay = bind(&ints(&[2, 0]), 2, 1, Dtype::I32);
    let y = bind(&vec![0; own * inner * 2], own, inner, Dtype::Bf16);
    let xb = bind(&vec![0; own * kept * 2], own, kept, Dtype::Bf16);
    let dt_t = bind(&dt_b, ext, HEADS, Dtype::Bf16);
    // Lane 1 lands its state after 2 rows in bank 2.
    let snaps = bind(
        &ints(&[0, 0, 0, 0, -1, -1, -1, -1, 2, 0, 0, 0, 2, -1, -1, -1]),
        16,
        1,
        Dtype::I32,
    );
    let frame = device.frame().expect("a frame");
    let sink = Sink::new(device, &frame, &pipelines, &handles);
    ssm::mamba2_committed(
        &sink,
        bind(&xbc_b, ext, width, Dtype::Bf16),
        bind(&ints(&[0, 2, 5]), 3, 1, Dtype::I32),
        &ssm::Committed {
            replay,
            commit: bind(&ints(&[3, 1]), 2, 1, Dtype::I32),
            slots,
            lane0: 0,
            ext_replay: replay,
        },
        dt_t,
        bind(&z_b, own, inner, Dtype::Bf16),
        m,
        &pool,
        N as u32,
        y,
        xb,
        Some(ssm::Snapshots {
            table: snaps,
            lane0: 0,
        }),
    )
    .expect("the committed walk");
    frame.commit().expect("the commit");

    let row = |v: &[f32], at: usize, n: usize| v[at * n..(at + 1) * n].to_vec();
    let (mut want_y, mut want_xb) = (Vec::new(), Vec::new());
    let (mut at, mut mine) = (0, 0);
    for (lane, &(rows, carried, keep, slot)) in lanes.iter().enumerate() {
        let mut walk = row(&banks, slot, bank);
        for t in 0..rows + carried {
            let x = row(&xbc, at, width);
            let out = step(&mut walk, &x, &row(&dt, at, HEADS), &a_log, &bias, p);
            if t >= carried {
                let gated: Vec<f32> = (0..inner)
                    .map(|i| {
                        let zv = z[mine * inner + i];
                        (out[i] + skip[i / p] * x[i]) * zv / (1.0 + (-zv).exp())
                    })
                    .collect();
                for group in gated.chunks(inner / GROUPS) {
                    let mean = group.iter().map(|v| v * v).sum::<f32>() / group.len() as f32;
                    want_y.extend(group.iter().map(|v| v / (mean + EPS).sqrt()));
                }
                want_xb.extend_from_slice(&x[..kept]);
                mine += 1;
            }
            if lane == 1 && t == 1 {
                banks[2 * bank..].copy_from_slice(&walk);
            }
            if t as i32 + 1 == keep {
                banks[slot * bank..(slot + 1) * bank].copy_from_slice(&walk);
            }
            at += 1;
        }
    }
    let halves = |t: Tensor| -> Vec<f32> {
        handles
            .read(t.buf, u64::from(t.rows * t.width) * 2)
            .expect("a read")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect()
    };
    let read_banks = || -> Vec<f32> {
        handles
            .read(state.buf, (SLOTS * bank * 4) as u64)
            .expect("a read")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    agree("own output", 0.009, &halves(y), &want_y);
    agree("committed bank", 1e-4, &read_banks(), &banks);
    assert_eq!(halves(xb), want_xb, "the own rows' convolved `x | B`");

    // A beam group folds lane 1's three rows into bank 2, buffered in page 0,
    // its page table row starting past them.
    let paged = |slab: Tensor, row: usize| ssm::Paged {
        slab,
        pages: bind(&ints(&[3, 0]), 1, 2, Dtype::I32),
        page_tokens: 4,
        page_bytes: 4 * row as u32,
        row_bytes: row as u32,
        page_ints: 2,
    };
    let kept_rows: Vec<u8> = want_xb[2 * kept..]
        .iter()
        .flat_map(|v| bf16_nearest(*v))
        .collect();
    let folded = bind(&ints(&[2]), 1, 1, Dtype::I32);
    let frame = device.frame().expect("a frame");
    let sink = Sink::new(device, &frame, &pipelines, &handles);
    ssm::mamba2_group_fold(
        &sink,
        ssm::GroupFolds {
            table: bind(&ints(&[0, 3, 0, 0]), 2, 2, Dtype::I32),
            count: 1,
        },
        (0, 1),
        folded,
        [
            paged(bind(&kept_rows, 3, kept, Dtype::Bf16), kept * 2),
            paged(
                bind(&dt_b[4 * HEADS * 2..], 3, HEADS, Dtype::Bf16),
                HEADS * 2,
            ),
        ],
        m,
        &pool,
        p as u32,
    )
    .expect("the group fold");
    frame.commit().expect("the commit");
    for t in 0..3 {
        step(
            &mut banks[2 * bank..],
            &row(&want_xb, 2 + t, kept),
            &row(&dt, 4 + t, HEADS),
            &a_log,
            &bias,
            p,
        );
    }
    agree("folded bank", 1e-4, &read_banks(), &banks);
}
