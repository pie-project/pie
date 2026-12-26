#![cfg(target_vendor = "apple")]

//! KDA over a buffering fire's extended rows against a host reference: a
//! lane's carried rows re-stepped ahead of its own, each lane committing a
//! prefix, the own rows' keys and corrected values landed; and a beam
//! group's fold of those rows read through a page table.

use crate::common::bf16_nearest;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::ssm;
use backend_metal::kernels_metal::tensor::RecurrentPool;
use backend_metal::kernels_metal::{StateMap, Tensor};
use poem_ir::Dtype;

const HEADS: usize = 2;
const D: usize = 128;
const WIDE: usize = HEADS * D;
const BANK: usize = WIDE * D;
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

fn agree(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 2e-4 * w.abs().max(0.2),
            "{what} {at}: {g}, the host's {w}"
        );
    }
}

/// The per-head log rates, the decay bias and the gate's floor.
struct Decay {
    a_log: Vec<f32>,
    bias: Vec<f32>,
    floor: f32,
}

/// Steps `bank` by one row of `[q | k | v]`, `f` and `b`; the row's output
/// and its corrected values.
fn step(bank: &mut [f32], qkv: &[f32], f: &[f32], b: &[f32], decay: &Decay) -> [Vec<f32>; 2] {
    let (mut out, mut us) = (Vec::new(), Vec::new());
    for h in 0..HEADS {
        let head = |plane: usize| &qkv[plane * WIDE + h * D..plane * WIDE + (h + 1) * D];
        let normed = |v: &[f32], scale: f32| -> Vec<f32> {
            let sum: f32 = v.iter().map(|x| x * x).sum();
            v.iter().map(|x| x * scale / (sum + EPS).sqrt()).collect()
        };
        let q = normed(head(0), 1.0 / (D as f32).sqrt());
        let k = normed(head(1), 1.0);
        let beta = 1.0 / (1.0 + (-b[h]).exp());
        let gates = gates(h, f, decay);
        for vi in 0..D {
            let row = &mut bank[(h * D + vi) * D..(h * D + vi + 1) * D];
            for (cell, g) in row.iter_mut().zip(&gates) {
                *cell *= g;
            }
            let held: f32 = row.iter().zip(&k).map(|(s, k)| s * k).sum();
            let u = (head(2)[vi] - held) * beta;
            for (cell, k) in row.iter_mut().zip(&k) {
                *cell += k * u;
            }
            out.push(row.iter().zip(&q).map(|(s, q)| s * q).sum());
            us.push(u);
        }
    }
    [out, us]
}

/// Head `h`'s decay a key channel.
fn gates(h: usize, f: &[f32], decay: &Decay) -> Vec<f32> {
    let alpha = decay.a_log[h].exp();
    (0..D)
        .map(|i| {
            let z = f[h * D + i] + decay.bias[h * D + i];
            if decay.floor == 0.0 {
                (-alpha * (1.0 + z.exp()).ln()).exp()
            } else {
                (decay.floor / (1.0 + (-alpha * z).exp())).exp()
            }
        })
        .collect()
}

#[test]
fn kda_replays_its_buffered_rows() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    replays(&device, -5.0);
    replays(&device, 0.0);
}

fn replays(device: &Context, floor: f32) {
    // Own rows a lane, carried rows ahead, commit, bank.
    let lanes = [(2usize, 2usize, 3i32, 1usize), (3, 0, 1, 0)];
    let (ext, own) = (7, 5);
    let (qkv_b, qkv) = bf16(ext * 3 * WIDE, 1);
    let (f_b, f) = bf16(ext * WIDE, 2);
    let (b_b, b) = bf16(ext * HEADS, 3);
    let decay = Decay {
        a_log: (0..HEADS).map(|h| unit(h, 4)).collect(),
        bias: (0..WIDE).map(|i| unit(i, 5) - 2.0).collect(),
        floor,
    };
    let mut banks: Vec<f32> = (0..SLOTS * BANK).map(|i| 0.3 * unit(i, 6)).collect();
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
    let state = bind(&bytes(&banks), SLOTS * WIDE, D, Dtype::F32);
    let pool = RecurrentPool {
        state,
        slots,
        conv_state: state,
        new_conv_state: state,
        segments: bind(
            &StateMap::whole(BANK as u64).bytes(),
            1,
            StateMap::HEAD + 1,
            Dtype::U64,
        ),
    };
    let dt_bias = bind(&bytes(&decay.bias), HEADS, D, Dtype::F32);
    let a_log = bind(&bytes(&decay.a_log), HEADS, 1, Dtype::F32);
    let replay = bind(&ints(&[2, 0]), 2, 1, Dtype::I32);
    let y = bind(&vec![0; ext * WIDE * 4], ext, WIDE, Dtype::F32);
    let keys = bind(&vec![0; own * WIDE * 2], own, WIDE, Dtype::Bf16);
    let u = bind(&vec![0; own * WIDE * 4], own, WIDE, Dtype::F32);
    let frame = device.frame().expect("a frame");
    let sink = Sink::new(device, &frame, &pipelines, &handles);
    ssm::kda_committed(
        &sink,
        bind(&qkv_b, ext, 3 * WIDE, Dtype::Bf16),
        bind(&ints(&[0, 2, 5]), 3, 1, Dtype::I32),
        &ssm::Committed {
            replay,
            commit: bind(&ints(&[3, 1]), 2, 1, Dtype::I32),
            slots,
            lane0: 0,
            ext_replay: replay,
        },
        bind(&f_b, ext, WIDE, Dtype::Bf16),
        bind(&b_b, ext, HEADS, Dtype::Bf16),
        dt_bias,
        a_log,
        &pool,
        bind(&vec![0; 2 * BANK * 4], 2, BANK, Dtype::F32),
        HEADS as u32,
        D as u32,
        EPS,
        floor,
        y,
        ssm::ProductPlanes { keys, u },
    )
    .expect("the committed scan");
    frame.commit().expect("the commit");

    let row = |v: &[f32], at: usize, n: usize| v[at * n..(at + 1) * n].to_vec();
    let (mut want_y, mut want_keys, mut want_u) = (Vec::new(), Vec::new(), Vec::new());
    let mut at = 0;
    for &(rows, carried, keep, slot) in &lanes {
        let mut walk = row(&banks, slot, BANK);
        for t in 0..rows + carried {
            let mixed = row(&qkv, at, 3 * WIDE);
            let (f, b) = (row(&f, at, WIDE), row(&b, at, HEADS));
            let [out, us] = step(&mut walk, &mixed, &f, &b, &decay);
            want_y.extend(out);
            if t >= carried {
                want_keys.extend_from_slice(&mixed[WIDE..2 * WIDE]);
                want_u.extend(us);
            }
            if t as i32 + 1 == keep {
                banks[slot * BANK..(slot + 1) * BANK].copy_from_slice(&walk);
            }
            at += 1;
        }
    }
    let floats = |t: Tensor| -> Vec<f32> {
        handles
            .read(t.buf, u64::from(t.rows * t.width) * 4)
            .expect("a read")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    agree("output", &floats(y), &want_y);
    agree("committed bank", &floats(state), &banks);
    agree("own corrected values", &floats(u), &want_u);
    let keys_b = handles
        .read(keys.buf, (own * WIDE * 2) as u64)
        .expect("a read");
    let raw: Vec<u8> = want_keys.iter().flat_map(|k| bf16_nearest(*k)).collect();
    assert_eq!(keys_b, raw, "the own rows' raw keys");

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
    let frame = device.frame().expect("a frame");
    let sink = Sink::new(device, &frame, &pipelines, &handles);
    ssm::kda_group_fold(
        &sink,
        ssm::GroupFolds {
            table: bind(&ints(&[0, 3, 0, 0]), 2, 2, Dtype::I32),
            count: 1,
        },
        (0, 1),
        bind(&ints(&[2]), 1, 1, Dtype::I32),
        [
            paged(bind(&f_b[4 * WIDE * 2..], 3, WIDE, Dtype::Bf16), WIDE * 2),
            paged(bind(&raw[2 * WIDE * 2..], 3, WIDE, Dtype::Bf16), WIDE * 2),
            paged(
                bind(&bytes(&want_u[2 * WIDE..]), 3, WIDE, Dtype::F32),
                WIDE * 4,
            ),
        ],
        dt_bias,
        a_log,
        &pool,
        (HEADS as u32, D as u32),
        EPS,
        floor,
    )
    .expect("the group fold");
    frame.commit().expect("the commit");
    for t in 0..3 {
        let (keys, us) = (row(&want_keys, 2 + t, WIDE), row(&want_u, 2 + t, WIDE));
        let f = row(&f, 4 + t, WIDE);
        for h in 0..HEADS {
            let k = &keys[h * D..(h + 1) * D];
            let norm = (k.iter().map(|k| k * k).sum::<f32>() + EPS).sqrt();
            let gates = gates(h, &f, &decay);
            for vi in h * D..(h + 1) * D {
                for i in 0..D {
                    let cell = &mut banks[2 * BANK + vi * D + i];
                    *cell = *cell * gates[i] + k[i] / norm * us[vi];
                }
            }
        }
    }
    agree("folded bank", &floats(state), &banks);
}
