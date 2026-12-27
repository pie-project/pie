#![cfg(target_vendor = "apple")]

//! The chunked gated-delta prompt scan (`ssm/gdn_chunk.metal`) agrees with
//! the sequential one an Apple10 profile runs (the staged scan): the bank
//! each request leaves and every row's output, under the rms floor the
//! dispatched scans are held to against the direct kernels
//! (`the_gated_delta_scans_agree`). The chunked form sums in another order,
//! so bits are not the claim. The rows stress the chunk's triangular solve
//! `(I + A)^-1`: seeded rows; a run of one repeated row (keys exactly
//! parallel) at beta 1; keys nearly parallel; beta 1 with no decay; a decay
//! that underflows within a chunk. The requests are ragged (one row, a part
//! chunk, several chunks and a part), over the 4B's and 0.8B's head shapes
//! and three value heads a key head.

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::ssm;
use backend_metal::kernels_metal::tensor::{RaggedTensor, RecurrentPool};
use backend_metal::kernels_metal::{StateMap, Tensor, Tuning};
use poem_ir::Dtype;

const DIM: u32 = 128;
/// Requests' rows: one row, a part chunk, several chunks and a part.
const REQUESTS: [u32; 3] = [1, 45, 100];
/// `the_gated_delta_scans_agree`'s floor.
const FLOOR: f64 = 1e-5;

fn unit(at: u64) -> f32 {
    let mut x = at.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678_9ABC_DEF0;
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    ((x >> 32) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn bf16(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn rms(want: &[f32], got: &[f32]) -> f64 {
    assert_eq!(want.len(), got.len());
    let (mut diff, mut norm) = (0.0f64, 0.0f64);
    for (a, b) in want.iter().zip(got) {
        let d = f64::from(a - b);
        diff += d * d;
        norm += f64::from(*a) * f64::from(*a);
    }
    (diff / norm.max(1e-30)).sqrt()
}

#[derive(Clone, Copy, Debug)]
enum Rows {
    Seeded,
    RepeatedRun,
    NearParallelKeys,
    BetaOneNoDecay,
    UnderflowingDecay,
    StrongVaryingDecay,
}

/// Row `t`'s `[q | k | v]` and its `[g | beta]`.
fn row(rows: Rows, t: u32, kh: u32, vh: u32) -> (Vec<f32>, Vec<f32>) {
    let width = 2 * kh * DIM + vh * DIM;
    let keys = (kh * DIM) as usize;
    // The repeated run copies row 5 over rows 5..70.
    let at = match rows {
        Rows::RepeatedRun if (5..70).contains(&t) => 5,
        _ => t,
    };
    let mut x: Vec<f32> = (0..width)
        .map(|c| unit(u64::from(at) * u64::from(width) + u64::from(c)))
        .collect();
    if let Rows::NearParallelKeys = rows {
        for (c, k) in x[keys..2 * keys].iter_mut().enumerate() {
            *k = unit(0xBEEF ^ c as u64) + 0.01 * *k;
        }
    }
    let gate = |h: u32| -0.02 - 0.38 * (unit(u64::from(at * vh + h) ^ 0xA5A5) * 0.5 + 0.5);
    let beta = |h: u32| 0.3 + 0.6 * (unit(u64::from(at * vh + h) ^ 0x5A5A) * 0.5 + 0.5);
    let (g, b): (Vec<f32>, Vec<f32>) = match rows {
        Rows::Seeded | Rows::NearParallelKeys => {
            ((0..vh).map(gate).collect(), (0..vh).map(beta).collect())
        }
        Rows::RepeatedRun => ((0..vh).map(gate).collect(), vec![1.0; vh as usize]),
        Rows::BetaOneNoDecay => (vec![0.0; vh as usize], vec![1.0; vh as usize]),
        Rows::UnderflowingDecay => (vec![-30.0; vh as usize], (0..vh).map(beta).collect()),
        Rows::StrongVaryingDecay => {
            // Slightly differing strong decays make the final update dominate
            // the bank and expose a rounded prefix at a padded row.
            const DECAYS: [f32; 20] = [
                -75.04582, -75.048096, -75.04721, -75.04744, -75.04653, -75.04733, -75.048035,
                -75.0487, -75.04812, -75.04852, -75.047264, -75.04371, -75.04721, -75.04582,
                -75.048096, -75.04721, -75.04733, -75.04852, -75.04752, -75.04717,
            ];
            (
                vec![DECAYS[t as usize % DECAYS.len()]; vh as usize],
                (0..vh).map(beta).collect(),
            )
        }
    };
    (x, [g, b].concat())
}

struct Gpu {
    device: Context,
    handles: Handles,
    pipelines: Pipelines,
}

impl Gpu {
    fn upload(&self, bytes: &[u8]) -> Buffer {
        let mut b = Buffer::zeroed(&self.device, bytes.len().max(4) as u64).expect("a buffer");
        b.write(0, bytes).expect("the write");
        b
    }

    fn bind(&self, b: &Buffer) -> u32 {
        self.handles.bind(b, 0, b.bytes()).expect("a handle")
    }

    fn ints(&self, v: &[i32], dtype: Dtype) -> (Buffer, Tensor) {
        let b = self.upload(&v.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>());
        let t = Tensor::new(self.bind(&b), v.len() as u32, 1, dtype);
        (b, t)
    }
}

/// The bank each request leaves and the rows' output, from one prompt fire
/// of `requests` on `tuning`; and the kernel files it fired.
fn scan(
    gpu: &Gpu,
    tuning: &Tuning,
    rows: Rows,
    kh: u32,
    vh: u32,
    requests: &[u32],
) -> (Vec<f32>, Vec<f32>, Vec<&'static str>) {
    let total: u32 = requests.iter().sum();
    let width = 2 * kh * DIM + vh * DIM;
    let bank = u64::from(vh * DIM * DIM);
    let lanes = requests.len() as u32;
    let (mut qkv, mut gates) = (Vec::new(), Vec::new());
    for t in 0..total {
        let (x, g) = row(rows, t, kh, vh);
        qkv.extend(x.into_iter().flat_map(bf16));
        gates.extend(g.into_iter().flat_map(f32::to_le_bytes));
    }
    let qkv_b = gpu.upload(&qkv);
    let gates_b = gpu.upload(&gates);
    let state: Vec<u8> = (0..bank * u64::from(lanes))
        .flat_map(|at| (0.1 * unit(at ^ 0xC3C3)).to_le_bytes())
        .collect();
    let state_b = gpu.upload(&state);
    let y_b = gpu.upload(&vec![0u8; (total * vh * DIM * 4) as usize]);
    let mut map_b = Buffer::zeroed(&gpu.device, (StateMap::HEAD as u64 + 1) * 8).expect("map");
    map_b
        .write(0, &StateMap::whole(bank).bytes())
        .expect("write map");
    let mut bounds = vec![0i32];
    for &r in requests {
        bounds.push(bounds.last().unwrap() + r as i32);
    }
    let (_indptr_b, indptr) = gpu.ints(&bounds, Dtype::I32);
    // Each request's rows carry its own slot.
    let slots: Vec<i32> = requests
        .iter()
        .enumerate()
        .flat_map(|(lane, &r)| std::iter::repeat_n(lane as i32, r as usize))
        .collect();
    let (_slots_b, slots) = gpu.ints(&slots, Dtype::U32);
    let state_t = Tensor::new(gpu.bind(&state_b), lanes * vh * DIM, DIM, Dtype::F32);
    let pool = RecurrentPool {
        state: state_t,
        slots,
        conv_state: state_t,
        new_conv_state: state_t,
        segments: Tensor::new(gpu.bind(&map_b), 1, StateMap::HEAD as u32 + 1, Dtype::U64),
    };
    let qkv_t = Tensor::new(gpu.bind(&qkv_b), total, width, Dtype::Bf16);
    let y_t = Tensor::new(gpu.bind(&y_b), total, vh * DIM, Dtype::F32);
    let gates_t = Tensor::new(gpu.bind(&gates_b), total, 2 * vh, Dtype::F32);
    let _ = backend_metal::encode::record_fired(true);
    let frame = gpu.device.frame().expect("a frame");
    {
        let sink = Sink::new(&gpu.device, &frame, &gpu.pipelines, &gpu.handles);
        ssm::gated_delta_chunked(
            &sink,
            tuning,
            RaggedTensor {
                data: qkv_t,
                indptr,
            },
            qkv_t,
            gates_t,
            &pool,
            kh,
            vh,
            DIM,
            DIM,
            y_t,
        )
        .expect("the scan");
    }
    frame.commit().expect("the commit");
    let fired = backend_metal::encode::record_fired(false);
    let read = |b: &Buffer, bytes: u64| {
        floats(
            &gpu.handles
                .read(gpu.handles.bind(b, 0, bytes).expect("a handle"), bytes)
                .expect("a read"),
        )
    };
    (
        read(&state_b, bank * u64::from(lanes) * 4),
        read(&y_b, u64::from(total * vh * DIM) * 4),
        fired,
    )
}

#[test]
fn the_chunked_gated_delta_scan_agrees() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let gpu = Gpu {
        device,
        handles: Handles::new(),
        pipelines: Pipelines::new(),
    };
    let sequential = backend_metal::chip::tuning("[kernel]\ngdn.scan = \"staged\"", false);
    let chunked = backend_metal::chip::tuning(
        "[kernel]\ngdn.scan = \"staged\"\ngdn.prompt = \"chunked\"",
        false,
    );
    for (kh, vh) in [(16, 32), (16, 16), (16, 48)] {
        for rows in [
            Rows::Seeded,
            Rows::RepeatedRun,
            Rows::NearParallelKeys,
            Rows::BetaOneNoDecay,
            Rows::UnderflowingDecay,
        ] {
            let (want_bank, want_y, want_fired) = scan(&gpu, &sequential, rows, kh, vh, &REQUESTS);
            let (bank, y, fired) = scan(&gpu, &chunked, rows, kh, vh, &REQUESTS);
            assert!(
                !want_fired.contains(&"ssm/gdn_chunk.metal"),
                "{want_fired:?}"
            );
            assert_eq!(
                fired,
                ["ssm/gdn_chunk.metal"],
                "{kh}/{vh} {rows:?}: the chunked scan ran"
            );
            assert!(
                y.iter().chain(&bank).all(|v| v.is_finite()),
                "{kh}/{vh} {rows:?}: finite"
            );
            let (bank_rms, y_rms) = (rms(&want_bank, &bank), rms(&want_y, &y));
            eprintln!("{kh}/{vh} {rows:?}: bank {bank_rms:.2e} rms, output {y_rms:.2e}");
            assert!(
                bank_rms <= FLOOR && y_rms <= FLOOR,
                "{kh}/{vh} {rows:?}: the chunked scan parts from the sequential one by \
                 {bank_rms:.2e} rms in the bank and {y_rms:.2e} in the output"
            );
        }
    }
}

#[test]
fn a_partial_chunk_ends_at_its_last_real_row() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let gpu = Gpu {
        device,
        handles: Handles::new(),
        pipelines: Pipelines::new(),
    };
    let sequential = backend_metal::chip::tuning("[kernel]\ngdn.scan = \"staged\"", false);
    let chunked = backend_metal::chip::tuning(
        "[kernel]\ngdn.scan = \"staged\"\ngdn.prompt = \"chunked\"",
        false,
    );
    for length in [32, 20] {
        let rows = Rows::StrongVaryingDecay;
        let (want_bank, want_y, _) = scan(&gpu, &sequential, rows, 16, 32, &[length]);
        let (bank, y, fired) = scan(&gpu, &chunked, rows, 16, 32, &[length]);
        assert_eq!(fired, ["ssm/gdn_chunk.metal"]);
        let (bank_rms, y_rms) = (rms(&want_bank, &bank), rms(&want_y, &y));
        eprintln!("{length} rows: bank {bank_rms:.2e} rms, output {y_rms:.2e}");
        assert!(bank_rms <= FLOOR && y_rms <= FLOOR, "{length} rows");
    }
}
