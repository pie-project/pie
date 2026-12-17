#![cfg(target_vendor = "apple")]
#![allow(dead_code)]

//! A PTQ1_0 (ternary, `g128_t3_f16_n`) bank answers the host-decoded weights in
//! every kernel form its dispatch routes to: the matrix-vector kernel (one
//! vector, and 2, 4 and 8 vectors sharing each decoded block, with ragged
//! tails), the split-contraction tensor-op tile for a batch of decode rows
//! (16- and 32-row tiles), the whole-contraction tile for a prompt (32-
//! and 64-row tiles, a row tail, bank rows ending inside a column tile), the
//! register-fed prompt tile (whole 64-row column tiles, a row tail) — and
//! the routed dispatch (`qmm::matmul`) with and without tensor ops. The
//! bank's blocks are real fixture blocks with their qs/qh bytes scrambled, so
//! every byte value is met; the reference is the host decoder's weights times
//! the bf16 activation in f64.
//!
//! `PTQ1_0_BENCH=1` instead times each form at Ternary-Bonsai 27B's projection
//! shapes (the GPU time a launch, the bank bytes a second, the TFLOP/s).

use crate::common::{bf16, noise};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::linear::qmm;
use backend_metal::kernels_metal::linear::qmv::ptq1_0::{Kernel, fire_kernel};
use backend_metal::kernels_metal::{Bank, Tensor, Tuning};
use checkpoint::codec::ptq1_0::decode_block;
use poem_ir::Dtype;

include!("../../../checkpoint/src/codec/ptq1_0_fixture.rs");

const BLOCK_BYTES: usize = 28;
const BLOCK: usize = 128;

fn bf16_at(bytes: &[u8], i: usize) -> f32 {
    let b = &bytes[i * 2..i * 2 + 2];
    f32::from_bits((u32::from(b[1]) << 24) | (u32::from(b[0]) << 16))
}

/// `n` rows of `k / 128` blocks: fixture blocks (their scales) with scrambled
/// trit bytes.
fn bank_bytes(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let blocks = n * (k / BLOCK);
    let mut out = Vec::with_capacity(blocks * BLOCK_BYTES);
    for b in 0..blocks {
        let mut block = FORK_BLOCKS[b % FORK_BLOCKS.len()].bytes;
        for (i, byte) in block[..26].iter_mut().enumerate() {
            *byte = noise(seed ^ ((b * 26 + i) as u64).wrapping_mul(0x9E37));
        }
        out.extend_from_slice(&block);
    }
    out
}

fn activation(m: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut x = vec![0u8; m * k * 2];
    for (at, pair) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let v = 0.05 * (f32::from(noise(seed.wrapping_add(at as u64)) % 64) - 32.0);
        pair.copy_from_slice(&bf16(v));
    }
    x
}

/// A projection's `(rows, columns, contraction)`.
type Shape = (usize, usize, usize);

struct Device {
    ctx: Context,
    handles: Handles,
    pipelines: Pipelines,
}

/// How a projection is fired: through the dispatch, or one kernel form.
#[derive(Clone, Copy, Debug)]
enum Way<'a> {
    Routed(&'a Tuning),
    Form(Kernel),
}

/// Fire `act[m, k] x W[n, k]^T` `times` times over one frame; returns `y` and
/// the frame's GPU seconds.
fn project(
    dev: &Device,
    way: Way<'_>,
    codes: &[u8],
    x: &[u8],
    (m, n, k): (usize, usize, usize),
    times: usize,
) -> (Vec<u8>, f64) {
    let mut codes_b = Buffer::zeroed(&dev.ctx, codes.len() as u64).expect("codes");
    codes_b.write(0, codes).expect("write codes");
    let mut x_b = Buffer::zeroed(&dev.ctx, x.len() as u64).expect("x");
    x_b.write(0, x).expect("write x");
    let y_b = Buffer::zeroed(&dev.ctx, (m * n * 2) as u64).expect("y");
    let bind = |b: &Buffer| dev.handles.bind(b, 0, b.bytes()).expect("a handle");
    let (hc, hx, hy) = (bind(&codes_b), bind(&x_b), bind(&y_b));
    let (m32, n32, k32) = (m as u32, n as u32, k as u32);
    let bank = Bank {
        codes: Tensor::new(hc, n32, k32, Dtype::Ptq1_0),
        scales: Tensor::new(hc, n32, 1, Dtype::Bf16),
        biases: None,
        group: 128,
        bits: 2,
        mpp_codes: None,
        gains: None,
        ld: k32,
    };
    let act = Tensor::new(hx, m32, k32, Dtype::Bf16);
    let y = Tensor::new(hy, m32, n32, Dtype::Bf16);
    let none = |_: u32, _: u32| None;
    let frame = dev.ctx.frame().expect("a frame");
    let sink = Sink::new(&dev.ctx, &frame, &dev.pipelines, &dev.handles);
    for _ in 0..times {
        match way {
            Way::Routed(tuning) => qmm::matmul(
                &sink,
                tuning,
                act,
                bank,
                y,
                qmm::Scratch {
                    precast: &none,
                    partials: &none,
                    table: None,
                },
                m32,
            ),
            Way::Form(kernel) => {
                fire_kernel(&sink, kernel, "ptq1_0.form", act, bank, y, m32, n32, k32)
            }
        }
        .expect("the launch");
    }
    let seconds = frame.commit_timed().expect("commit");
    (
        dev.handles.read(hy, (m * n * 2) as u64).expect("read y"),
        seconds,
    )
}

fn check(dev: &Device, way: Way<'_>, (m, n, k): (usize, usize, usize), seed: u64) {
    let codes = bank_bytes(n, k, seed);
    let x = activation(m, k, seed);
    let row_bytes = (k / BLOCK) * BLOCK_BYTES;
    let mut weights = vec![0.0f64; n * k];
    for r in 0..n {
        for c in 0..k / BLOCK {
            let at = r * row_bytes + c * BLOCK_BYTES;
            for (i, v) in decode_block(&codes[at..at + BLOCK_BYTES])
                .iter()
                .enumerate()
            {
                weights[r * k + c * BLOCK + i] = f64::from(*v);
            }
        }
    }
    let (y, _) = project(dev, way, &codes, &x, (m, n, k), 1);
    let mut worst = 0.0f64;
    for v in 0..m {
        for r in 0..n {
            let want: f64 = (0..k)
                .map(|i| weights[r * k + i] * f64::from(bf16_at(&x, v * k + i)))
                .sum();
            let got = f64::from(bf16_at(&y, v * n + r));
            let scale = want.abs().max(got.abs()).max(1.0);
            worst = worst.max((want - got).abs() / scale);
        }
    }
    // A bf16 store rounds at 2^-8 = 3.9e-3; the tiles multiply half weights
    // (exact) by bf16 activations into f32, so 8e-3 holds every form.
    assert!(
        worst <= 8e-3,
        "{way:?}: {m} rows x {n} columns over {k} drifts {worst:.2e} from the host decoder"
    );
}

#[test]
fn a_ternary_bank_serves_every_row_count_every_case() {
    let _device = crate::device_alone();
    let Ok(ctx) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let dev = Device {
        ctx,
        handles: Handles::new(),
        pipelines: Pipelines::new(),
    };
    if std::env::var_os("PTQ1_0_BENCH").is_some() {
        return bench(&dev);
    }
    let forms: [(Kernel, &[Shape]); 9] = [
        (Kernel::Qmv { vecs: 1 }, &[(1, 200, 1024), (3, 64, 5120)]),
        (Kernel::Qmv { vecs: 2 }, &[(2, 72, 1024), (3, 64, 512)]),
        (Kernel::Qmv { vecs: 4 }, &[(3, 72, 1024), (9, 64, 512)]),
        (Kernel::Qmv { vecs: 8 }, &[(8, 64, 1024), (9, 72, 512)]),
        (
            Kernel::Split { m: 16 },
            &[(3, 200, 1024), (16, 64, 640), (20, 32, 512)],
        ),
        (Kernel::Split { m: 32 }, &[(17, 96, 1024), (32, 64, 5120)]),
        (Kernel::Tile { m: 32 }, &[(9, 200, 1024), (40, 192, 512)]),
        (Kernel::Tile { m: 64 }, &[(100, 200, 640), (64, 64, 5120)]),
        (
            Kernel::Nax,
            &[
                (100, 192, 640),
                (64, 64, 5120),
                (128, 192, 1024),
                (3, 64, 256),
            ],
        ),
    ];
    let mut seed = 7;
    for (kernel, shapes) in forms {
        for &shape in shapes {
            seed += 1;
            check(&dev, Way::Form(kernel), shape, seed);
        }
    }
    let plain = backend_metal::chip::tuning("", false);
    let tensor_ops = backend_metal::chip::tuning("", false).with_family(10);
    for tuning in [&plain, &tensor_ops] {
        // 136 bank rows are not whole 64-row tiles: the prompt takes the
        // whole-contraction tile; 128 take the register-fed one.
        for n in [136usize, 128] {
            for m in [1usize, 2, 5, 24, 70] {
                seed += 1;
                check(&dev, Way::Routed(tuning), (m, n, 1024), seed);
            }
        }
    }
}

fn bench(dev: &Device) {
    let rows: Vec<usize> = std::env::var("PTQ1_0_BENCH_ROWS").map_or_else(
        |_| vec![1, 2, 4, 8, 16, 32, 64, 512],
        |v| {
            v.split(',')
                .map(|r| r.parse().expect("a row count"))
                .collect()
        },
    );
    for &(n, k) in &[
        (17408, 5120),
        (5120, 17408),
        (10240, 5120),
        (5120, 6144),
        (248320, 5120),
    ] {
        let codes = bank_bytes(n, k, 1);
        for &m in &rows {
            if n == 248320 && m > 8 {
                continue;
            }
            let x = activation(m, k, 3);
            let mut forms = vec![];
            if m <= 8 {
                forms.push(Kernel::Qmv {
                    vecs: match m {
                        1 => 1,
                        2 => 2,
                        3 | 4 => 4,
                        _ => 8,
                    },
                });
            }
            if (2..=64).contains(&m) {
                forms.push(Kernel::Split { m: 16 });
                forms.push(Kernel::Split { m: 32 });
            }
            if m >= 8 {
                forms.push(Kernel::Tile { m: 32 });
                forms.push(Kernel::Tile { m: 64 });
                forms.push(Kernel::Nax);
            }
            for kernel in forms {
                let times = if m >= 64 { 4 } else { 20 };
                project(dev, Way::Form(kernel), &codes, &x, (m, n, k), times);
                let (_, seconds) = project(dev, Way::Form(kernel), &codes, &x, (m, n, k), times);
                let each = seconds / times as f64;
                println!(
                    "ptq1_0 m={m:4} n={n:6} k={k:5} {:28}: {:8.1} us  {:6.1} GB/s  {:7.2} TFLOP/s",
                    kernel.entry(),
                    each * 1e6,
                    codes.len() as f64 / each / 1e9,
                    2.0 * (m * n * k) as f64 / each / 1e12,
                );
            }
        }
    }
}
