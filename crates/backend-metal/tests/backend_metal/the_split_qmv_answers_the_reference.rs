#![cfg(target_vendor = "apple")]

//! Pins the affine split vector kernel (`affine_qmv_split`, the decode
//! matrix-vector product whose contraction a threadgroup's simdgroups share)
//! to an f64 reference over the dequantized weights, at every split it may
//! launch, both pack widths, every bit width and group size, and outputs and
//! contractions that are no multiple of its 4-row stripe or its block: a
//! stripe past the last row and a block past the contraction's end must
//! neither land nor be summed. The plain vector kernel (`affine_qmv_fast`)
//! answers the same shapes beside it, so a split that drifted from it shows.

use crate::common::{bf16, noise};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::encode::{Arg, Encode, Fire, Grid};
use backend_metal::kernels_metal::linear::qmv;
use poem_ir::Dtype;

fn as_seen(v: f32) -> f64 {
    f64::from(f32::from_bits(v.to_bits() & 0xFFFF_0000))
}

fn to_f32(p: [u8; 2]) -> f64 {
    f64::from(f32::from_bits(
        (u32::from(p[1]) << 24) | (u32::from(p[0]) << 16),
    ))
}

/// One row's codes LSB-first, `bits` bits each: the affine banks' layout.
fn pack_row(qrow: &[u8], bits: usize, out: &mut [u8]) {
    for (i, &q) in qrow.iter().enumerate() {
        let at = i * bits;
        out[at / 8] |= q << (at % 8);
    }
}

/// A bank of `n` rows over `k` (row stride `k`), its activation of `vecs`
/// rows, and the f64 truth with its |term| mass.
struct Case {
    codes: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
    act: Vec<u8>,
    truth: Vec<f64>,
    mass: Vec<f64>,
}

fn case(vecs: usize, n: usize, k: usize, bits: usize, gs: usize, seed: u64) -> Case {
    let groups = k / gs;
    let row_bytes = k * bits / 8;
    let mut codes = vec![0u8; n * row_bytes];
    let mut q = vec![0u8; n * k];
    for (i, c) in q.iter_mut().enumerate() {
        *c = (u16::from(noise(i as u64 ^ seed)) % (1u16 << bits)) as u8;
    }
    for r in 0..n {
        pack_row(
            &q[r * k..(r + 1) * k],
            bits,
            &mut codes[r * row_bytes..(r + 1) * row_bytes],
        );
    }
    let (mut scales, mut biases) = (Vec::new(), Vec::new());
    let (mut s_seen, mut b_seen) = (Vec::new(), Vec::new());
    for i in 0..n * groups {
        let s = 0.01 + 0.001 * f32::from(noise(i as u64 ^ 0xAA ^ seed) % 8);
        let b = -0.05 + 0.01 * f32::from(noise(i as u64 ^ 0x55 ^ seed) % 8);
        scales.extend(bf16(s));
        biases.extend(bf16(b));
        s_seen.push(as_seen(s));
        b_seen.push(as_seen(b));
    }
    let mut act = Vec::new();
    let mut a_seen = Vec::new();
    for i in 0..vecs * k {
        let v = 0.02 * (f32::from(noise(i as u64 ^ 0x77 ^ seed) % 16) - 8.0);
        act.extend(bf16(v));
        a_seen.push(as_seen(v));
    }
    let mut truth = vec![0.0; vecs * n];
    let mut mass = vec![0.0; vecs * n];
    for r in 0..n {
        for c in 0..k {
            let g = r * groups + c / gs;
            let w = s_seen[g] * f64::from(q[r * k + c]) + b_seen[g];
            for v in 0..vecs {
                let t = a_seen[v * k + c] * w;
                truth[v * n + r] += t;
                mass[v * n + r] += t.abs();
            }
        }
    }
    Case {
        codes,
        scales,
        biases,
        act,
        truth,
        mass,
    }
}

struct Bound {
    handles: Handles,
    _buffers: Vec<Buffer>,
    ids: [u32; 5],
}

fn bind(device: &Context, c: &Case, vecs: usize, n: usize) -> Bound {
    let handles = Handles::new();
    let mut buffers = Vec::new();
    let mut ids = [0u32; 5];
    let out_len = (vecs * n * 2) as u64;
    for (i, bytes) in [&c.codes, &c.scales, &c.biases, &c.act].iter().enumerate() {
        let mut b = Buffer::zeroed(device, bytes.len() as u64).expect("a buffer");
        b.write(0, bytes).expect("write");
        ids[i] = handles.bind(&b, 0, b.bytes()).expect("a handle");
        buffers.push(b);
    }
    let out = Buffer::zeroed(device, out_len).expect("out");
    ids[4] = handles.bind(&out, 0, out.bytes()).expect("a handle");
    buffers.push(out);
    Bound {
        handles,
        _buffers: buffers,
        ids,
    }
}

/// `split`: `None` fires `affine_qmv_fast`, `Some(s)` the split kernel over `s`.
fn fire(
    sink: &Sink<'_>,
    b: &Bound,
    (vecs, n, k): (u32, u32, u32),
    (bits, gs): (i32, i32),
    split: Option<u32>,
) {
    let [hc, hs, hb, ha, ho] = b.ids;
    let groups = k / gs.unsigned_abs();
    let (ki, ni) = (k as i32, n as i32);
    let mut args = vec![
        Tensor::new(hc, n, k, Dtype::U4g64).arg(),
        Tensor::new(hs, n, groups, Dtype::Bf16).arg(),
        Tensor::new(hb, n, groups, Dtype::Bf16).arg(),
        Tensor::new(ha, vecs, k, Dtype::Bf16).arg(),
        Tensor::new(ho, vecs, n, Dtype::Bf16).arg_mut(),
        ki.arg(),
        ni.arg(),
    ];
    if let Some(split) = split {
        args.push(ki.arg());
        let point = qmv::qmv_split_point("t", gs, bits).expect("point");
        let grid = qmv::qmv_split_grid("t", vecs, n, split).expect("grid");
        sink.fire(Fire::at("linear/qmv.metal", point.entry).apply(grid), &args)
            .expect("qmv_split");
    } else {
        for _ in 7..12 {
            args.push(sink.absent().expect("absent"));
        }
        args.push(ki.arg());
        let point = qmv::qmv_point("t", "fast", gs, bits).expect("point");
        let grid = qmv::qmv_grid("t", vecs as i32, ni).expect("grid");
        sink.fire(
            Fire::at("linear/qmv.metal", point.entry).apply(Grid::of(grid, [32, 2, 1])),
            &args,
        )
        .expect("qmv_fast");
    }
}

#[test]
fn the_split_qmv_answers_the_reference() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let pipelines = Pipelines::new();
    const BF16_ULP: f64 = 1.0 / 256.0;
    const ACCUM: f64 = 1.0 / 512.0;
    let mut failures = Vec::new();
    let mut checked = 0usize;
    for bits in [2usize, 4, 8] {
        for gs in [32usize, 64, 128] {
            for (n, k) in [
                (1, gs),
                (7, 3 * gs),
                (250, 33 * gs),
                (256, 4096),
                (13, 8192),
            ] {
                let vecs = 3;
                let c = case(vecs, n, k, bits, gs, (bits * 1000 + gs + n * 7 + k) as u64);
                let b = bind(&device, &c, vecs, n);
                let forms = [None, Some(1), Some(2), Some(3), Some(5), Some(8)]
                    .into_iter()
                    .chain([Some(qmv::QMV_SPLIT_MAX)]);
                for form in forms {
                    for v in [1usize, vecs] {
                        b.handles
                            .write(b.ids[4], &vec![0xFFu8; vecs * n * 2])
                            .expect("poison");
                        let frame = device.frame().expect("a frame");
                        let sink = Sink::new(&device, &frame, &pipelines, &b.handles);
                        fire(
                            &sink,
                            &b,
                            (v as u32, n as u32, k as u32),
                            (bits as i32, gs as i32),
                            form,
                        );
                        frame.commit().expect("commit");
                        let got = b
                            .handles
                            .read(b.ids[4], (vecs * n * 2) as u64)
                            .expect("read");
                        let got = got.as_chunks::<2>().0;
                        for i in 0..vecs * n {
                            let have = to_f32(got[i]);
                            if i >= v * n {
                                // Past the vectors launched: untouched poison.
                                if got[i] != [0xFF, 0xFF] && failures.len() < 16 {
                                    failures.push(format!(
                                        "b{bits} g{gs} n{n} k{k} {form:?} v{v}: wrote past at {i}"
                                    ));
                                }
                                continue;
                            }
                            let want = c.truth[i];
                            let err = (want - have).abs();
                            let allowed = BF16_ULP * want.abs().max(have.abs()) + ACCUM * c.mass[i];
                            checked += 1;
                            let outside_tolerance =
                                err.partial_cmp(&allowed).is_none_or(|order| order.is_gt());
                            if outside_tolerance && failures.len() < 16 {
                                failures.push(format!(
                                    "b{bits} g{gs} n{n} k{k} {form:?} v{v} at {i}: want {want:.6} \
                                     got {have:.6}"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "the split vector kernel misses the reference ({checked} checked):\n  {}",
        failures.join("\n  ")
    );
}

/// Times the plain and split vector kernels over decode shapes:
/// `cargo test --release -p backend-metal --test backend_metal -- --ignored qmv_split_timings --nocapture`.
#[test]
#[ignore = "a timing, not a check"]
fn qmv_split_timings() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
    let pipelines = Pipelines::new();
    let cores = std::env::var("QMV_CORES")
        .ok()
        .and_then(|c| c.parse().ok())
        .unwrap_or(40);
    let shapes: &[(usize, usize)] = &[
        (256, 8192),
        (8192, 256),
        (1024, 2048),
        (2048, 4096),
        (12288, 2048),
        (2048, 1024),
        (4096, 4096),
        (248_320, 2048),
        (512, 2048),
        (64, 2048),
    ];
    let reps = 200u32;
    for bits in [4usize, 8, 2] {
        for &(n, k) in shapes {
            let gs = 64;
            if bits == 8 && n > 20_000 {
                continue;
            }
            let c = Case {
                codes: vec![0x5A; n * k * bits / 8],
                scales: vec![0x3C; n * k / gs * 2],
                biases: vec![0x3C; n * k / gs * 2],
                act: vec![0x3C; k * 2],
                truth: Vec::new(),
                mass: Vec::new(),
            };
            let b = bind(&device, &c, 1, n);
            let bytes = (n * k * bits / 8 + n * k / gs * 4) as f64;
            let time = |form: Option<u32>| -> f64 {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let frame = device.frame().expect("a frame");
                    let sink = Sink::new(&device, &frame, &pipelines, &b.handles);
                    for _ in 0..reps {
                        fire(
                            &sink,
                            &b,
                            (1, n as u32, k as u32),
                            (bits as i32, gs as i32),
                            form,
                        );
                    }
                    best = best.min(frame.commit_timed().expect("commit") / f64::from(reps));
                }
                best * 1e6
            };
            let fast = time(None);
            let mut line = format!(
                "b{bits} n{n:>6} k{k:>5}: fast {fast:6.2}us ({:4.0} GB/s)",
                bytes / fast / 1e3
            );
            for split in [1u32, 2, 4, 8] {
                let us = time(Some(split));
                line += &format!(" | s{split} {us:6.2}");
            }
            let pick = qmv::qmv_split(1, n as u32, k as u32, bits as u32, cores);
            line += &format!(" | pick {pick:?}");
            if pick.is_some() {
                let us = time(pick);
                line += &format!(" {us:6.2}us ({:4.0} GB/s)", bytes / us / 1e3);
            }
            eprintln!("{line}");
        }
    }
}
