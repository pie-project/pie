//! The rotary kernels on the first device against an f64 host
//! reference: by halves at a span (full, partial, proportional), the rotated
//! tail (halves or interleaved, forward or back, with and without a YaRN
//! ramp), and whole-head YaRN.

use crate::gpu::{Gpu, close, noise};
use backend_gpu::kernels_slang::Tensor;
use poem_ir::Dtype;

const ROWS: usize = 3;
const HEADS: usize = 4;
const POSITIONS: [i32; ROWS] = [0, 7, 1000];

/// Turn pair `(a, b)` of every head of every row by `angle(row, k)`, `k`
/// the pair's index; `scale` multiplies cos and sin.
fn turn(
    x: &[f32],
    head_dim: usize,
    pairs: impl Fn(usize) -> (usize, usize),
    count: usize,
    angle: impl Fn(f64, usize) -> f64,
    scale: f64,
) -> Vec<f64> {
    let mut out: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
    for (r, position) in POSITIONS.iter().enumerate() {
        for h in 0..HEADS {
            let base = (r * HEADS + h) * head_dim;
            for k in 0..count {
                let (a, b) = pairs(k);
                let t = angle(f64::from(*position), k);
                let (c, s) = (t.cos() * scale, t.sin() * scale);
                let (xa, xb) = (out[base + a], out[base + b]);
                out[base + a] = xa * c - xb * s;
                out[base + b] = xa * s + xb * c;
            }
        }
    }
    out
}

/// The YaRN ramp's first and last pair, as the host states them.
fn ramp(width: f64, theta: f64, beta_fast: f64, beta_slow: f64, max_position: f64) -> (f64, f64) {
    let corr =
        |rot: f64| width * (max_position / (rot * std::f64::consts::TAU)).ln() / (2.0 * theta.ln());
    let low = corr(beta_fast).floor().max(0.0);
    (low, corr(beta_slow).ceil().min(width / 2.0 - 1.0).max(low))
}

fn ramped(f: f64, k: usize, factor: f64, low: f64, high: f64) -> f64 {
    let r = ((k as f64 - low) / if high == low { 1e-3 } else { high - low }).clamp(0.0, 1.0);
    f * ((1.0 - r) + r / factor)
}

#[test]
fn the_ropes_answer_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let pos = gpu.up_i32(&POSITIONS);
    let pt = Tensor::new(pos, ROWS as u32, 1, Dtype::I32);
    let theta = 10_000.0f32;
    let th = f64::from(theta);

    // By halves at a span: full (span = head / 2), partial (span = rotary / 2)
    // and proportional (span = head / 2 over a narrower rotary).
    for (head_dim, rotary, span) in [(64usize, 64usize, 32usize), (128, 64, 32), (128, 64, 64)] {
        let width = HEADS * head_dim;
        let n = ROWS * width;
        let t = |buf: u32| Tensor::new(buf, ROWS as u32, width as u32, Dtype::Bf16);
        let qv = noise(head_dim as u64 + span as u64, n);
        let kv = noise(head_dim as u64 + span as u64 + 1, n);
        let (_, qr) = gpu.up(&qv);
        let (_, kr) = gpu.up(&kv);
        let angle = |p: f64, k: usize| p * th.powf(-(k as f64) / span as f64);
        let pairs = |k: usize| (k, k + span);
        let wq = turn(&qr, head_dim, pairs, rotary / 2, angle, 1.0);
        let wk = turn(&kr, head_dim, pairs, rotary / 2, angle, 1.0);
        let shape = format!("head {head_dim}, rotary {rotary}, span {span}");
        let ((q, _), (k, _)) = (gpu.up(&qv), gpu.up(&kv));
        let (hd, rd, sp) = (head_dim as u32, rotary as u32, span as u32);
        match rotary == head_dim {
            true => gpu.run(|c| {
                backend_gpu::kernels_slang::elemwise::rope::full(
                    c,
                    t(q),
                    t(k),
                    pt,
                    backend_gpu::kernels_slang::ssm::RowSpan::whole(pt),
                    0,
                    hd,
                    theta,
                    false,
                )
            }),
            false => gpu.run(|c| {
                backend_gpu::kernels_slang::elemwise::rope::partial(
                    c,
                    t(q),
                    t(k),
                    pt,
                    backend_gpu::kernels_slang::ssm::RowSpan::whole(pt),
                    0,
                    rd,
                    hd,
                    theta,
                    sp,
                )
            }),
        }
        close(&gpu.down(q, n), &wq, &format!("rope q {shape}"));
        close(&gpu.down(k, n), &wk, &format!("rope k {shape}"));
        let (q, _) = gpu.up(&qv);
        gpu.run(|c| {
            backend_gpu::kernels_slang::elemwise::rope::partial_q(
                c,
                t(q),
                pt,
                backend_gpu::kernels_slang::ssm::RowSpan::whole(pt),
                0,
                rd,
                hd,
                theta,
                sp,
            )
        });

        close(&gpu.down(q, n), &wq, &format!("rope q alone {shape}"));
    }

    // The rotated tail.
    let (head_dim, rotary) = (128usize, 64usize);
    let width = HEADS * head_dim;
    let n = ROWS * width;
    let t = |buf: u32| Tensor::new(buf, ROWS as u32, width as u32, Dtype::Bf16);
    let qv = noise(77, n);
    let (_, qr) = gpu.up(&qv);
    let yarn = backend_gpu::kernels_slang::elemwise::rope::Yarn {
        factor: 4.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        original_max_position: 4096,
        truncate: true,
    };
    let (low, high) = ramp(rotary as f64, th, 32.0, 1.0, 4096.0);
    for interleaved in [false, true] {
        for inverse in [false, true] {
            for ramped_tail in [false, true] {
                let off = head_dim - rotary;
                let half = rotary / 2;
                let sign = if inverse { -1.0 } else { 1.0 };
                let angle = |p: f64, k: usize| {
                    let f = th.powf(-2.0 * k as f64 / rotary as f64);
                    let f = if ramped_tail {
                        ramped(f, k, 4.0, low, high)
                    } else {
                        f
                    };
                    sign * p * f
                };
                let want = if interleaved {
                    turn(
                        &qr,
                        head_dim,
                        |k| (off + 2 * k, off + 2 * k + 1),
                        half,
                        angle,
                        1.0,
                    )
                } else {
                    turn(
                        &qr,
                        head_dim,
                        |k| (off + k, off + k + half),
                        half,
                        angle,
                        1.0,
                    )
                };
                let shape =
                    format!("interleaved {interleaved}, inverse {inverse}, yarn {ramped_tail}");
                let (hd, rd) = (head_dim as u32, rotary as u32);
                let (q, _) = gpu.up(&qv);
                gpu.run(|c| {
                    backend_gpu::kernels_slang::elemwise::rope::partial_last(
                        c,
                        t(q),
                        pt,
                        backend_gpu::kernels_slang::ssm::RowSpan::whole(pt),
                        0,
                        rd,
                        hd,
                        theta,
                        interleaved,
                        inverse,
                        ramped_tail.then_some(yarn),
                    )
                });
                close(&gpu.down(q, n), &want, &format!("rope tail {shape}"));
            }
        }
    }

    // Whole-head YaRN.
    let head_dim = 64usize;
    let width = HEADS * head_dim;
    let n = ROWS * width;
    let t = |buf: u32| Tensor::new(buf, ROWS as u32, width as u32, Dtype::Bf16);
    let (qv, kv) = (noise(91, n), noise(92, n));
    let (_, qr) = gpu.up(&qv);
    let (_, kr) = gpu.up(&kv);
    let (low, high) = ramp(head_dim as f64, th, 32.0, 1.0, 4096.0);
    let mscale = 1.1f32;
    for interleaved in [false, true] {
        let half = head_dim / 2;
        let angle = |p: f64, k: usize| {
            p * ramped(
                th.powf(-2.0 * k as f64 / head_dim as f64),
                k,
                4.0,
                low,
                high,
            )
        };
        let pairs = |k: usize| {
            if interleaved {
                (2 * k, 2 * k + 1)
            } else {
                (k, k + half)
            }
        };
        let wq = turn(&qr, head_dim, pairs, half, angle, f64::from(mscale));
        let wk = turn(&kr, head_dim, pairs, half, angle, f64::from(mscale));
        let hd = head_dim as u32;
        let ((q, _), (k, _)) = (gpu.up(&qv), gpu.up(&kv));
        gpu.run(|c| {
            backend_gpu::kernels_slang::elemwise::rope::yarn(
                c,
                t(q),
                t(k),
                pt,
                backend_gpu::kernels_slang::ssm::RowSpan::whole(pt),
                0,
                hd,
                theta,
                poem_ir::ops::elemwise::Yarn {
                    factor: 4.0,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    original_max_position: 4096,
                    truncate: true,
                },
                mscale,
                interleaved,
            )
        });

        close(
            &gpu.down(q, n),
            &wq,
            &format!("rope yarn q interleaved {interleaved}"),
        );
        close(
            &gpu.down(k, n),
            &wk,
            &format!("rope yarn k interleaved {interleaved}"),
        );
    }
}

/// A full rotation by interleaved pairs `(2k, 2k + 1)` (Fish's), stated by
/// its theta: pair `k` turns at `theta^(-k / (head / 2))`, as the host
/// turns it, q and k alike, within the halves arm's tolerance.
#[test]
fn an_interleaved_full_rotation_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let pos = gpu.up_i32(&POSITIONS);
    let pt = Tensor::new(pos, ROWS as u32, 1, Dtype::I32);
    let theta = 10_000.0f32;
    let th = f64::from(theta);
    for head_dim in [64usize, 128] {
        let width = HEADS * head_dim;
        let n = ROWS * width;
        let t = |buf: u32| Tensor::new(buf, ROWS as u32, width as u32, Dtype::Bf16);
        let qv = noise(head_dim as u64 + 7, n);
        let kv = noise(head_dim as u64 + 8, n);
        let (_, qr) = gpu.up(&qv);
        let (_, kr) = gpu.up(&kv);
        let half = head_dim / 2;
        let angle = |p: f64, k: usize| p * th.powf(-(k as f64) / half as f64);
        let pairs = |k: usize| (2 * k, 2 * k + 1);
        let wq = turn(&qr, head_dim, pairs, half, angle, 1.0);
        let wk = turn(&kr, head_dim, pairs, half, angle, 1.0);
        let ((q, _), (k, _)) = (gpu.up(&qv), gpu.up(&kv));
        gpu.run(|c| {
            backend_gpu::kernels_slang::elemwise::rope::full(
                c,
                t(q),
                t(k),
                pt,
                backend_gpu::kernels_slang::ssm::RowSpan::whole(pt),
                0,
                head_dim as u32,
                theta,
                true,
            )
        });
        close(
            &gpu.down(q, n),
            &wq,
            &format!("interleaved rope q, head {head_dim}"),
        );
        close(
            &gpu.down(k, n),
            &wk,
            &format!("interleaved rope k, head {head_dim}"),
        );
    }
}

#[test]
fn a_rotation_at_stated_frequencies_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let pos = gpu.up_i32(&POSITIONS);
    let pt = Tensor::new(pos, ROWS as u32, 1, Dtype::I32);
    let mscale = 1.25f32;
    // By halves over a whole head, by halves over a narrower rotary, and
    // interleaved; the last also as a window past the fire's first row.
    for (head_dim, pairs, span, interleaved) in [
        (64usize, 32usize, 32usize, false),
        (128, 32, 32, false),
        (64, 32, 0, true),
    ] {
        let width = HEADS * head_dim;
        let n = ROWS * width;
        let t = |buf: u32| Tensor::new(buf, ROWS as u32, width as u32, Dtype::Bf16);
        let inv_freq: Vec<f32> = (0..pairs)
            .map(|i| {
                10_000f32.powf(-(i as f32) / pairs as f32) / if i > pairs / 2 { 8.0 } else { 1.0 }
            })
            .collect();
        let qv = noise(head_dim as u64 + pairs as u64, n);
        let (_, qr) = gpu.up(&qv);
        let angle = |p: f64, k: usize| p * f64::from(inv_freq[k]);
        let pair = |k: usize| {
            if interleaved {
                (2 * k, 2 * k + 1)
            } else {
                (k, k + span)
            }
        };
        let want = turn(&qr, head_dim, pair, pairs, angle, f64::from(mscale));
        let shape =
            format!("head {head_dim}, {pairs} pairs, span {span}, interleaved {interleaved}");
        let (q, _) = gpu.up(&qv);
        gpu.run(|c| {
            backend_gpu::kernels_slang::elemwise::rope::table(
                c,
                t(q),
                pt,
                backend_gpu::kernels_slang::ssm::RowSpan::whole(pt),
                0,
                head_dim as u32,
                span as u32,
                interleaved,
                None,
                &inv_freq,
                mscale,
            )
        });
        close(&gpu.down(q, n), &want, &format!("rope table {shape}"));
        if interleaved {
            // Rows 1.. alone: row 0 stays as it was.
            let (q, _) = gpu.up(&qv);
            gpu.run(|c| {
                backend_gpu::kernels_slang::elemwise::rope::table(
                    c,
                    t(q),
                    pt,
                    backend_gpu::kernels_slang::ssm::RowSpan { row0: 1, rows: 2 },
                    1,
                    head_dim as u32,
                    0,
                    true,
                    None,
                    &inv_freq,
                    mscale,
                )
            });
            let mut want = want.clone();
            for (w, x) in want[..width].iter_mut().zip(&qr[..width]) {
                *w = f64::from(*x);
            }
            close(
                &gpu.down(q, n),
                &want,
                &format!("rope table {shape}, rows 1.."),
            );
        }
    }
}

/// The tiled form in place: three axes of 20 channels of a 64-wide head,
/// channel `k` of an axis turning with its neighbour `k ^ 1` at the angle of
/// `k mod 10`, the four channels past them untouched.
#[test]
fn a_tiled_rope_turns_each_channel_at_its_own_angle() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let (head, block) = (64usize, 20usize);
    let width = HEADS * head;
    let n = ROWS * width;
    let at: Vec<f32> = (0..ROWS * 3).map(|at| (at * 7 % 16) as f32).collect();
    let positions = gpu.up_f32(&at);
    let pt = Tensor::new(positions, ROWS as u32, 3, Dtype::F32);
    let (x, xr) = gpu.up(&noise(91, n));
    let xt = Tensor::new(x, ROWS as u32, width as u32, Dtype::Bf16);
    gpu.run(|c| {
        backend_gpu::kernels_slang::elemwise::rope::axes(
            c,
            xt,
            pt,
            backend_gpu::kernels_slang::ssm::RowSpan::whole(xt),
            0,
            [20, 20, 20, 0],
            [1.0e4; 4],
            backend_gpu::kernels_slang::elemwise::rope::RopeForm::InterleavedTiled,
            60,
            head as u32,
        )
    });
    let xr: Vec<f64> = xr.iter().map(|v| f64::from(*v)).collect();
    let want: Vec<f64> = (0..n)
        .map(|i| {
            let (row, c) = (i / width, i % head);
            let (axis, k) = (c / block, c % block);
            if axis == 3 {
                return xr[i];
            }
            let freq = 1.0e4f64.powf(-2.0 * (k % (block / 2)) as f64 / block as f64);
            let (sin, cos) = (f64::from(at[row * 3 + axis]) * freq).sin_cos();
            let other = if k % 2 == 0 { -xr[i + 1] } else { xr[i - 1] };
            xr[i] * cos + other * sin
        })
        .collect();
    close(&gpu.down(x, n), &want, "tiled rope");
}

/// A still's (or a clip's) grid turning a head by blocks: three sections of
/// 13 pairs over the first 78 of its 80 columns, each a ladder of its own, a
/// pair half the turned columns apart, the last two columns untouched; and
/// two of unlike sizes.
#[test]
fn a_blocked_rope_turns_each_section_at_its_own_ladder() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const HEAD: usize = 80;
    const THETA: f64 = 1.0e4;
    let width = HEADS * HEAD;
    let at: Vec<i32> = (0..ROWS * 3).map(|at| (at * 7 % 46) as i32).collect();
    let positions = gpu.up_i32(&at);
    let pt = Tensor::new(positions, ROWS as u32, 3, Dtype::I32);
    for sections in [[13u32, 13, 13], [0, 12, 28]] {
        let turned = 2 * sections.iter().sum::<u32>() as usize;
        let planes = [101, 102].map(|seed| gpu.up(&noise(seed, ROWS * width)));
        let [q, k] = [&planes[0], &planes[1]]
            .map(|(plane, _)| Tensor::new(*plane, ROWS as u32, width as u32, Dtype::Bf16));
        gpu.run(|c| {
            backend_gpu::kernels_slang::elemwise::rope::mrope_blocked(
                c,
                q,
                k,
                pt,
                backend_gpu::kernels_slang::ssm::RowSpan::whole(q),
                backend_gpu::kernels_slang::ssm::RowSpan::whole(pt),
                sections,
                turned as u32,
                HEAD as u32,
                THETA as f32,
            )
        });
        for (plane, held) in planes {
            let mut want: Vec<f64> = held.iter().map(|v| f64::from(*v)).collect();
            for (n, head) in want.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
                let row = n / HEADS;
                let mut pair = 0;
                for (axis, &s) in sections.iter().enumerate() {
                    for j in 0..s {
                        let freq = THETA.powf(-f64::from(j) / f64::from(s));
                        let (sin, cos) = (f64::from(at[3 * row + axis]) * freq).sin_cos();
                        let (a, b) = (head[pair], head[pair + turned / 2]);
                        head[pair] = a * cos - b * sin;
                        head[pair + turned / 2] = b * cos + a * sin;
                        pair += 1;
                    }
                }
            }
            close(&gpu.down(plane, ROWS * width), &want, "blocked rope");
        }
    }
}
