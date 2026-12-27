//! The causal conv1d on the first device, against an f64 host
//! reference: the decode step, the chunked walk (an empty request among
//! them) and the committed window (replayed rows, a partial commit, a lane
//! with no slot), at dilations 1 and 2. Both the SiLU'd rows and the rolled
//! history are compared; at dilation 1 each lands a short
//! conv too, its input added back and alone. And the decode step over a lane's
//! buffered rows answers the walk over those rows and its own.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::ssm::{CARRY_HEADER, Carry, CarryPlane, RowSpan, StatePool};
use poem_ir::{ConvOut, Dtype};

use crate::gpu::{CSR_AT, Gpu, Out, bf16, close, csr_at, landed, lane_cuts, noise, row_cuts};

const C: usize = 6;
const W: usize = 4;
const SLOTS: usize = 3;

fn silu(z: f64) -> f64 {
    z / (1.0 + (-z).exp())
}

/// Rows `xs` convolved over the history `past` (`hist` rows of `C`), each
/// landed by `out`: the outputs, and the history as of row `keep` (unchanged
/// when `keep == 0`).
fn walk(
    past: &[f64],
    xs: &[f64],
    w: &[f64],
    dil: usize,
    keep: usize,
    out: ConvOut,
) -> (Vec<f64>, Vec<f64>) {
    let hist = (W - 1) * dil + 1;
    let span = xs.len() / C;
    let tap = |src: isize, c: usize| {
        if src < 0 {
            past[(hist as isize + src) as usize * C + c]
        } else {
            xs[src as usize * C + c]
        }
    };
    let mut y = vec![0.0; span * C];
    for t in 0..span {
        for c in 0..C {
            let acc: f64 = (0..W)
                .map(|k| tap(t as isize - ((W - 1 - k) * dil) as isize, c) * w[c * W + k])
                .sum();
            y[t * C + c] = match out {
                ConvOut::Silu => silu(acc),
                ConvOut::Residual => acc + xs[t * C + c],
                ConvOut::Plain => acc,
            };
        }
    }
    let mut kept = past.to_vec();
    if keep > 0 {
        for s in 0..hist {
            for c in 0..C {
                kept[s * C + c] = tap(keep as isize - hist as isize + s as isize, c);
            }
        }
    }
    (y, kept)
}

#[test]
fn the_conv1d_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |buf: u32, r: usize, w: usize, d: Dtype| Tensor::new(buf, r as u32, w as u32, d);
    let (wb, wr) = gpu.up(&noise(1, C * W));
    let wr: Vec<f64> = wr.iter().map(|v| f64::from(*v)).collect();
    let wt = t(wb, C, W, Dtype::Bf16);
    for dil in [1usize, 2] {
        let hist = (W - 1) * dil + 1;
        let slab = hist * C;
        let bank0: Vec<f32> = noise(2 + dil as u64, SLOTS * slab);
        let bank64: Vec<f64> = bank0.iter().map(|v| f64::from(*v)).collect();
        let pool = |bank: u32, slots: u32, rows: usize| {
            backend_gpu::kernels_slang::ssm::StatePool::bank(
                t(bank, SLOTS, slab, Dtype::F32),
                t(slots, rows, 1, Dtype::U32),
            )
        };
        let bank0 = &bank0;
        let fresh = |rows: usize| {
            move |g: &mut Gpu| -> Vec<Out> {
                vec![
                    (g.zeros(rows * C), rows * C, false),
                    (g.up_f32(bank0), SLOTS * slab, true),
                ]
            }
        };

        let outs: &[ConvOut] = if dil == 1 {
            &[ConvOut::Silu, ConvOut::Residual, ConvOut::Plain]
        } else {
            &[ConvOut::Silu]
        };
        for &out in outs {
            // The decode step: two rows on slots 2 and 0.
            let slot_of = [2u32, 0];
            let (xb, xr) = gpu.up(&noise(10 + dil as u64, 2 * C));
            let xr: Vec<f64> = xr.iter().map(|v| f64::from(*v)).collect();
            let sb = gpu.up_u32(&slot_of);
            let mut want_y = vec![0.0; 2 * C];
            let mut want_s = bank64.clone();
            for (r, &s) in slot_of.iter().enumerate() {
                let s = s as usize;
                let (y, kept) = walk(
                    &bank64[s * slab..][..slab],
                    &xr[r * C..][..C],
                    &wr,
                    dil,
                    1,
                    out,
                );
                want_y[r * C..][..C].copy_from_slice(&y);
                want_s[s * slab..][..slab].copy_from_slice(&kept);
            }
            let x = t(xb, 2, C, Dtype::Bf16);
            for spans in row_cuts(2) {
                landed(
                    &mut gpu,
                    &format!(
                        "conv1d step {out:?}, dilation {dil}, {} window(s)",
                        spans.len()
                    ),
                    &fresh(2),
                    &[want_y.clone(), want_s.clone()],
                    &|g, o| {
                        g.run(|c| {
                            for &span in &spans {
                                backend_gpu::kernels_slang::ssm::conv1d::conv1d(
                                    c,
                                    x,
                                    wt,
                                    None,
                                    &pool(o[1].0, sb, 2),
                                    W as u32,
                                    dil as u32,
                                    out,
                                    t(o[0].0, 2, C, Dtype::Bf16),
                                    span,
                                )?;
                            }
                            Ok(())
                        })
                    },
                );
            }

            // The chunked walk: requests of 3, 0 and 4 rows on slots 1 and 2.
            let indptr = [0i32, 3, 3, 7];
            let rows = 7;
            let slot_rows = [1u32, 1, 1, 2, 2, 2, 2];
            let (xb, xr) = gpu.up(&noise(20 + dil as u64, rows * C));
            let xr: Vec<f64> = xr.iter().map(|v| f64::from(*v)).collect();
            let sb = gpu.up_u32(&slot_rows);
            let mut want_y = vec![0.0; rows * C];
            let mut want_s = bank64.clone();
            for r in 0..3 {
                let (b, e) = (indptr[r] as usize, indptr[r + 1] as usize);
                if e == b {
                    continue;
                }
                let s = slot_rows[b] as usize;
                let (y, kept) = walk(
                    &bank64[s * slab..][..slab],
                    &xr[b * C..e * C],
                    &wr,
                    dil,
                    e - b,
                    out,
                );
                want_y[b * C..e * C].copy_from_slice(&y);
                want_s[s * slab..][..slab].copy_from_slice(&kept);
            }
            let x = t(xb, rows, C, Dtype::Bf16);
            for at in CSR_AT {
                for cuts in lane_cuts(&indptr) {
                    let windows: Vec<_> = cuts
                        .iter()
                        .map(|(row0, csr)| (*row0, csr_at(&mut gpu, csr, at)))
                        .collect();
                    landed(
                        &mut gpu,
                        &format!(
                            "conv1d chunked {out:?}, dilation {dil}, csr at {at}, {} window(s)",
                            windows.len()
                        ),
                        &fresh(rows),
                        &[want_y.clone(), want_s.clone()],
                        &|g, o| {
                            g.run(|c| {
                                for &(row0, csr) in &windows {
                                    backend_gpu::kernels_slang::ssm::conv1d::conv1d_chunked(
                                        c,
                                        x,
                                        csr,
                                        wt,
                                        None,
                                        &pool(o[1].0, sb, rows),
                                        W as u32,
                                        dil as u32,
                                        out,
                                        t(o[0].0, rows, C, Dtype::Bf16),
                                        row0,
                                    )?;
                                }
                                Ok(())
                            })
                        },
                    );
                }
            }

            // The committed window, lanes 1..4: 2 own rows after 1 replayed, kept
            // as of row 2 on slot 2; 1 after 2, kept whole on slot 0; 2 after 0
            // with no slot.
            let lane0 = 1usize;
            let indptr = [0i32, 2, 3, 5];
            let replay = [7i32, 1, 2, 0];
            let commit = [7i32, 2, 3, 2];
            let slots = [7i32, 2, 0, -1];
            let rows = 2 + 1 + 1 + 2 + 2;
            let (xb, xr) = gpu.up(&noise(30 + dil as u64, rows * C));
            let xr: Vec<f64> = xr.iter().map(|v| f64::from(*v)).collect();
            let (rb, cb, sb) = (gpu.up_i32(&replay), gpu.up_i32(&commit), gpu.up_i32(&slots));
            let mut want_y = vec![0.0; rows * C];
            let mut want_s = bank64.clone();
            let mut begin = indptr[0] as usize;
            for r in 0..3 {
                let lane = lane0 + r;
                let span = (indptr[r + 1] - indptr[r] + replay[lane]) as usize;
                if slots[lane] >= 0 {
                    let s = slots[lane] as usize;
                    let keep = (commit[lane] as usize).min(span);
                    let (y, kept) = walk(
                        &bank64[s * slab..][..slab],
                        &xr[begin * C..(begin + span) * C],
                        &wr,
                        dil,
                        keep,
                        out,
                    );
                    want_y[begin * C..(begin + span) * C].copy_from_slice(&y);
                    want_s[s * slab..][..slab].copy_from_slice(&kept);
                }
                begin += span;
            }
            let i32s = |buf: u32, n: usize| t(buf, n, 1, Dtype::I32);
            let committed = backend_gpu::kernels_slang::ssm::Committed {
                replay: i32s(rb, 4),
                commit: i32s(cb, 4),
                slots: i32s(sb, 4),
                lane0: lane0 as u32,
            };
            let x = t(xb, rows, C, Dtype::Bf16);
            for at in CSR_AT {
                let csr = csr_at(&mut gpu, &indptr, at);
                landed(
                    &mut gpu,
                    &format!("conv1d committed {out:?}, dilation {dil}, csr at {at}"),
                    &fresh(rows),
                    &[want_y.clone(), want_s.clone()],
                    &|g, o| {
                        g.run(|c| {
                            backend_gpu::kernels_slang::ssm::conv1d::conv1d_committed(
                                c,
                                x,
                                csr,
                                &committed,
                                wt,
                                &pool(o[1].0, sb, 4),
                                W as u32,
                                dil as u32,
                                out,
                                t(o[0].0, rows, C, Dtype::Bf16),
                            )
                        })
                    },
                );
            }
        }
    }
}

/// A short conv whose rows bring taps of their own, a prompt's rows and then
/// a step's, lands each row under the weight's taps and the row's.
#[test]
fn a_row_s_own_taps_are_added_to_the_weight_s() {
    use backend_gpu::kernels_slang::ssm::conv1d;
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |buf: u32, r: usize, w: usize, d: Dtype| Tensor::new(buf, r as u32, w as u32, d);
    let (rows, groups, slab) = (5usize, 3usize, W * C);
    let f64s = |v: Vec<f32>| v.iter().map(|v| f64::from(*v)).collect::<Vec<f64>>();
    let (wb, wr) = gpu.up(&noise(41, C * W));
    let (xb, xr) = gpu.up(&noise(42, rows * C));
    let (kb, kr) = gpu.up(&noise(43, rows * groups * W));
    let (wr, xr, kr) = (f64s(wr), f64s(xr), f64s(kr));
    let want: Vec<f64> = (0..rows * C)
        .map(|at| {
            let (row, c) = (at / C, at % C);
            let taps = (0..W).filter_map(|k| {
                let src = (row + k + 1).checked_sub(W)?;
                let own = kr[(row * groups + c / (C / groups)) * W + k];
                Some(xr[src * C + c] * (wr[c * W + k] + own))
            });
            xr[at] + taps.sum::<f64>()
        })
        .collect();
    let (y, bank) = (gpu.zeros(rows * C), gpu.up_f32(&vec![0.0; slab]));
    let pool = StatePool::bank(
        t(bank, 1, slab, Dtype::F32),
        t(gpu.up_u32(&vec![0; rows]), rows, 1, Dtype::U32),
    );
    let csr = csr_at(&mut gpu, &[0, rows as i32 - 1], 0);
    let bf = |buf: u32, w: usize| t(buf, rows, w, Dtype::Bf16);
    let (x, own) = (bf(xb, C), Some(bf(kb, groups * W)));
    let (weight, out) = (t(wb, C, W, Dtype::Bf16), ConvOut::Residual);
    let (taps, row0) = (W as u32, rows as u32 - 1);
    gpu.run(|c| conv1d::conv1d_chunked(c, x, csr, weight, own, &pool, taps, 1, out, bf(y, C), 0));
    let step = RowSpan { row0, rows: 1 };
    gpu.run(|c| conv1d::conv1d(c, x, weight, own, &pool, taps, 1, out, bf(y, C), step));
    let got = gpu.down(y, rows * C);
    for (at, (got, want)) in got.iter().zip(&want).enumerate() {
        let off = (f64::from(*got) - want).abs();
        assert!(
            off <= 0.01 * want.abs().max(1.0),
            "value {at}: {got}, not {want}"
        );
    }
}

#[test]
fn a_carried_step_answers_the_walk_of_its_buffered_rows() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |buf: u32, r: usize, w: usize, d: Dtype| Tensor::new(buf, r as u32, w as u32, d);
    let (wb, wr) = gpu.up(&noise(1, C * W));
    let wr: Vec<f64> = wr.iter().map(|v| f64::from(*v)).collect();
    // Five buffered rows, then the lane's own.
    const N: usize = 5;
    let (_, rows) = gpu.up(&noise(40, (N + 1) * C));
    let rows64: Vec<f64> = rows.iter().map(|v| f64::from(*v)).collect();
    let (xb, _) = gpu.up(&rows[N * C..]);
    let slots = t(gpu.up_i32(&[0]), 1, 1, Dtype::I32);
    for (dil, out) in [
        (1usize, ConvOut::Silu),
        (1, ConvOut::Residual),
        (1, ConvOut::Plain),
        (2, ConvOut::Silu),
    ] {
        // The history, then the two pages the lane's six tokens lie in, a
        // token of the plane `C / 2` words.
        let slab = ((W - 1) * dil + 1) * C;
        let (page, token) = (4usize, C / 2);
        let history = noise(50 + dil as u64, slab);
        let mut words: Vec<u32> = history.iter().map(|v| v.to_bits()).collect();
        words.resize(3 * slab, 0);
        for (at, pair) in rows[..N * C].chunks(2).enumerate() {
            let (tok, word) = (at / token, at % token);
            words[(1 + tok / page) * slab + (tok % page) * token + word] =
                u32::from(bf16(pair[0])) | u32::from(bf16(pair[1])) << 16;
        }
        let past: Vec<f64> = history.iter().map(|v| f64::from(*v)).collect();
        for commit in [0usize, 3, N + 1] {
            let (want_y, want_s) = walk(&past, &rows64, &wr, dil, commit, out);
            let head = CARRY_HEADER as i32;
            let mut table = vec![N as i32, N as i32, head, head + N as i32, commit as i32];
            table.extend(0..N as i32);
            table.extend([1, 2]);
            let bank = gpu.up_u32(&words);
            let y = gpu.zeros(C);
            let carry = Carry {
                table: t(gpu.up_i32(&table), table.len(), 1, Dtype::I32),
                slots,
                lane0: 0,
                page_tokens: page as u32,
                stride_words: slab as u32,
            };
            gpu.run(|c| {
                backend_gpu::kernels_slang::ssm::conv1d::conv1d_carried(
                    c,
                    t(xb, 1, C, Dtype::Bf16),
                    t(wb, C, W, Dtype::Bf16),
                    &StatePool::bank(t(bank, 3, slab, Dtype::F32), slots),
                    &carry,
                    CarryPlane {
                        at: 0,
                        row: token as u32,
                    },
                    W as u32,
                    dil as u32,
                    out,
                    t(y, 1, C, Dtype::Bf16),
                    RowSpan { row0: 0, rows: 1 },
                )
            });
            let what = format!("conv1d carried {out:?}, dilation {dil}, commit {commit}");
            close(&gpu.down(y, C), &want_y[N * C..], &what);
            close(&gpu.down_f32(bank, slab), &want_s, &what);
        }
    }
}
