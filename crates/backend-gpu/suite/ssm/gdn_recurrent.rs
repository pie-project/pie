//! The gated delta recurrence on the first device, against an f64
//! host reference: the decode step, the chunked walk (an empty request among
//! them) and the committed window (replayed rows, a partial commit, a commit
//! of none, a lane with no slot), with 128-wide keys (the register-state
//! kernels) and 32-wide ones (the state walked in memory), one update a row
//! and several (a gated delta product), at the baseline and (on SPIR-V) the subgroup tier.
//! The f32 outputs and every slot's state are compared.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::ssm::gdn_recurrent::Tactic;
use poem_ir::Dtype;

use crate::gpu::{CSR_AT, Gpu, Out, committed_batches, csr_at, landed, lane_cuts, noise, row_cuts};

const SLOTS: usize = 3;

#[derive(Clone, Copy)]
struct Shape {
    k_heads: usize,
    v_heads: usize,
    dk: usize,
    dv: usize,
    /// The updates a row brings a head.
    n: usize,
}

impl Shape {
    fn pitch(self) -> usize {
        (1 + self.n) * self.k_heads * self.dk + self.n * self.v_heads * self.dv
    }

    fn head(self) -> usize {
        self.dk * self.dv
    }

    fn slab(self) -> usize {
        self.v_heads * self.head()
    }

    /// Row `t` of `qkv`/`gates` stepped through the slot state `s`, its
    /// output written to `y`.
    fn token(self, qkv: &[f64], gates: &[f64], t: usize, s: &mut [f64], y: &mut [f64]) {
        let keys = self.k_heads * self.dk;
        let row = &qkv[t * self.pitch()..][..self.pitch()];
        for hv in 0..self.v_heads {
            let hk = hv / (self.v_heads / self.k_heads);
            let q = &row[hk * self.dk..][..self.dk];
            let qinv = 1.0
                / (q.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt()
                / (self.dk as f64).sqrt();
            let gates = &gates[t * (1 + self.n) * self.v_heads..];
            let state = &mut s[hv * self.head()..][..self.head()];
            for cell in state.iter_mut() {
                *cell *= gates[hv].exp();
            }
            for j in 0..self.n {
                let k = &row[keys + (hk * self.n + j) * self.dk..][..self.dk];
                let v = &row[(1 + self.n) * keys + (hv * self.n + j) * self.dv..][..self.dv];
                let kinv = 1.0 / (k.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
                let beta = gates[self.v_heads + hv * self.n + j];
                for c in 0..self.dv {
                    let cell = &mut state[c * self.dk..][..self.dk];
                    let mem: f64 = cell.iter().zip(k).map(|(s, k)| s * k * kinv).sum();
                    let delta = (v[c] - mem) * beta;
                    for (s, k) in cell.iter_mut().zip(k) {
                        *s += k * kinv * delta;
                    }
                }
            }
            for c in 0..self.dv {
                let cell = &state[c * self.dk..][..self.dk];
                y[(t * self.v_heads + hv) * self.dv + c] =
                    cell.iter().zip(q).map(|(s, q)| s * q * qinv).sum();
            }
        }
    }
}

fn gates_of(seed: u64, rows: usize, v_heads: usize, n: usize) -> Vec<f32> {
    let width = (1 + n) * v_heads;
    let mut g = noise(seed, rows * width);
    for (at, v) in g.iter_mut().enumerate() {
        *v = if at % width < v_heads {
            -0.25 * v.abs()
        } else {
            1.0 / (1.0 + (-*v).exp())
        };
    }
    g
}

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|x| f64::from(*x)).collect()
}

#[test]
fn the_gdn_recurrence_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |buf: u32, r: usize, w: usize, d: Dtype| Tensor::new(buf, r as u32, w as u32, d);
    let shapes = [
        Shape {
            k_heads: 1,
            v_heads: 2,
            dk: 128,
            dv: 64,
            n: 1,
        },
        Shape {
            k_heads: 2,
            v_heads: 4,
            dk: 32,
            dv: 48,
            n: 1,
        },
        Shape {
            k_heads: 2,
            v_heads: 2,
            dk: 128,
            dv: 64,
            n: 3,
        },
        Shape {
            k_heads: 1,
            v_heads: 2,
            dk: 32,
            dv: 48,
            n: 2,
        },
    ];
    for (n, sh) in shapes.into_iter().enumerate() {
        for &tier in crate::gpu::tiers() {
            let tactic = Tactic {
                tier,
                register_min_rows: 0,
            };
            let what =
                |form: &str| format!("gdn {form}, k {}, {} update(s) at {tier:?}", sh.dk, sh.n);
            let slab = sh.slab();
            let bank0: Vec<f32> = noise(5 + n as u64, SLOTS * slab)
                .iter()
                .map(|v| v * 0.25)
                .collect();
            let bank64 = f64s(&bank0);
            let bank0 = &bank0;
            let pool = |bank: u32, slots: u32, rows: usize| {
                backend_gpu::kernels_slang::ssm::StatePool::bank(
                    t(bank, SLOTS, slab, Dtype::F32),
                    t(slots, rows, 1, Dtype::U32),
                )
            };
            let y_n = |rows: usize| rows * sh.v_heads * sh.dv;
            let fresh = |rows: usize, work: usize| {
                move |g: &mut Gpu| -> Vec<Out> {
                    vec![
                        (g.up_f32(&vec![0.0; y_n(rows)]), y_n(rows), true),
                        (g.up_f32(bank0), SLOTS * slab, true),
                        (g.up_f32(&vec![0.0; work.max(1)]), work, true),
                    ]
                }
            };
            let inputs = |g: &mut Gpu, seed: u64, rows: usize| {
                let (qb, qr) = g.up(&noise(seed, rows * sh.pitch()));
                let gr = gates_of(seed + 1, rows, sh.v_heads, sh.n);
                let gb = g.up_f32(&gr);
                (
                    t(qb, rows, sh.pitch(), Dtype::Bf16),
                    f64s(&qr),
                    t(gb, rows, (1 + sh.n) * sh.v_heads, Dtype::F32),
                    f64s(&gr),
                )
            };
            let y = |buf: u32, rows: usize| t(buf, rows, sh.v_heads * sh.dv, Dtype::F32);
            let (kh, vh, dk, dv) = (
                sh.k_heads as u32,
                sh.v_heads as u32,
                sh.dk as u32,
                sh.dv as u32,
            );

            // The decode step: two rows on slots 2 and 0.
            let slot_of = [2u32, 0];
            let (qkv, qr, gates, gr) = inputs(&mut gpu, 10, 2);
            let sb = gpu.up_u32(&slot_of);
            let mut want_y = vec![0.0; y_n(2)];
            let mut want_s = bank64.clone();
            for (r, &s) in slot_of.iter().enumerate() {
                let s = s as usize;
                sh.token(&qr, &gr, r, &mut want_s[s * slab..][..slab], &mut want_y);
            }
            for spans in row_cuts(2) {
                landed(
                    &mut gpu,
                    &format!("{} {} window(s)", what("step"), spans.len()),
                    &fresh(2, 0),
                    &[want_y.clone(), want_s.clone()],
                    &|g, o| {
                        g.run(|c| {
                            for &span in &spans {
                                backend_gpu::kernels_slang::ssm::gdn_recurrent::gated_delta(
                                    c,
                                    tactic,
                                    qkv,
                                    gates,
                                    &pool(o[1].0, sb, 2),
                                    kh,
                                    vh,
                                    dk,
                                    dv,
                                    sh.n as u32,
                                    y(o[0].0, 2),
                                    span,
                                )?;
                            }
                            Ok(())
                        })
                    },
                );
            }

            // The chunked walk: requests of 3, 0 and 2 rows on slots 1 and 2.
            let indptr = [0i32, 3, 3, 5];
            let rows = 5;
            let slot_rows = [1u32, 1, 1, 2, 2];
            let (qkv, qr, gates, gr) = inputs(&mut gpu, 20, rows);
            let sb = gpu.up_u32(&slot_rows);
            let mut want_y = vec![0.0; y_n(rows)];
            let mut want_s = bank64.clone();
            for r in 0..3 {
                for row in indptr[r] as usize..indptr[r + 1] as usize {
                    let s = slot_rows[indptr[r] as usize] as usize;
                    sh.token(&qr, &gr, row, &mut want_s[s * slab..][..slab], &mut want_y);
                }
            }
            for at in CSR_AT {
                for cuts in lane_cuts(&indptr) {
                    let windows = windows_of(&mut gpu, &cuts, at);
                    landed(
                        &mut gpu,
                        &format!(
                            "{} csr at {at}, {} window(s)",
                            what("chunked"),
                            windows.len()
                        ),
                        &fresh(rows, 0),
                        &[want_y.clone(), want_s.clone()],
                        &|g, o| {
                            g.run(|c| {
                                for &(span, csr, _) in &windows {
                                    backend_gpu::kernels_slang::ssm::gdn_recurrent::gated_delta_chunked(
                                        c,
                                        tactic,
                                        qkv,
                                        csr,
                                        gates,
                                        &pool(o[1].0, sb, rows),
                                        kh,
                                        vh,
                                        dk,
                                        dv,
                                        sh.n as u32,
                                        y(o[0].0, rows),
                                        span,
                                    )?;
                                }
                                Ok(())
                            })
                        },
                    );
                }
            }

            // The chunked walk landing a snapshot (CONTRACT-BC 16): request
            // 0 (lane 1 of the table) the state as of its row 2 into slot 0.
            let indptr = [0i32, 3, 3, 5];
            let rows = 5;
            let slot_rows = [1u32, 1, 1, 2, 2];
            let (qkv, qr, gates, gr) = inputs(&mut gpu, 40, rows);
            let sb = gpu.up_u32(&slot_rows);
            let max = backend_gpu::kernels_slang::ssm::RS_SNAPSHOTS as usize;
            let mut table = vec![0i32; 4 * 2 * max];
            table[2 * max] = 2;
            table[2 * max + max] = 0;
            let snaps = backend_gpu::kernels_slang::ssm::Snapshots {
                table: t(gpu.up_i32(&table), table.len(), 1, Dtype::I32),
                lane0: 1,
            };
            let mut want_y = vec![0.0; y_n(rows)];
            let mut want_s = bank64.clone();
            for r in 0..3 {
                for row in indptr[r] as usize..indptr[r + 1] as usize {
                    let s = slot_rows[indptr[r] as usize] as usize;
                    sh.token(&qr, &gr, row, &mut want_s[s * slab..][..slab], &mut want_y);
                    if r == 0 && row == 1 {
                        let held = want_s[s * slab..][..slab].to_vec();
                        want_s[..slab].copy_from_slice(&held);
                    }
                }
            }
            for at in CSR_AT {
                for cuts in lane_cuts(&indptr) {
                    let windows = windows_of(&mut gpu, &cuts, at);
                    landed(
                        &mut gpu,
                        &format!(
                            "{} csr at {at}, {} window(s)",
                            what("chunked, a snapshot"),
                            windows.len()
                        ),
                        &fresh(rows, 0),
                        &[want_y.clone(), want_s.clone()],
                        &|g, o| {
                            g.run(|c| {
                                for &(span, csr, lane) in &windows {
                                    // A window's snapshots from its own first lane.
                                    let snaps = backend_gpu::kernels_slang::ssm::Snapshots {
                                        lane0: snaps.lane0 + lane,
                                        ..snaps
                                    };
                                    backend_gpu::kernels_slang::ssm::gdn_recurrent::gated_delta_chunked(
                                        c,
                                        tactic,
                                        qkv,
                                        csr,
                                        gates,
                                        &backend_gpu::kernels_slang::ssm::StatePool {
                                            snapshots: Some(snaps),
                                            ..pool(o[1].0, sb, rows)
                                        },
                                        kh,
                                        vh,
                                        dk,
                                        dv,
                                        sh.n as u32,
                                        y(o[0].0, rows),
                                        span,
                                    )?;
                                }
                                Ok(())
                            })
                        },
                    );
                }
            }

            // The committed window, lanes 1..5: 2 own rows after 1 replayed,
            // kept as of row 2 on slot 2; 1 after 1, kept whole on slot 0; 1
            // after 0 with no slot; 1 after 0 kept as of none on slot 1.
            let lane0 = 1usize;
            let indptr = [0i32, 2, 3, 4, 5];
            let replay = [7i32, 1, 1, 0, 0];
            let commit = [7i32, 2, 2, 1, 0];
            let slots = [7i32, 2, 0, -1, 1];
            let rows = 7;
            let (qkv, qr, gates, gr) = inputs(&mut gpu, 30, rows);
            let (rb, cb, sb) = (gpu.up_i32(&replay), gpu.up_i32(&commit), gpu.up_i32(&slots));
            let mut want_y = vec![0.0; y_n(rows)];
            let mut want_s = bank64.clone();
            let mut begin = 0usize;
            for r in 0..4 {
                let lane = lane0 + r;
                let span = (indptr[r + 1] - indptr[r] + replay[lane]) as usize;
                if slots[lane] >= 0 {
                    let s = slots[lane] as usize;
                    let keep = (commit[lane] as usize).min(span);
                    let mut walked = bank64[s * slab..][..slab].to_vec();
                    for i in 0..span {
                        sh.token(&qr, &gr, begin + i, &mut walked, &mut want_y);
                        if i + 1 == keep {
                            want_s[s * slab..][..slab].copy_from_slice(&walked);
                        }
                    }
                }
                begin += span;
            }
            let i32s = |buf: u32, n: usize| t(buf, n, 1, Dtype::I32);
            let committed = backend_gpu::kernels_slang::ssm::Committed {
                replay: i32s(rb, 5),
                commit: i32s(cb, 5),
                slots: i32s(sb, 5),
                lane0: lane0 as u32,
            };
            // No lane lands a row in an rs buffer: each header's `at` is -1.
            let header = backend_gpu::kernels_slang::ssm::CARRY_HEADER as usize;
            let mut table = vec![0i32; 5 * header];
            for lane in 0..5 {
                table[lane * header] = -1;
            }
            let carry = backend_gpu::kernels_slang::ssm::Carry {
                table: i32s(gpu.up_i32(&table), table.len()),
                slots: i32s(sb, 5),
                lane0: lane0 as u32,
                page_tokens: 16,
                stride_words: 0,
            };
            let unlanded = backend_gpu::kernels_slang::ssm::CarryPlane { at: 0, halves: 0 };
            let work = 5 * slab;
            // The window's 4 lanes in one dispatch, and in dispatches of a
            // work plane holding 2 and 1 of them.
            for at in CSR_AT {
                for batch in [4u32, 2, 1] {
                    let csr = csr_at(&mut gpu, &indptr, at);
                    let batches = committed_batches(4, batch, &replay, lane0 as u32);
                    landed(
                        &mut gpu,
                        &format!(
                            "{} csr at {at}, {batch} lane(s) a dispatch",
                            what("committed")
                        ),
                        &fresh(rows, work),
                        &[want_y.clone(), want_s.clone()],
                        &|g, o| {
                            g.run(|c| {
                                for &(first, lanes, row0) in &batches {
                                    backend_gpu::kernels_slang::ssm::gdn_recurrent::gated_delta_committed(
                                        c,
                                        tactic,
                                        qkv,
                                        backend_gpu::kernels_slang::ssm::Csr {
                                            at: csr.at + first,
                                            lanes,
                                            ..csr
                                        },
                                        &backend_gpu::kernels_slang::ssm::Committed {
                                            lane0: committed.lane0 + first,
                                            ..committed
                                        },
                                        gates,
                                        &pool(o[1].0, sb, 5),
                                        t(o[2].0, batch as usize, slab, Dtype::F32),
                                        kh,
                                        vh,
                                        dk,
                                        dv,
                                        sh.n as u32,
                                        y(o[0].0, rows),
                                        row0,
                                        &backend_gpu::kernels_slang::ssm::Carry {
                                            lane0: committed.lane0 + first,
                                            ..carry
                                        },
                                        [unlanded, unlanded],
                                    )?;
                                }
                                Ok(())
                            })
                        },
                    );
                }
            }
        }
    }
}

/// Each window of `cuts` as a chunked scan takes it: its rows, its CSR at
/// int `at` of a table, and its first lane.
fn windows_of(
    gpu: &mut Gpu,
    cuts: &[(u32, Vec<i32>)],
    at: usize,
) -> Vec<(
    backend_gpu::kernels_slang::ssm::RowSpan,
    backend_gpu::kernels_slang::ssm::Csr,
    u32,
)> {
    let mut lane = 0u32;
    cuts.iter()
        .map(|(row0, indptr)| {
            let span = backend_gpu::kernels_slang::ssm::RowSpan {
                row0: *row0,
                rows: *indptr.last().expect("a CSR has a boundary") as u32,
            };
            let first = lane;
            lane += indptr.len() as u32 - 1;
            (span, csr_at(gpu, indptr, at), first)
        })
        .collect()
}
