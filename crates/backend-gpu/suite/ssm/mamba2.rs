//! Mamba-2's scan on the first device, against an f64 host reference: the
//! decode step and the chunked walk (an empty request among them), both head
//! widths, the landed rows group-normed and each slot's state rolled.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::ssm::StatePool;
use backend_gpu::kernels_slang::ssm::mamba2::{Mamba2, Rows, mamba2};
use poem_ir::Dtype;

use crate::gpu::{Gpu, Out, csr_at, landed, noise, row_cuts};

const HEADS: usize = 4;
const GROUPS: usize = 2;
const N: usize = 128;
const SLOTS: usize = 3;
const EPS: f64 = 1e-5;

struct Host {
    p: usize,
    xbc: Vec<f64>,
    dt: Vec<f64>,
    z: Vec<f64>,
    /// `a_log`, `dt_bias`, `d`: a value a head each.
    heads: [Vec<f64>; 3],
    norm: Vec<f64>,
}

impl Host {
    /// Row `t` stepped over `state`: its normed output.
    fn step(&self, t: usize, state: &mut [f64]) -> Vec<f64> {
        let p = self.p;
        let inner = HEADS * p;
        let row = &self.xbc[t * (inner + 2 * GROUPS * N)..][..inner + 2 * GROUPS * N];
        let [a_log, dt_bias, d] = &self.heads;
        let mut y = vec![0.0; inner];
        for h in 0..HEADS {
            let g = h / (HEADS / GROUPS);
            let (b, c) = (
                &row[inner + g * N..][..N],
                &row[inner + (GROUPS + g) * N..][..N],
            );
            let step = (1.0 + (self.dt[t * HEADS + h] + dt_bias[h]).exp()).ln();
            let decay = (-a_log[h].exp() * step).exp();
            for e in 0..p {
                let x = row[h * p + e];
                let cells = &mut state[(h * p + e) * N..][..N];
                let mut acc = d[h] * x;
                for n in 0..N {
                    cells[n] = cells[n] * decay + step * x * b[n];
                    acc += cells[n] * c[n];
                }
                let z = self.z[t * inner + h * p + e];
                y[h * p + e] = acc * z / (1.0 + (-z).exp());
            }
        }
        let width = inner / GROUPS;
        for (g, group) in y.chunks_mut(width).enumerate() {
            let mean = group.iter().map(|v| v * v).sum::<f64>() / width as f64;
            for (v, w) in group.iter_mut().zip(&self.norm[g * width..]) {
                *v *= w / (mean + EPS).sqrt();
            }
        }
        y
    }
}

#[test]
fn mamba2_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |buf: u32, r: usize, w: usize, d: Dtype| Tensor::new(buf, r as u32, w as u32, d);
    let wide = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
    for p in [64usize, 80] {
        let inner = HEADS * p;
        let width = inner + 2 * GROUPS * N;
        let slab = inner * N;
        let rows = 5;
        let (xb, xbc) = gpu.up(&noise(1, rows * width));
        let (db, dt) = gpu.up(&noise(2, rows * HEADS));
        let (zb, z) = gpu.up(&noise(3, rows * inner));
        let per_head: Vec<Vec<f32>> = (4..7).map(|seed| noise(seed, HEADS)).collect();
        let (nb, norm) = gpu.up(&noise(7, inner));
        let bank0: Vec<f32> = noise(8, SLOTS * slab);
        let [ab, bb, sb] = [0, 1, 2].map(|at| gpu.up_f32(&per_head[at]));
        let host = Host {
            p,
            xbc: wide(xbc),
            dt: wide(dt),
            z: wide(z),
            heads: [0, 1, 2].map(|at| wide(per_head[at].clone())),
            norm: wide(norm),
        };
        let planes = Rows {
            xbc: t(xb, rows, width, Dtype::Bf16),
            dt: t(db, rows, HEADS, Dtype::Bf16),
            z: t(zb, rows, inner, Dtype::Bf16),
        };
        let layer = Mamba2 {
            a_log: t(ab, HEADS, 1, Dtype::F32),
            dt_bias: t(bb, HEADS, 1, Dtype::F32),
            d: t(sb, HEADS, 1, Dtype::F32),
            norm: t(nb, 1, inner, Dtype::Bf16),
            eps: EPS as f32,
            heads: HEADS as u32,
            groups: GROUPS as u32,
        };
        let fresh = |g: &mut Gpu| -> Vec<Out> {
            vec![
                (g.zeros(rows * inner), rows * inner, false),
                (g.up_f32(&bank0), SLOTS * slab, true),
            ]
        };
        let pool = |bank: u32, slots: u32| {
            StatePool::bank(
                t(bank, SLOTS, slab, Dtype::F32),
                t(slots, rows, 1, Dtype::U32),
            )
        };
        // Requests of three, no and two rows on slots 1 and 2; then the first
        // three rows as a step each, on slots of their own.
        let walked = |cuts: &[(usize, std::ops::Range<usize>)]| {
            let mut bank = wide(bank0.clone());
            let mut y = vec![0.0; rows * inner];
            for (slot, run) in cuts {
                for row in run.clone() {
                    let out = host.step(row, &mut bank[slot * slab..][..slab]);
                    y[row * inner..][..inner].copy_from_slice(&out);
                }
            }
            [y, bank]
        };
        let slots = gpu.up_u32(&[1, 1, 1, 2, 2]);
        let csr = csr_at(&mut gpu, &[0, 3, 3, 5], 5);
        let whole = row_cuts(rows as u32)[0][0];
        landed(
            &mut gpu,
            &format!("mamba2 chunked, heads of {p}"),
            &fresh,
            &walked(&[(1, 0..3), (2, 3..5)]),
            &|g, o| {
                g.run(|c| {
                    let state = pool(o[1].0, slots);
                    let y = t(o[0].0, rows, inner, Dtype::Bf16);
                    mamba2(c, planes, Some(csr), layer, &state, N as u32, y, whole)
                });
            },
        );
        let slots = gpu.up_u32(&[2, 0, 1, 1, 1]);
        for spans in row_cuts(3) {
            landed(
                &mut gpu,
                &format!("mamba2 step, heads of {p}, {} window(s)", spans.len()),
                &fresh,
                &walked(&[(2, 0..1), (0, 1..2), (1, 2..3)]),
                &|g, o| {
                    g.run(|c| {
                        let state = pool(o[1].0, slots);
                        let y = t(o[0].0, rows, inner, Dtype::Bf16);
                        for &span in &spans {
                            mamba2(c, planes, None, layer, &state, N as u32, y, span)?;
                        }
                        Ok(())
                    });
                },
            );
        }
    }
}
