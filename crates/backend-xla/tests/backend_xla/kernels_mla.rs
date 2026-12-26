//! The MLA family against host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::handle::{KvPool, RaggedTensor};
use backend_xla::lower::attn::mla;
use backend_xla::lower::stablehlo::tensor::PageMap;
use dtype::Dtype;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| round_bf16(self.next() * scale)).collect()
    }
}

/// An MLA pool: latent and rope planes, and each lane's pages.
struct Pool {
    ps: usize,
    rank: usize,
    rope: usize,
    lanes: Vec<Vec<i32>>,
    ckv: Vec<f32>,
    kpe: Vec<f32>,
    slots: usize,
    max_pages: u32,
    /// Where `bind` lays the latent and rope planes' pages.
    maps: (PageMap, PageMap),
}

const IDENTITY: (PageMap, PageMap) = (PageMap::IDENTITY, PageMap::IDENTITY);

/// `plane` laid with page `p` at `map(p)` of `pages_out` pages, garbage
/// elsewhere.
fn lay(plane: &[f32], ps: usize, w: usize, map: PageMap, pages_out: usize) -> Vec<f32> {
    let pages = plane.len() / (ps * w);
    let mut out = vec![64.0f32; pages_out * ps * w];
    for p in 0..pages {
        let at = map.page(p as i64) as usize * ps * w;
        out[at..at + ps * w].copy_from_slice(&plane[p * ps * w..(p + 1) * ps * w]);
    }
    out
}

impl Pool {
    fn slot(&self, lane: usize, kp: usize) -> usize {
        self.lanes[lane][kp / self.ps] as usize * self.ps + kp % self.ps
    }

    /// The pages a bound plane holds: past the last page either map lays,
    /// one more when mapped (the pool's sink).
    fn plane_pages(&self) -> usize {
        let pages = self.slots / self.ps;
        if self.maps == IDENTITY {
            return pages;
        }
        let last = |m: PageMap| m.page(pages as i64 - 1) as usize + 1;
        last(self.maps.0).max(last(self.maps.1)) + 1
    }

    fn bind(&self, b: &mut Bench) -> KvPool {
        let out = self.plane_pages();
        let rows = (out * self.ps) as u32;
        let keys = b.bf16(
            rows,
            self.rank as u32,
            &lay(&self.ckv, self.ps, self.rank, self.maps.0, out),
        );
        let values = b.bf16(
            rows,
            self.rope as u32,
            &lay(&self.kpe, self.ps, self.rope, self.maps.1, out),
        );
        let mut indptr = vec![0i32];
        let mut indices = Vec::new();
        for l in &self.lanes {
            indices.extend_from_slice(l);
            indptr.push(indices.len() as i32);
        }
        KvPool {
            keys,
            values,
            page_indices: b.i32(indices.len() as u32, 1, &indices),
            page_indptr: b.i32(indptr.len() as u32, 1, &indptr),
            page_size: self.ps as i32,
            max_pages: self.max_pages,
            seq_stride: self.rank as u64,
            head_stride: self.rank as u64,
            keys_map: self.maps.0,
            values_map: self.maps.1,
        }
    }
}

/// The MLA reading of row `r`: softmax over `keys` of `(q·ckv + q_pe·kpe)·scale`,
/// answering the weighted latent.
fn mla_ref(
    pool: &Pool,
    q: &[f32],
    qpe: &[f32],
    heads: usize,
    r: usize,
    keys: &[usize],
    scale: f64,
) -> Vec<f32> {
    let (rk, rp) = (pool.rank, pool.rope);
    let mut out = vec![0.0f32; heads * rk];
    if keys.is_empty() {
        return out;
    }
    for h in 0..heads {
        let s: Vec<f64> = keys
            .iter()
            .map(|&sl| {
                let a: f64 = (0..rk)
                    .map(|i| {
                        f64::from(q[(r * heads + h) * rk + i]) * f64::from(pool.ckv[sl * rk + i])
                    })
                    .sum();
                let b: f64 = (0..rp)
                    .map(|i| {
                        f64::from(qpe[(r * heads + h) * rp + i]) * f64::from(pool.kpe[sl * rp + i])
                    })
                    .sum();
                (a + b) * scale
            })
            .collect();
        let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
        let l: f64 = e.iter().sum();
        for i in 0..rk {
            let acc: f64 = keys
                .iter()
                .zip(&e)
                .map(|(&sl, w)| w * f64::from(pool.ckv[sl * rk + i]))
                .sum();
            out[h * rk + i] = round_bf16((acc / l) as f32);
        }
    }
    out
}

#[test]
fn mla_attention_reads_latents_through_pages() {
    mla_attention_case(IDENTITY);
}

/// The keys a windowed reading reads back through: past the first page of
/// lane 0's rows, and every key of lane 1's earliest.
const WINDOW: u32 = 11;

fn mla_attention_case(maps: (PageMap, PageMap)) -> Vec<Vec<f32>> {
    let mut rng = Rng(3);
    let (heads, rank, rope, ps) = (4usize, 64usize, 16usize, 8usize);
    let pages = 9usize;
    let slots = pages * ps;
    let pool = Pool {
        ps,
        rank,
        rope,
        lanes: vec![vec![6, 2, 8, 0], vec![1, 5], vec![3, 7, 4]],
        ckv: rng.bf16s(slots * rank, 1.0),
        kpe: rng.bf16s(slots * rope, 1.0),
        slots,
        max_pages: 4,
        maps,
    };
    // Prefill: 7 rows of lane 0, 4 of lane 1, 1 of lane 2, one padded row.
    let mut rows: Vec<(usize, i32)> = (0..7).map(|i| (0, 24 + i)).collect();
    rows.extend((0..4).map(|i| (1, 9 + i)));
    rows.push((2, 20));
    rows.push((0, -1));
    let n = rows.len();
    let positions: Vec<i32> = rows.iter().map(|r| r.1).collect();
    let req: Vec<i32> = rows.iter().map(|r| r.0 as i32).collect();
    let q = rng.bf16s(n * heads * rank, 1.0);
    let qpe = rng.bf16s(n * heads * rope, 1.0);
    let top_k = 6usize;
    let sel: Vec<i32> = (0..n * top_k).map(|i| ((i * 11) % 40) as i32 - 3).collect();
    let scale = 0.09f32;
    let mut b = Bench::new();
    let kv = pool.bind(&mut b);
    let pt = b.i32(n as u32, 1, &positions);
    let rt = b.i32(n as u32, 1, &req);
    let qt = b.bf16(n as u32, (heads * rank) as u32, &q);
    let qr = RaggedTensor {
        data: qt,
        indptr: b.i32(4, 1, &[0, 7, 11, 12]),
    };
    let qp = b.bf16(n as u32, (heads * rope) as u32, &qpe);
    let st = b.i32(n as u32, top_k as u32, &sel);
    let w = (heads * rank) as u32;
    let outs: Vec<_> = (0..6).map(|_| b.zeros(Dtype::Bf16, n as u32, w)).collect();
    let (h, r) = (heads as u32, rank as u32);
    if !b
        .run(|ctx| {
            use backend_xla::lower::stablehlo::attn::mla as call;
            mla::flash(
                ctx,
                call::attention_prefill(qr, qp, pt, rt, h, r, scale, outs[0]),
                kv,
            )?;
            mla::flash(
                ctx,
                call::attention_decode(qt, qp, pt, rt, h, r, scale, outs[1]),
                kv,
            )?;
            let c = call::attention_prefill_selected(qr, qp, st, pt, rt, h, r, scale, outs[2]);
            mla::flash(ctx, c, kv)?;
            let c = call::attention_decode_selected(qt, qp, st, pt, rt, h, r, scale, outs[3]);
            mla::flash(ctx, c, kv)?;
            let c = call::attention_prefill(qr, qp, pt, rt, h, r, scale, outs[4]);
            mla::flash(ctx, c.within(Some(WINDOW)), kv)?;
            let c = call::attention_decode(qt, qp, pt, rt, h, r, scale, outs[5]);
            mla::flash(ctx, c.within(Some(WINDOW)), kv)
        })
        .unwrap()
    {
        return Vec::new();
    }
    let dense = |r: usize| -> Vec<usize> {
        let (lane, qpos) = rows[r];
        (0..=qpos).map(|kp| pool.slot(lane, kp as usize)).collect()
    };
    let chosen = |r: usize| -> Vec<usize> {
        let (lane, qpos) = rows[r];
        sel[r * top_k..(r + 1) * top_k]
            .iter()
            .filter(|&&j| j >= 0 && j <= qpos)
            .map(|&j| pool.slot(lane, j as usize))
            .collect()
    };
    let live = n - 1;
    let windowed = |r: usize| dense(r).split_off((rows[r].1 + 1 - WINDOW as i32).max(0) as usize);
    for (i, which) in [(0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (5, 2)] {
        let mut want = Vec::new();
        for r in 0..n {
            let keys = if r >= live {
                Vec::new()
            } else if which == 0 {
                dense(r)
            } else if which == 2 {
                windowed(r)
            } else {
                chosen(r)
            };
            want.extend(mla_ref(&pool, &q, &qpe, heads, r, &keys, f64::from(scale)));
        }
        let got = b.read_f32(outs[i]);
        assert!(got.iter().all(|x| x.is_finite()));
        assert_close(
            &got[..live * heads * rank],
            &want[..live * heads * rank],
            1e-3,
            8e-3,
        );
    }
    outs.iter().map(|&o| b.read_f32(o)).collect()
}
