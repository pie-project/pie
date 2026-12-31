//! The paged attention family against host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::handle::{DecodePlan, KvPool, PrefillPlan, RaggedTensor, Tensor};
use backend_xla::lower::attn as low;
use backend_xla::lower::stablehlo::attn::{self, arbiter};
use backend_xla::lower::stablehlo::tensor::PageMap;
use dtype::Dtype;

// ------------------------------------------------------------------ fixtures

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

/// A paged pool: `lanes[l]` lists lane `l`'s pages.
struct Pool {
    ps: usize,
    kvh: usize,
    d: usize,
    slots: usize,
    lanes: Vec<Vec<i32>>,
    keys: Vec<f32>,
    values: Vec<f32>,
    max_pages: u32,
    /// Where `bind` lays each plane's pages (the pool's maps).
    keys_map: PageMap,
    values_map: PageMap,
    /// The width `bind` lays a row at: `kvh · d`, or the pitch a padded row
    /// lies at (`backend_xla::store::layout::kv_pitch`), its padding NaN.
    pitch: usize,
}

/// `plane`'s `w`-wide rows each at `pitch`, the padding NaN.
fn pitched(plane: &[f32], w: usize, pitch: usize) -> Vec<f32> {
    plane
        .chunks(w)
        .flat_map(|row| {
            row.iter()
                .copied()
                .chain(std::iter::repeat_n(f32::NAN, pitch - w))
        })
        .collect()
}

const IDENTITY: (PageMap, PageMap) = (PageMap::IDENTITY, PageMap::IDENTITY);

/// `plane` (`pages · ps` rows of `w`) laid with page `p` at plane page
/// `map(p)` and a loud garbage value everywhere else, `rows` rows in all.
fn lay(plane: &[f32], ps: usize, w: usize, pages: usize, map: PageMap, rows: usize) -> Vec<f32> {
    let mut out = vec![64.0f32; rows * w];
    for p in 0..pages {
        let at = map.page(p as i64) as usize * ps * w;
        out[at..at + ps * w].copy_from_slice(&plane[p * ps * w..(p + 1) * ps * w]);
    }
    out
}

impl Pool {
    fn new(
        rng: &mut Rng,
        ps: usize,
        kvh: usize,
        d: usize,
        pages: usize,
        lanes: Vec<Vec<i32>>,
        max_pages: u32,
    ) -> Self {
        let slots = pages * ps;
        Self {
            ps,
            kvh,
            d,
            slots,
            keys: rng.bf16s(slots * kvh * d, 1.0),
            values: rng.bf16s(slots * kvh * d, 1.0),
            lanes,
            max_pages,
            keys_map: PageMap::IDENTITY,
            values_map: PageMap::IDENTITY,
            pitch: kvh * d,
        }
    }

    /// The same pool laid at the pitch the store lays its rows at.
    fn pitched(mut self) -> Self {
        let w = (self.kvh * self.d) as u32;
        self.pitch = backend_xla::store::layout::kv_pitch(w, Dtype::Bf16) as usize;
        assert!(self.pitch > self.kvh * self.d, "the case's row is padded");
        self
    }

    /// The same pool laid by `maps` (keys, values) when bound.
    fn with_maps(mut self, maps: (PageMap, PageMap)) -> Self {
        self.keys_map = maps.0;
        self.values_map = maps.1;
        self
    }

    /// Rows a bound plane holds: past the last page either map lays, and
    /// one page more when mapped (the pool keeps its last page a sink, as
    /// the prefill page writer reads the plane's last page as one).
    fn plane_rows(&self) -> usize {
        let pages = (self.slots / self.ps) as i64;
        if self.keys_map.is_identity() && self.values_map.is_identity() {
            return self.slots;
        }
        let last = |m: PageMap| m.page(pages - 1) as usize + 1;
        (last(self.keys_map).max(last(self.values_map)) + 1) * self.ps
    }

    fn slot(&self, lane: usize, kp: usize) -> usize {
        self.lanes[lane][kp / self.ps] as usize * self.ps + kp % self.ps
    }

    fn capacity(&self, lane: usize) -> usize {
        self.lanes[lane].len() * self.ps
    }

    fn bind(&self, b: &mut Bench) -> KvPool {
        let w = (self.kvh * self.d) as u32;
        let rows = self.plane_rows();
        let pages = self.slots / self.ps;
        let (ps, wu) = (self.ps, w as usize);
        let keys = b.bf16(
            rows as u32,
            self.pitch as u32,
            &pitched(
                &lay(&self.keys, ps, wu, pages, self.keys_map, rows),
                wu,
                self.pitch,
            ),
        );
        let values = b.bf16(
            rows as u32,
            self.pitch as u32,
            &pitched(
                &lay(&self.values, ps, wu, pages, self.values_map, rows),
                wu,
                self.pitch,
            ),
        );
        let mut indptr = vec![0i32];
        let mut indices = Vec::new();
        for l in &self.lanes {
            indices.extend_from_slice(l);
            indptr.push(indices.len() as i32);
        }
        let page_indices = b.i32(indices.len() as u32, 1, &indices);
        let page_indptr = b.i32(indptr.len() as u32, 1, &indptr);
        KvPool {
            keys,
            values,
            page_indices,
            page_indptr,
            page_size: self.ps as i32,
            max_pages: self.max_pages,
            seq_stride: w as u64,
            head_stride: self.d as u64,
            keys_map: self.keys_map,
            values_map: self.values_map,
        }
    }
}

/// Scaled dot-product attention over explicit key lists: `keys(r)` names
/// the key rows row `r` reads (duplicates count twice); `bias(r, h, j)` adds
/// to the scaled logit of the `j`-th listed key. Returns `o` and the base-2
/// lse.
#[allow(clippy::too_many_arguments)]
fn sdpa(
    q: &[f32],
    rows: usize,
    qh: usize,
    kvh: usize,
    d: usize,
    dv: usize,
    k: &[f32],
    v: &[f32],
    scale: f64,
    keys: &dyn Fn(usize) -> Vec<usize>,
    bias: &dyn Fn(usize, usize, usize) -> f64,
    mult: &dyn Fn(usize) -> f64,
) -> (Vec<f32>, Vec<f32>) {
    let g = qh / kvh;
    let mut o = vec![0.0f32; rows * qh * dv];
    let mut lse = vec![f32::NEG_INFINITY; rows * qh];
    for r in 0..rows {
        let list = keys(r);
        for h in 0..qh {
            let kh = h / g;
            if list.is_empty() {
                continue;
            }
            let s: Vec<f64> = list
                .iter()
                .enumerate()
                .map(|(j, &kr)| {
                    let mut dot = 0.0f64;
                    for i in 0..d {
                        dot += f64::from(q[(r * qh + h) * d + i])
                            * f64::from(k[(kr * kvh + kh) * d + i]);
                    }
                    (dot * scale + bias(r, h, j)) * mult(r)
                })
                .collect();
            let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let l: f64 = e.iter().sum();
            for i in 0..dv {
                let mut acc = 0.0f64;
                for (j, &kr) in list.iter().enumerate() {
                    acc += e[j] * f64::from(v[(kr * kvh + kh) * dv + i]);
                }
                o[(r * qh + h) * dv + i] = round_bf16((acc / l) as f32);
            }
            lse[r * qh + h] = (m * std::f64::consts::LOG2_E + l.log2()) as f32;
        }
    }
    (o, lse)
}

fn no_bias(_: usize, _: usize, _: usize) -> f64 {
    0.0
}

fn unit(_: usize) -> f64 {
    1.0
}

struct Fire {
    /// Each lane's keys once the fire lands (a wide row's end); empty: every
    /// key its pages hold.
    kv_len: Vec<i32>,
    positions: Vec<i32>,
    req: Vec<i32>,
    mask: Vec<u8>,
    enabled: Vec<u8>,
    stride: u32,
}

impl Fire {
    fn plain(rows: &[(i32, i32)]) -> Self {
        Self {
            kv_len: Vec::new(),
            positions: rows.iter().map(|r| r.1).collect(),
            req: rows.iter().map(|r| r.0).collect(),
            mask: vec![0; rows.len()],
            enabled: vec![0; rows.len()],
            stride: 0,
        }
    }

    fn kv_len(&self, b: &mut Bench) -> Tensor {
        let lanes = self.req.iter().copied().max().unwrap_or(0) as usize + 1;
        let mut kv = self.kv_len.clone();
        kv.resize(kv.len().max(lanes), i32::MAX);
        b.i32(kv.len() as u32, 1, &kv)
    }

    /// Lane `lane`'s keys once the fire lands, as the plan states it.
    fn held(&self, lane: usize) -> i32 {
        self.kv_len.get(lane).copied().unwrap_or(i32::MAX)
    }

    fn tables(&self, b: &mut Bench) -> (Tensor, Tensor, Tensor, Tensor) {
        let n = self.positions.len() as u32;
        let p = b.i32(n, 1, &self.positions);
        let r = b.i32(n, 1, &self.req);
        let m = b.u8(n, self.stride.max(1), &self.mask);
        let e = b.u8(n, 1, &self.enabled);
        (p, r, m, e)
    }

    fn decode(&self, b: &mut Bench) -> DecodePlan {
        let (positions, request_of_token, mask, mask_enabled) = self.tables(b);
        DecodePlan {
            kv_len: self.kv_len(b),
            positions,
            request_of_token,
            mask,
            mask_enabled,
            mask_stride: self.stride,
        }
    }

    fn prefill(&self, b: &mut Bench) -> PrefillPlan {
        let (positions, request_of_token, mask, mask_enabled) = self.tables(b);
        PrefillPlan {
            kv_len: self.kv_len(b),
            positions,
            request_of_token,
            mask,
            mask_enabled,
            mask_stride: self.stride,
        }
    }

    /// Keys row `r` admits under the GPU kernels' rules.
    fn admitted(&self, pool: &Pool, r: usize, window: u32, causal: bool) -> Vec<usize> {
        let lane = self.req[r] as usize;
        let qpos = self.positions[r];
        let cap = pool.capacity(lane) as i32;
        let en = self.enabled[r];
        let wide = !causal || en == 2;
        let hi = if wide {
            self.held(lane).min(cap)
        } else {
            (qpos + 1).min(cap)
        };
        let lo = if window > 0 && qpos >= window as i32 {
            qpos - window as i32 + 1
        } else {
            0
        };
        (lo.max(0)..hi.max(0))
            .filter(|&kp| {
                en == 0
                    || ((kp as u32) < self.stride
                        && self.mask[r * self.stride as usize + kp as usize] != 0)
            })
            .map(|kp| pool.slot(lane, kp as usize))
            .collect()
    }
}

fn check_rows(got: &[f32], want: &[f32], width: usize, rows: usize, atol: f32) {
    assert_close(&got[..rows * width], &want[..rows * width], atol, 8e-3);
    assert!(
        got.iter().all(|x| x.is_finite()),
        "a padded row answered a non-finite value"
    );
}

// -------------------------------------------------------------------- tests

#[test]
fn decode_reads_each_rows_lane_through_its_pages() {
    decode_case(IDENTITY);
}

fn decode_case(maps: (PageMap, PageMap)) -> Vec<Vec<f32>> {
    let mut rng = Rng(7);
    let (qh, kvh, d) = (6, 2, 48);
    let pool = Pool::new(
        &mut rng,
        4,
        kvh,
        d,
        9,
        vec![vec![5, 1, 7], vec![2], vec![0, 6, 8]],
        4,
    )
    .with_maps(maps);
    // Three live rows and one padded row (position -1).
    let fire = Fire::plain(&[(0, 9), (1, 2), (2, 11), (0, -1)]);
    let rows = fire.positions.len();
    let q = rng.bf16s(rows * qh * d, 1.0);
    let scale = 1.0 / (d as f64).sqrt();
    let mut b = Bench::new();
    let kv = pool.bind(&mut b);
    let plan = fire.decode(&mut b);
    let qt = b.bf16(rows as u32, (qh * d) as u32, &q);
    let o = b.zeros(Dtype::Bf16, rows as u32, (qh * d) as u32);
    let ow = b.zeros(Dtype::Bf16, rows as u32, (qh * d) as u32);
    let lse = b.zeros(Dtype::F32, rows as u32, qh as u32);
    if !b
        .run(|ctx| {
            low::attend(
                ctx,
                attn::decode_lse(qt, &plan, None, d as u32, scale as f32, o, lse)?,
                kv,
            )?;
            low::attend(
                ctx,
                attn::decode(qt, &plan, Some(3), d as u32, scale as f32, ow)?,
                kv,
            )
        })
        .unwrap()
    {
        return Vec::new();
    }
    let (want, want_lse) = sdpa(
        &q,
        rows,
        qh,
        kvh,
        d,
        d,
        &pool.keys,
        &pool.values,
        scale,
        &|r| fire.admitted(&pool, r, 0, true),
        &no_bias,
        &unit,
    );
    check_rows(&b.read_f32(o), &want, qh * d, rows, 1e-3);
    assert_close(&b.read_f32(lse)[..3 * qh], &want_lse[..3 * qh], 1e-3, 1e-4);
    assert!(
        b.read_f32(lse)[3 * qh..]
            .iter()
            .all(|x| *x == f32::NEG_INFINITY)
    );
    let (want, _) = sdpa(
        &q,
        rows,
        qh,
        kvh,
        d,
        d,
        &pool.keys,
        &pool.values,
        scale,
        &|r| fire.admitted(&pool, r, 3, true),
        &no_bias,
        &unit,
    );
    check_rows(&b.read_f32(ow), &want, qh * d, rows, 1e-3);
    vec![b.read_f32(o), b.read_f32(lse), b.read_f32(ow)]
}

/// Ragged prefill rows: `(lane, first position, count)` runs, then `pad`
/// padded rows.
fn prefill_rows(runs: &[(i32, i32, i32)], pad: usize) -> Vec<(i32, i32)> {
    let mut rows = Vec::new();
    for &(lane, first, n) in runs {
        for i in 0..n {
            rows.push((lane, first + i));
        }
    }
    rows.extend(std::iter::repeat_n((0, -1), pad));
    rows
}

fn ragged(b: &mut Bench, runs: &[(i32, i32, i32)], data: Tensor) -> RaggedTensor {
    let mut indptr = vec![0i32];
    for r in runs {
        indptr.push(indptr.last().unwrap() + r.2);
    }
    let indptr = b.i32(indptr.len() as u32, 1, &indptr);
    RaggedTensor { data, indptr }
}

#[test]
fn prefill_walks_row_blocks_and_per_row_alike() {
    prefill_alike(4, 2, 32, 300);
}

fn prefill_alike(qh: usize, kvh: usize, d: usize, n0: i32) {
    prefill_case(qh, kvh, d, n0, IDENTITY);
}

fn prefill_case(
    qh: usize,
    kvh: usize,
    d: usize,
    n0: i32,
    maps: (PageMap, PageMap),
) -> Vec<Vec<f32>> {
    let mut rng = Rng(11);
    let lane0: Vec<i32> = (0..45).map(|i| (i * 7 + 3) % 50).collect();
    let pool = Pool::new(
        &mut rng,
        16,
        kvh,
        d,
        52,
        vec![lane0, vec![50, 45], vec![46, 51, 47]],
        45,
    )
    .with_maps(maps);
    let runs = [(0, 720 - n0, n0), (1, 20, 5), (2, 33, 1)];
    let fire = Fire::plain(&prefill_rows(&runs, 2));
    let rows = fire.positions.len();
    let q = rng.bf16s(rows * qh * d, 1.0);
    let scale = 0.2;
    let mut b = Bench::new();
    let kv = pool.bind(&mut b);
    let plan = fire.prefill(&mut b);
    let qt = b.bf16(rows as u32, (qh * d) as u32, &q);
    let qr = ragged(&mut b, &runs, qt);
    let w = (qh * d) as u32;
    let o_blocked = b.zeros(Dtype::Bf16, rows as u32, w);
    let lse = b.zeros(Dtype::F32, rows as u32, qh as u32);
    let o_rows = b.zeros(Dtype::Bf16, rows as u32, w);
    let o_win = b.zeros(Dtype::Bf16, rows as u32, w);
    if !b
        .run(|ctx| {
            low::attend(
                ctx,
                attn::prefill_lse(
                    qr, &plan, &kv, None, d as u32, kvh as u32, scale, o_blocked, lse,
                )?,
                kv,
            )?;
            low::attend(
                ctx,
                arbiter::prefill(
                    qr, &plan, &kv, None, d as u32, kvh as u32, scale, o_rows, 1000,
                )?,
                kv,
            )?;
            low::attend(
                ctx,
                attn::prefill(
                    qr,
                    &plan,
                    &kv,
                    Some(100),
                    d as u32,
                    kvh as u32,
                    scale,
                    o_win,
                )?,
                kv,
            )
        })
        .unwrap()
    {
        return Vec::new();
    }
    let (want, want_lse) = sdpa(
        &q,
        rows,
        qh,
        kvh,
        d,
        d,
        &pool.keys,
        &pool.values,
        f64::from(scale),
        &|r| fire.admitted(&pool, r, 0, true),
        &no_bias,
        &unit,
    );
    let live = rows - 2;
    check_rows(&b.read_f32(o_blocked), &want, qh * d, live, 1e-3);
    check_rows(&b.read_f32(o_rows), &want, qh * d, live, 1e-3);
    assert_close(
        &b.read_f32(lse)[..live * qh],
        &want_lse[..live * qh],
        2e-3,
        1e-4,
    );
    let (want, _) = sdpa(
        &q,
        rows,
        qh,
        kvh,
        d,
        d,
        &pool.keys,
        &pool.values,
        f64::from(scale),
        &|r| fire.admitted(&pool, r, 100, true),
        &no_bias,
        &unit,
    );
    check_rows(&b.read_f32(o_win), &want, qh * d, live, 1e-3);
    vec![
        b.read_f32(o_blocked),
        b.read_f32(lse),
        b.read_f32(o_rows),
        b.read_f32(o_win),
    ]
}

#[test]
fn kv_append_lands_each_row_in_its_slot_and_drops_the_padded_ones() {
    let mut rng = Rng(9);
    let (ps, kvh, d, pages) = (4usize, 2usize, 8usize, 5usize);
    let pool = Pool::new(&mut rng, ps, kvh, d, pages, vec![vec![0]], 1);
    let n = 6usize;
    let w = kvh * d;
    let k = rng.bf16s(n * w, 1.0);
    let v = rng.bf16s(n * w, 1.0);
    let page = vec![3, 0, 4, i32::MAX, 1, 5];
    let off = vec![1, 3, 0, 0, 2, 0];
    let mut b = Bench::new();
    let kv = pool.bind(&mut b);
    let shared_keys = b.bf16((pages * ps) as u32, w as u32, &pool.keys);
    let shared = KvPool {
        keys: shared_keys,
        values: shared_keys,
        ..kv
    };
    let kt = b.bf16(n as u32, w as u32, &k);
    let vt = b.bf16(n as u32, w as u32, &v);
    let pt = b.i32(n as u32, 1, &page);
    let ot = b.i32(n as u32, 1, &off);
    if !b
        .run(|ctx| {
            low::kv_append(ctx, kt, vt, &kv, pt, ot)?;
            low::kv_append_shared(ctx, vt, &shared, pt, ot)
        })
        .unwrap()
    {
        return;
    }
    let mut want_k = pool.keys.clone();
    let mut want_v = pool.values.clone();
    let mut want_s = pool.keys.clone();
    for i in 0..n {
        if page[i] < 0 || page[i] as usize >= pages {
            continue;
        }
        let slot = page[i] as usize * ps + off[i] as usize;
        want_k[slot * w..(slot + 1) * w].copy_from_slice(&k[i * w..(i + 1) * w]);
        want_v[slot * w..(slot + 1) * w].copy_from_slice(&v[i * w..(i + 1) * w]);
        want_s[slot * w..(slot + 1) * w].copy_from_slice(&v[i * w..(i + 1) * w]);
    }
    assert_close(&b.read_f32(kv.keys), &want_k, 0.0, 0.0);
    assert_close(&b.read_f32(kv.values), &want_v, 0.0, 0.0);
    assert_close(&b.read_f32(shared_keys), &want_s, 0.0, 0.0);
}

#[test]
fn ragged_answers_every_mask_form() {
    use attn::ragged::RaggedMask;
    use low::ragged::forward;
    let mut rng = Rng(13);
    let (qh, kvh, d) = (4, 2, 32);
    let qi = [0i32, 3, 3, 8];
    let ki = [0i32, 5, 7, 12];
    let (rows, keys) = (10usize, 12usize);
    let q = rng.bf16s(rows * qh * d, 1.0);
    let k = rng.bf16s(keys * kvh * d, 1.0);
    let v = rng.bf16s(keys * kvh * d, 1.0);
    let q_cls = [0i32, 1, -1, 1, 0, 1, 1, 0, 0, 0];
    let kv_cls = [1i32, 0, 1, -1, 1, 0, 0, 1, 0, 1, -1, 0];
    let table = [1u8, 0, 0, 1];
    let max_len = 4usize;
    let span = 2 * max_len - 1;
    let bias = rng.bf16s(qh * span, 2.0);
    let mut b = Bench::new();
    let qt = b.bf16(rows as u32, (qh * d) as u32, &q);
    let kt = b.bf16(keys as u32, (kvh * d) as u32, &k);
    let vt = b.bf16(keys as u32, (kvh * d) as u32, &v);
    let qit = b.i32(4, 1, &qi);
    let kit = b.i32(4, 1, &ki);
    let class_keeps = |r: usize, j: usize| {
        q_cls[r] < 0 || kv_cls[j] < 0 || table[(q_cls[r] * 2 + kv_cls[j]) as usize] != 0
    };
    // The classes' rule as a custom mask, each segment's bits from a byte of its own.
    let (mut bits, mut starts) = (Vec::<u8>::new(), Vec::<i32>::new());
    for s in 0..3 {
        starts.push(bits.len() as i32);
        let (q0, q1, k0, k1) = (
            qi[s] as usize,
            qi[s + 1] as usize,
            ki[s] as usize,
            ki[s + 1] as usize,
        );
        let base = bits.len();
        bits.resize(base + ((q1 - q0) * (k1 - k0)).div_ceil(8), 0);
        for (qo, r) in (q0..q1).enumerate() {
            for (kv, j) in (k0..k1).enumerate() {
                if class_keeps(r, j) {
                    let cell = qo * (k1 - k0) + kv;
                    bits[base + cell / 8] |= 1 << (cell % 8);
                }
            }
        }
    }
    starts.push(bits.len() as i32);
    bits.push(0);
    let bitt = b.u8(bits.len() as u32, 1, &bits);
    let startt = b.i32(starts.len() as u32, 1, &starts);
    let bt = b.f32(qh as u32, span as u32, &bias);
    let gate = rng.bf16s(rows * qh, 1.0);
    let gt = b.f32(rows as u32, qh as u32, &gate);
    let masks = [
        RaggedMask::Segments,
        RaggedMask::Custom {
            bits: bitt,
            indptr: startt,
        },
        RaggedMask::RelativeBias {
            table: bt,
            max_len: max_len as u32,
            gate: None,
        },
        RaggedMask::RelativeBias {
            table: bt,
            max_len: max_len as u32,
            gate: Some(gt),
        },
    ];
    let outs: Vec<Tensor> = masks
        .iter()
        .map(|_| b.zeros(Dtype::Bf16, rows as u32, (qh * d) as u32))
        .collect();
    // The first again over f16 rows, its answer read back in f32.
    let [qw, kw] = [(qh * d) as u32, (kvh * d) as u32];
    let half = [(qt, qw), (kt, kw), (vt, kw)].map(|(t, w)| (t, b.zeros(Dtype::F16, t.rows, w)));
    let half_out = b.zeros(Dtype::F16, rows as u32, qw);
    let back = b.zeros(Dtype::F32, rows as u32, qw);
    if !b
        .run(|ctx| {
            for (m, &o) in masks.iter().zip(&outs) {
                forward(
                    ctx,
                    qt,
                    kt,
                    vt,
                    (qit, 0),
                    (kit, 0),
                    d as u32,
                    kvh as u32,
                    0.18,
                    m,
                    o,
                )?;
            }
            for (from, to) in half {
                backend_xla::lower::lower(ctx, |l| {
                    let v = l.read(from)?.f32(l.f());
                    l.land(to, v)
                })?;
            }
            let [q, k, v] = half.map(|(_, t)| t);
            let m = &masks[0];
            forward(
                ctx,
                q,
                k,
                v,
                (qit, 0),
                (kit, 0),
                d as u32,
                kvh as u32,
                0.18,
                m,
                half_out,
            )?;
            backend_xla::lower::lower(ctx, |l| {
                let v = l.read(half_out)?.f32(l.f());
                l.land(back, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let seg_of = |r: usize| (0..3).find(|&s| qi[s] as usize <= r && r < qi[s + 1] as usize);
    let span_of = |r: usize| seg_of(r).map_or(0..0, |s| ki[s] as usize..ki[s + 1] as usize);
    let keep = |which: usize, r: usize, j: usize| match which {
        1 => class_keeps(r, j),
        _ => true,
    };
    for (which, &o) in outs.iter().enumerate() {
        let (want, _) = sdpa(
            &q,
            rows,
            qh,
            kvh,
            d,
            d,
            &k,
            &v,
            f64::from(0.18f32),
            &|r| span_of(r).filter(|&j| keep(which, r, j)).collect(),
            &|r, h, j| {
                if which < 2 {
                    return 0.0;
                }
                let s = seg_of(r).unwrap();
                let (kq, qq) = (j as i64, (r - qi[s] as usize) as i64);
                let at = (kq - qq + max_len as i64 - 1).clamp(0, span as i64 - 1) as usize;
                let by = if which == 3 { gate[r * qh + h] } else { 1.0 };
                f64::from(bias[h * span + at]) * f64::from(by)
            },
            &unit,
        );
        check_rows(&b.read_f32(o), &want, qh * d, rows, 2e-3);
        if which == 0 {
            // (the reference rounds to bf16)
            check_rows(&b.read_f32(back), &want, qh * d, rows, 2e-3);
        }
    }
}

/// A wide lane's causal windowed layer (a non-bidirectional DFlash head's)
/// stays causal: the lane stages no mask, so its rows carry flag 0 and a
/// row reads no key past its own position. Its twin, the pool with one
/// later key changed, leaves every row before that key as it was, bit for
/// bit. Staged as a wide lane was before (flag 2 and a plane of ones), the
/// same rows read the later key.
#[test]
fn a_wide_lanes_causal_windowed_rows_read_no_later_key() {
    let mut rng = Rng(41);
    let (qh, kvh, d, ps) = (4usize, 2usize, 128usize, 16usize);
    let lanes: Vec<Vec<i32>> = vec![(0..8).collect(), (8..12).collect()];
    let pool = Pool::new(&mut rng, ps, kvh, d, 13, lanes, 8);
    let runs = [(0, 0, 100), (1, 0, 40)];
    let mut fire = Fire::plain(&prefill_rows(&runs, 12));
    fire.kv_len = runs.iter().map(|r| r.2).collect();
    let rows = fire.positions.len();
    let later = 70usize;
    let w = kvh * d;
    let mut twin = Pool {
        keys: pool.keys.clone(),
        values: pool.values.clone(),
        lanes: pool.lanes.clone(),
        ..pool
    };
    let slot = pool.slot(0, later);
    for x in &mut twin.keys[slot * w..(slot + 1) * w] {
        *x = -*x + 0.5;
    }
    let stride = 256u32;
    let mut ones = Fire::plain(&prefill_rows(&runs, 12));
    ones.stride = stride;
    ones.mask = vec![0; rows * stride as usize];
    for (r, (&lane, &kp)) in fire.req.iter().zip(&fire.positions).enumerate() {
        if kp >= 0 {
            ones.enabled[r] = 2;
            for key in 0..runs[lane as usize].2 as usize {
                ones.mask[r * stride as usize + key] = 1;
            }
        }
    }
    let q = rng.bf16s(rows * qh * d, 1.0);
    let mut b = Bench::new();
    let (kv, kv_twin) = (pool.bind(&mut b), twin.bind(&mut b));
    let plan = fire.prefill(&mut b);
    let plan_ones = ones.prefill(&mut b);
    let plan_ones = PrefillPlan {
        mask: b.u8(rows as u32, stride, &ones.mask),
        ..plan_ones
    };
    let qt = b.bf16(rows as u32, (qh * d) as u32, &q);
    let qr = ragged(&mut b, &runs, qt);
    let wq = (qh * d) as u32;
    let outs: Vec<Tensor> = (0..4)
        .map(|_| b.zeros(Dtype::Bf16, rows as u32, wq))
        .collect();
    if !b
        .run(|ctx| {
            for (o, pool) in [(outs[0], kv), (outs[1], kv_twin)] {
                let call =
                    arbiter::prefill(qr, &plan, &pool, Some(64), d as u32, kvh as u32, 0.1, o, 1)?;
                low::attend(ctx, call, pool)?;
            }
            for (o, pool) in [(outs[2], kv), (outs[3], kv_twin)] {
                let call = arbiter::prefill(
                    qr,
                    &plan_ones,
                    &pool,
                    Some(64),
                    d as u32,
                    kvh as u32,
                    0.1,
                    o,
                    1,
                )?;
                low::attend(ctx, call, pool)?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    let width = qh * d;
    let read = |o: Tensor| b.read_f32(o);
    let (now, now_twin, before, before_twin) =
        (read(outs[0]), read(outs[1]), read(outs[2]), read(outs[3]));
    // Lane 0's rows before the changed key.
    let early = |r: usize| fire.req[r] == 0 && (fire.positions[r] as usize) < later;
    let same = |a: &[f32], b: &[f32], r: usize| {
        a[r * width..(r + 1) * width]
            .iter()
            .zip(&b[r * width..(r + 1) * width])
            .all(|(x, y)| x.to_bits() == y.to_bits())
    };
    assert!(
        (0..rows)
            .filter(|&r| early(r))
            .all(|r| same(&now, &now_twin, r)),
        "a causal windowed row of a wide lane read a key past its own position"
    );
    assert!(
        (0..rows)
            .filter(|&r| early(r))
            .any(|r| !same(&before, &before_twin, r)),
        "flag 2 and a plane of ones read the later key"
    );
}

/// A kv row of six 64-wide heads (768 bytes of bf16) lies padded to 1024
/// bytes (`kv_pitch`), its padding NaN here: a decode reads each row's
/// content alone (a read of the padding would poison its answer), and an
/// append writes its padding as zeros.
#[test]
fn a_padded_kv_row_s_padding_is_written_as_zeros_and_never_read() {
    let mut rng = Rng(11);
    let (qh, kvh, d) = (12, 6, 64);
    let pool = Pool::new(&mut rng, 4, kvh, d, 6, vec![vec![3, 1], vec![0, 5]], 2).pitched();
    let fire = Fire::plain(&[(0, 6), (1, 7)]);
    let rows = fire.positions.len();
    let q = rng.bf16s(rows * qh * d, 1.0);
    let scale = 1.0 / (d as f64).sqrt();
    let (w, pitch, n) = (kvh * d, pool.pitch, 2usize);
    let k = rng.bf16s(n * w, 1.0);
    let v = rng.bf16s(n * w, 1.0);
    let (page, off) = (vec![2, 4], vec![1, 3]);
    let mut b = Bench::new();
    let kv = pool.bind(&mut b);
    let appended = pool.bind(&mut b);
    let plan = fire.decode(&mut b);
    let qt = b.bf16(rows as u32, (qh * d) as u32, &q);
    let o = b.zeros(Dtype::Bf16, rows as u32, (qh * d) as u32);
    let kt = b.bf16(n as u32, w as u32, &k);
    let vt = b.bf16(n as u32, w as u32, &v);
    let pt = b.i32(n as u32, 1, &page);
    let ot = b.i32(n as u32, 1, &off);
    if !b
        .run(|ctx| {
            low::attend(
                ctx,
                attn::decode(qt, &plan, None, d as u32, scale as f32, o)?,
                kv,
            )?;
            low::kv_append(ctx, kt, vt, &appended, pt, ot).map(drop)
        })
        .unwrap()
    {
        return;
    }
    let (want, _) = sdpa(
        &q,
        rows,
        qh,
        kvh,
        d,
        d,
        &pool.keys,
        &pool.values,
        scale,
        &|r| fire.admitted(&pool, r, 0, true),
        &no_bias,
        &unit,
    );
    check_rows(&b.read_f32(o), &want, qh * d, rows, 1e-3);
    let got = b.read_f32(appended.keys);
    for (i, (&p, &at)) in page.iter().zip(&off).enumerate() {
        let slot = p as usize * pool.ps + at as usize;
        let row = &got[slot * pitch..(slot + 1) * pitch];
        assert_close(&row[..w], &k[i * w..(i + 1) * w], 0.0, 0.0);
        assert!(
            row[w..].iter().all(|x| *x == 0.0),
            "slot {slot}'s padding is zeros"
        );
    }
}

/// A windowed decode under a relative bias (Inkling 2's) returns its
/// log-sum-exp: each row's over its biased, scaled logits, as the host's.
#[test]
fn a_relative_bias_decode_returns_its_lse() {
    let mut rng = Rng(17);
    let (qh, kvh, d, extent, window) = (4usize, 2usize, 32usize, 8usize, 6u32);
    let pool = Pool::new(&mut rng, 4, kvh, d, 6, vec![vec![3, 1, 4], vec![0, 5]], 3);
    let fire = Fire::plain(&[(0, 9), (1, 3)]);
    let rows = fire.positions.len();
    let q = rng.bf16s(rows * qh * d, 1.0);
    let table: Vec<f32> = (0..rows * qh * extent)
        .map(|i| (i % 7) as f32 / 4.0 - 0.75)
        .collect();
    let scale = 1.0 / (d as f64).sqrt();
    let mut b = Bench::new();
    let kv = pool.bind(&mut b);
    let plan = fire.decode(&mut b);
    let qt = b.bf16(rows as u32, (qh * d) as u32, &q);
    let bias = b.f32(rows as u32, (qh * extent) as u32, &table);
    let o = b.zeros(Dtype::Bf16, rows as u32, (qh * d) as u32);
    let lse = b.zeros(Dtype::F32, rows as u32, qh as u32);
    if !b
        .run(|ctx| {
            let call = attn::rel::decode_rel(
                qt,
                &plan,
                attn::rel::RelBias {
                    bias,
                    extent: extent as u32,
                    log_floor: 0,
                    log_alpha: 0.0,
                },
                Some(window),
                d as u32,
                scale as f32,
                o,
                Some(lse),
            )?;
            low::attend(ctx, call, kv)
        })
        .unwrap()
    {
        return;
    }
    // The `j`-th key a row reads is its window's `j`-th position.
    let first = |r: usize| (fire.positions[r] + 1 - window as i32).max(0) as usize;
    let (want, want_lse) = sdpa(
        &q,
        rows,
        qh,
        kvh,
        d,
        d,
        &pool.keys,
        &pool.values,
        scale,
        &|r| fire.admitted(&pool, r, window, true),
        &|r, h, j| {
            let distance = fire.positions[r] as usize - (first(r) + j);
            if distance < extent {
                f64::from(table[(r * qh + h) * extent + distance])
            } else {
                0.0
            }
        },
        &unit,
    );
    check_rows(&b.read_f32(o), &want, qh * d, rows, 1e-3);
    assert_close(&b.read_f32(lse), &want_lse, 1e-3, 1e-4);
}

/// A lane's mask hides its keys and no other lane's, in a decode, a causal
/// prompt and one read both ways, a lane stating none beside it.
#[test]
fn a_lanes_mask_hides_its_keys_from_every_walk() {
    let mut rng = Rng(53);
    let (qh, kvh, d, stride) = (4usize, 2usize, 64usize, 256usize);
    let lanes: Vec<Vec<i32>> = vec![(0..4).collect(), (4..8).collect(), (8..12).collect()];
    let pool = Pool::new(&mut rng, 16, kvh, d, 12, lanes, 4);
    // Lanes 0 and 2 state masks, lane 1 none.
    let state = |rows: &[(i32, i32)], held: [i32; 3], flag: u8| {
        let mut fire = Fire::plain(rows);
        fire.kv_len = held.to_vec();
        fire.stride = stride as u32;
        fire.mask = vec![0; rows.len() * stride];
        for (r, &(lane, position)) in rows.iter().enumerate() {
            if position >= 0 && lane != 1 {
                fire.enabled[r] = flag;
                let last = if flag == 2 {
                    held[lane as usize]
                } else {
                    position + 1
                };
                for key in (0..last).filter(|key| (key + lane) % 3 != 1) {
                    fire.mask[r * stride + key as usize] = 1;
                }
            }
        }
        fire
    };
    let ones = state(&[(0, 40), (1, 9), (2, 63), (0, -1)], [41, 10, 64], 1);
    let runs = [(0, 20, 30), (1, 0, 40), (2, 0, 50)];
    let prompt = state(&prefill_rows(&runs, 8), [50, 40, 50], 1);
    let wide = state(&prefill_rows(&runs, 8), [50, 40, 50], 2);
    let (n1, n) = (ones.positions.len(), prompt.positions.len());
    let (q1, q) = (rng.bf16s(n1 * qh * d, 1.0), rng.bf16s(n * qh * d, 1.0));
    let (w, scale) = ((qh * d) as u32, 0.125f32);
    let mut b = Bench::new();
    let kv = pool.bind(&mut b);
    let decode = ones.decode(&mut b);
    let (causal, both) = (prompt.prefill(&mut b), wide.prefill(&mut b));
    let qt1 = b.bf16(n1 as u32, w, &q1);
    let qt = b.bf16(n as u32, w, &q);
    let qr = ragged(&mut b, &runs, qt);
    let o1 = b.zeros(Dtype::Bf16, n1 as u32, w);
    let [oc, ob] = [(); 2].map(|()| b.zeros(Dtype::Bf16, n as u32, w));
    if !b
        .run(|ctx| {
            low::attend(
                ctx,
                attn::decode(qt1, &decode, None, d as u32, scale, o1)?,
                kv,
            )?;
            for (plan, one_way, o) in [(&causal, true, oc), (&both, false, ob)] {
                let call =
                    arbiter::masked(qr, plan, plan.mask, None, one_way, d as u32, scale, o, 3)?;
                low::attend(ctx, call, kv)?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    for (fire, q, one_way, o) in [
        (&ones, &q1, true, o1),
        (&prompt, &q, true, oc),
        (&wide, &q, false, ob),
    ] {
        let rows = fire.positions.len();
        let (want, _) = sdpa(
            q,
            rows,
            qh,
            kvh,
            d,
            d,
            &pool.keys,
            &pool.values,
            f64::from(scale),
            &|r| {
                if fire.positions[r] < 0 {
                    return Vec::new();
                }
                fire.admitted(&pool, r, 0, one_way)
            },
            &no_bias,
            &unit,
        );
        let live = fire.positions.iter().filter(|&&p| p >= 0).count();
        check_rows(&b.read_f32(o), &want, qh * d, live, 2e-3);
    }
}

/// A lane's mask hides its keys among those a block selection names, in a
/// decode and a prompt, the selection each row's or each kv head's.
#[test]
fn a_lanes_mask_hides_its_keys_among_the_blocks_selected() {
    let mut rng = Rng(59);
    let (qh, kvh, d, stride) = (4usize, 2usize, 64usize, 256usize);
    let (ratio, top_k) = (4usize, 3usize);
    let lanes: Vec<Vec<i32>> = vec![(0..4).collect(), (4..8).collect(), (8..12).collect()];
    let pool = Pool::new(&mut rng, 16, kvh, d, 12, lanes, 4);
    // Lanes 0 and 2 state masks, lane 1 none.
    let state = |rows: &[(i32, i32)], held: [i32; 3]| {
        let mut fire = Fire::plain(rows);
        fire.kv_len = held.to_vec();
        fire.stride = stride as u32;
        fire.mask = vec![0; rows.len() * stride];
        for (r, &(lane, position)) in rows.iter().enumerate() {
            if position >= 0 && lane != 1 {
                fire.enabled[r] = 1;
                for key in (0..=position).filter(|key| (key + lane) % 3 != 1) {
                    fire.mask[r * stride + key as usize] = 1;
                }
            }
        }
        fire
    };
    let runs = [(0, 20, 30), (1, 0, 40), (2, 0, 50)];
    let ones = state(&[(0, 40), (1, 9), (2, 63), (0, -1)], [41, 10, 64]);
    let prompt = state(&prefill_rows(&runs, 8), [50, 40, 50]);
    let blocks = |r: usize| [0i32, 2, 3 + (r % 6) as i32];
    let (w, scale) = ((qh * d) as u32, 0.125f32);
    for per_head in [false, true] {
        let mut b = Bench::new();
        let kv = pool.bind(&mut b);
        let mut fires = Vec::new();
        for fire in [&ones, &prompt] {
            let n = fire.positions.len();
            let q = rng.bf16s(n * qh * d, 1.0);
            let named: Vec<i32> = (0..n)
                .flat_map(|r| blocks(r).repeat(if per_head { kvh } else { 1 }))
                .collect();
            let selection = b.i32(n as u32, (named.len() / n) as u32, &named);
            let qt = b.bf16(n as u32, w, &q);
            fires.push((fire, q, qt, selection, b.zeros(Dtype::Bf16, n as u32, w)));
        }
        let (decode, prefill) = (ones.decode(&mut b), prompt.prefill(&mut b));
        let qr = ragged(&mut b, &runs, fires[1].2);
        let (h, k, blk) = (d as u32, kvh as u32, ratio as u32);
        if !b
            .run(|ctx| {
                let (_, _, q, named, o) = &fires[0];
                let call =
                    attn::decode_selected(*q, &decode, *named, None, h, scale, blk, per_head, *o)?;
                low::attend(ctx, call, kv)?;
                let (.., named, o) = &fires[1];
                let call = attn::prefill_selected(
                    qr, &prefill, *named, &kv, None, h, k, scale, blk, per_head, *o,
                )?;
                low::attend(ctx, call, kv)
            })
            .unwrap()
        {
            return;
        }
        for (fire, q, _, _, o) in &fires {
            let rows = fire.positions.len();
            let (want, _) = sdpa(
                q,
                rows,
                qh,
                kvh,
                d,
                d,
                &pool.keys,
                &pool.values,
                f64::from(scale),
                &|r| {
                    if fire.positions[r] < 0 {
                        return Vec::new();
                    }
                    // the closed blocks named, then the open one's keys
                    let upto = fire.positions[r] as usize + 1;
                    let closed = upto / ratio;
                    let lane = fire.req[r] as usize;
                    let named = blocks(r);
                    (named[..top_k.min(closed)].iter())
                        .filter(|&&block| (block as usize) < closed)
                        .flat_map(|&block| (0..ratio).map(move |at| block as usize * ratio + at))
                        .chain(closed * ratio..upto)
                        .filter(|key| fire.enabled[r] == 0 || fire.mask[r * stride + key] != 0)
                        .map(|key| pool.slot(lane, key))
                        .collect()
                },
                &no_bias,
                &unit,
            );
            let live = fire.positions.iter().filter(|&&p| p >= 0).count();
            check_rows(&b.read_f32(*o), &want, qh * d, live, 2e-3);
        }
    }
}

/// A row reads past its own key: a fixed number of keys (the window and as
/// many ahead), or on to its ceiling, never past what its lane holds (the
/// pages behind hold other keys here). Every key lies in the pages; a long
/// fire walks row blocks, a short one each row's own window.
#[test]
fn a_row_reads_past_its_own_key_to_its_bound() {
    let mut rng = Rng(67);
    let (qh, kvh, d, window) = (4usize, 2usize, 64usize, 65u32);
    let lane0: Vec<i32> = (0..45).map(|i| (i * 7 + 3) % 50).collect();
    let lanes = vec![lane0, vec![50, 45, 46, 47, 48, 49, 51, 52]];
    // (a span of whole 128-key chunks, which a window's walk then reads by)
    let pool = Pool::new(&mut rng, 16, kvh, d, 53, lanes, 48);
    let (w, scale) = ((qh * d) as u32, 0.125f32);
    // (a lane that has read before, and one from its first row)
    for runs in [
        [(0i32, 300i32, 380i32), (1, 0, 110)],
        // (a window that starts on its page's last key)
        [(0, 639, 3), (1, 40, 1)],
        [(0, 111, 1), (1, 60, 3)],
    ] {
        // (a few rows a lane, the padded ones counted, walk row by row)
        let live = runs.iter().map(|r| r.2 as usize).sum::<usize>();
        let pad = if live > 100 { 4 } else { 0 };
        let mut fire = Fire::plain(&prefill_rows(&runs, pad));
        let rows = live + pad;
        // (the short fires' lanes hold keys past their last row)
        let more = if rows > 100 { 0 } else { 70 };
        fire.kv_len = (runs.iter().enumerate())
            .map(|(lane, r)| (r.1 + r.2 + more).min(pool.capacity(lane) as i32))
            .collect();
        // Two pictures a lane: a third of a run's rows each, a text row
        // before, between and after them.
        let ceiling: Vec<i32> = (0..rows)
            .map(|r| {
                let (lane, p) = (fire.req[r] as usize, fire.positions[r]);
                let (first, n) = (runs[lane].1, runs[lane].2);
                let third = n / 3;
                match p - first {
                    at if p < 0 || at < 1 => p,
                    at if at < third => first + third - 1,
                    at if at > third && at < 2 * third => first + 2 * third - 1,
                    _ if more > 0 => p + 30,
                    _ => p,
                }
            })
            .collect();
        let q = rng.bf16s(rows * qh * d, 1.0);
        let mut b = Bench::new();
        let kv = pool.bind(&mut b);
        let plan = fire.prefill(&mut b);
        let last = b.i32(rows as u32, 1, &ceiling);
        let qt = b.bf16(rows as u32, w, &q);
        let qr = ragged(&mut b, &runs, qt);
        let cases = [
            (Some(window), Some(64u32), false),
            (None, Some(7), false),
            (Some(window), None, false),
            (Some(window), None, true),
            (None, None, true),
        ];
        let outs = cases.map(|_| b.zeros(Dtype::Bf16, rows as u32, w));
        let lse = b.zeros(Dtype::F32, rows as u32, qh as u32);
        if !b
            .run(|ctx| {
                for ((window, ahead, one_way), o) in cases.into_iter().zip(outs) {
                    let call = arbiter::masked(
                        qr, &plan, plan.mask, window, one_way, d as u32, scale, o, 2,
                    )?;
                    low::attend(ctx, call.reading(ahead, None, one_way.then_some(last)), kv)?;
                }
                let call = arbiter::masked_lse(
                    qr,
                    &plan,
                    plan.mask,
                    Some(window),
                    false,
                    d as u32,
                    scale,
                    outs[0],
                    lse,
                    2,
                )?;
                low::attend(ctx, call.reading(Some(64), None, None), kv)
            })
            .unwrap()
        {
            return;
        }
        for (at, ((window, ahead, one_way), o)) in cases.into_iter().zip(outs).enumerate() {
            let (want, want_lse) = sdpa(
                &q,
                rows,
                qh,
                kvh,
                d,
                d,
                &pool.keys,
                &pool.values,
                f64::from(scale),
                &|r| {
                    let (lane, p) = (fire.req[r] as usize, fire.positions[r]);
                    if p < 0 {
                        return Vec::new();
                    }
                    let end = match (one_way, ahead) {
                        (true, _) => ceiling[r] + 1,
                        (false, Some(ahead)) => p + ahead as i32 + 1,
                        (false, None) => i32::MAX,
                    };
                    let first = window.map_or(0, |w| (p + 1 - w as i32).max(0));
                    (first..end.min(fire.kv_len[lane]))
                        .map(|key| pool.slot(lane, key as usize))
                        .collect()
                },
                &no_bias,
                &unit,
            );
            check_rows(&b.read_f32(o), &want, qh * d, live, 2e-3);
            if at == 0 {
                assert_close(
                    &b.read_f32(lse)[..live * qh],
                    &want_lse[..live * qh],
                    2e-3,
                    1e-4,
                );
            }
        }
    }
}

/// A row reads from its floor to its ceiling, its last key outright: an
/// encoder-decoder's token reads its lane's memory, far behind its own key,
/// and its own tokens past it, by one kv. In a prompt and in a step; the keys
/// between and beside hold large values, so one read shows. A ceiling of -1
/// is the row's own key, a window's start stands where it lies past the
/// floor, and a row of no key between answers zero.
#[test]
fn a_row_reads_from_its_floor_to_its_ceiling() {
    let mut rng = Rng(73);
    let (qh, kvh, d) = (4usize, 2usize, 64usize);
    let lane0: Vec<i32> = (0..45).map(|i| (i * 7 + 3) % 50).collect();
    let lanes = vec![lane0, vec![50, 45, 46, 47, 48, 49, 51, 52]];
    // Each lane's memory, its first rows.
    let memory = [100i32, 21];
    let prompt = [(0i32, 100i32, 260i32), (1, 21, 90)];
    let steps = [(0i32, 640i32, 1i32), (1, 119, 1)];
    // (whose keys hold the large values: the tokens', then the memory's)
    for loud in [false, true] {
        let mut pool = Pool::new(&mut rng, 16, kvh, d, 53, lanes.clone(), 48);
        let wide = kvh * d;
        for (lane, &rows) in memory.iter().enumerate() {
            for p in 0..pool.capacity(lane) {
                if (p < rows as usize) == loud {
                    let at = pool.slot(lane, p) * wide;
                    for v in &mut pool.values[at..at + wide] {
                        *v = round_bf16(*v * 48.0);
                    }
                }
            }
        }
        for (runs, decode) in [(prompt, false), (steps, true)] {
            let pad = if decode { 0 } else { 4 };
            let mut fire = Fire::plain(&prefill_rows(&runs, pad));
            fire.kv_len = runs.iter().map(|r| r.1 + r.2).collect();
            let rows = fire.positions.len();
            let of = |at: &dyn Fn(i32, i32) -> i32| -> Vec<i32> {
                (fire.req.iter().zip(&fire.positions))
                    .map(|(&lane, &p)| at(memory[lane as usize], p))
                    .collect()
            };
            // (floors, ceilings, window): the memory; the tokens; both by
            // turns; a window past its floor and before it; none between.
            let cases = [
                (of(&|_, _| 0), of(&|n, _| n - 1), None),
                (of(&|n, _| n), of(&|_, _| -1), None),
                (of(&|n, p| p % 2 * n), of(&|n, p| p % 2 * -n + n - 1), None),
                (of(&|_, p| (p - 40).max(0)), of(&|_, _| -1), Some(9)),
                (of(&|_, p| (p - 3).max(0)), of(&|_, _| -1), Some(65)),
                (of(&|_, _| 0), of(&|n, _| n - 1), Some(8)),
            ];
            let q = rng.bf16s(rows * qh * d, 1.0);
            let (w, scale) = ((qh * d) as u32, 0.125f32);
            let mut b = Bench::new();
            let kv = pool.bind(&mut b);
            let (step, plan) = (fire.decode(&mut b), fire.prefill(&mut b));
            let qt = b.bf16(rows as u32, w, &q);
            let qr = ragged(&mut b, &runs, qt);
            let bounds: Vec<(Tensor, Tensor, Tensor)> = (cases.iter())
                .map(|(floor, last, _)| {
                    let o = b.zeros(Dtype::Bf16, rows as u32, w);
                    let n = rows as u32;
                    (b.i32(n, 1, floor), b.i32(n, 1, last), o)
                })
                .collect();
            if !b
                .run(|ctx| {
                    for (&(floor, last, o), (.., window)) in bounds.iter().zip(&cases) {
                        let hd = d as u32;
                        let call = if decode {
                            attn::decode(qt, &step, *window, hd, scale, o)?
                        } else {
                            arbiter::masked(qr, &plan, plan.mask, *window, true, hd, scale, o, 2)?
                        };
                        low::attend(ctx, call.reading(None, Some(floor), Some(last)), kv)?;
                    }
                    Ok(())
                })
                .unwrap()
            {
                return;
            }
            for (at, ((floor, last, window), (.., o))) in cases.iter().zip(&bounds).enumerate() {
                let reads = |r: usize| -> Vec<usize> {
                    let (lane, p) = (fire.req[r] as usize, fire.positions[r]);
                    if p < 0 {
                        return Vec::new();
                    }
                    let first = window.map_or(0, |w| p + 1 - w as i32).max(floor[r]).max(0);
                    let end = if last[r] < 0 { p } else { last[r] } + 1;
                    (first..end)
                        .map(|key| pool.slot(lane, key as usize))
                        .collect()
                };
                let (keys, values) = (&pool.keys, &pool.values);
                let scale = f64::from(scale);
                let answers = |values: &[f32]| {
                    let (unit, none) = (&unit, &no_bias);
                    sdpa(
                        &q, rows, qh, kvh, d, d, keys, values, scale, &reads, none, unit,
                    )
                    .0
                };
                let want = answers(values);
                // (each key's share is rounded to bf16's eight bits)
                let sizes = answers(&values.iter().map(|v| v.abs()).collect::<Vec<f32>>());
                let got = b.read_f32(*o);
                let live = (rows - pad) * qh * d;
                for (i, (got, want)) in got[..live].iter().zip(&want).enumerate() {
                    assert!(
                        (got - want).abs() <= 1e-3 + sizes[i] / 128.0,
                        "loud memory {loud}, step {decode}, case {at}, row {}: {got}, not {want}",
                        i / (qh * d)
                    );
                }
            }
        }
    }
}

/// How the lanes of [`a_lane_s_rows_answer_alike_whatever_lies_beside_them`]
/// lie: over pages of a pool, or over segments of one plane.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Lies {
    Paged,
    Segments,
}

/// Lanes of `lens` rows read out by one block at heads of `d`, each its own
/// rows; `spoiled` states the lane left sound where the others' keys, or their
/// values, hold no finite number. `None` without a device.
fn beside(
    lies: Lies,
    keys: bool,
    d: usize,
    lens: &[i32],
    spoiled: Option<usize>,
) -> Option<Vec<f32>> {
    const HEADS: usize = 4;
    const PAGES: usize = 8;
    let wide = HEADS * d;
    let rows = lens.iter().sum::<i32>() as usize;
    let unfinite = [f32::INFINITY, f32::NAN, f32::NEG_INFINITY];
    let others = |lane: &usize| spoiled.is_some_and(|sound| *lane != sound);
    let (mut rng, mut b) = (Rng(91), Bench::new());
    let q = rng.bf16s(rows * wide, 1.0);
    let q = b.bf16(rows as u32, wide as u32, &q);
    let o = b.zeros(Dtype::Bf16, rows as u32, wide as u32);
    let ran = if lies == Lies::Paged {
        let runs: Vec<(i32, i32, i32)> = (lens.iter().enumerate())
            .map(|(lane, &n)| (lane as i32, 0, n))
            .collect();
        let lists = (0..lens.len())
            .map(|lane| {
                (lane * PAGES..(lane + 1) * PAGES)
                    .map(|p| p as i32)
                    .collect()
            })
            .collect();
        let slots = lens.len() * PAGES;
        let mut pool = Pool::new(&mut rng, 16, HEADS, d, slots, lists, PAGES as u32);
        for lane in (0..lens.len()).filter(others) {
            for p in 0..pool.capacity(lane) {
                let at = pool.slot(lane, p) * wide;
                let plane = match keys {
                    true => &mut pool.keys,
                    false => &mut pool.values,
                };
                plane[at..at + wide].fill(unfinite[p % 3]);
            }
        }
        let fire = Fire::plain(&prefill_rows(&runs, 0));
        let (kv, plan) = (pool.bind(&mut b), fire.prefill(&mut b));
        let q = ragged(&mut b, &runs, q);
        b.run(|ctx| {
            let call = attn::prefill(q, &plan, &kv, None, d as u32, HEADS as u32, 0.125, o)?;
            low::attend(ctx, call, kv)
        })
    } else {
        let mut planes = [(); 2].map(|()| rng.bf16s(rows * wide, 1.0));
        let mut ends = vec![0i32];
        for (lane, n) in lens.iter().enumerate() {
            let (from, to) = (ends[lane], ends[lane] + n);
            ends.push(to);
            for row in (from as usize..to as usize).filter(|_| others(&lane)) {
                planes[usize::from(!keys)][row * wide..(row + 1) * wide].fill(unfinite[row % 3]);
            }
        }
        let [k, v] = planes.map(|plane| b.bf16(rows as u32, wide as u32, &plane));
        let segments = b.i32(ends.len() as u32, 1, &ends);
        b.run(|ctx| low::dense::bidirectional(ctx, q, k, v, (segments, 0), d as u32, 0.125, o))
    };
    ran.expect("the step runs").then(|| b.read_f32(o))
}

/// A lane's rows answer, bit for bit, what they do beside any other lanes,
/// whatever keys or values those hold: the lane compared behind the others,
/// ahead of them and between, in one block of rows and over several.
#[test]
fn a_lane_s_rows_answer_alike_whatever_lies_beside_them() {
    let mut wrong = Vec::new();
    for d in [32usize, 64, 128] {
        for (lens, own) in [
            (&[21i32, 23][..], 1usize),
            (&[23, 21], 0),
            (&[5, 6, 7], 1),
            (&[1, 1, 1], 1),
            (&[128, 128, 128, 128], 2),
        ] {
            for lies in [Lies::Paged, Lies::Segments] {
                for keys in [true, false] {
                    let fire = |spoiled| beside(lies, keys, d, lens, spoiled);
                    let (Some(want), Some(got)) = (fire(None), fire(Some(own))) else {
                        return;
                    };
                    let what = format!("{lies:?}, keys {keys}, heads of {d}, lanes of {lens:?}");
                    assert!(want.iter().all(|v| v.is_finite()), "{what}");
                    let wide = want.len() / lens.iter().sum::<i32>() as usize;
                    let mut from = 0;
                    for (lane, &n) in lens.iter().enumerate() {
                        let cut = from..from + n as usize * wide;
                        from = cut.end;
                        if lane != own {
                            let finite = |row: &[f32]| row.iter().all(|v| v.is_finite());
                            assert!(!got[cut].chunks(wide).any(finite), "{what}: lane {lane}");
                            continue;
                        }
                        let apart = cut.filter(|&at| got[at].to_bits() != want[at].to_bits());
                        let apart: Vec<usize> = apart.collect();
                        if let Some(&at) = apart.first() {
                            wrong.push(format!(
                                "{what}: {} numbers apart, the first {}, not {}",
                                apart.len(),
                                got[at],
                                want[at]
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
