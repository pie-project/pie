#![cfg(target_vendor = "apple")]

//! Five kernels held to a host reference: the sigmoid router whose pick is
//! limited to its best groups of experts, the latent attention that reads a
//! window or a selection of its rows, the index that makes the selection, and
//! the mix over an attention's heads and the product within each, its weight
//! stored either way.

use crate::common::{bf16, bf16_bytes, bf16_floats};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::attn::{index, mla};
use backend_metal::kernels_metal::linear::{mix_heads, moe};
use backend_metal::kernels_metal::tensor::{KvPool, Tensor};
use poem_ir::{Dtype, RouteGroups};

/// `count` values in ±`span / 2`, each held at bf16.
fn plane(seed: &mut u64, count: u32, span: f32) -> Vec<f32> {
    let values = (0..count).map(|_| {
        *seed = (seed.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1);
        bf16(((*seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * span)
    });
    bf16_floats(&values.flatten().collect::<Vec<u8>>())
}

fn le<T: Copy, const N: usize>(values: &[T], bytes: fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|v| bytes(*v)).collect()
}

/// A device's buffers, and one fire over them.
struct Bench {
    device: Context,
    pipelines: Pipelines,
    handles: Handles,
    held: Vec<Buffer>,
}

impl Bench {
    fn tensor(&mut self, bytes: &[u8], rows: u32, width: u32, dtype: Dtype) -> Tensor {
        let mut buffer = Buffer::zeroed(&self.device, bytes.len() as u64).expect("a buffer");
        buffer.write(0, bytes).expect("written");
        let handle = (self.handles.bind(&buffer, 0, buffer.bytes())).expect("a handle");
        self.held.push(buffer);
        Tensor::new(handle, rows, width, dtype)
    }

    fn zeroed(&mut self, rows: u32, width: u32, dtype: Dtype) -> Tensor {
        let each = if dtype == Dtype::Bf16 { 2 } else { 4 };
        self.tensor(&vec![0; (rows * width * each) as usize], rows, width, dtype)
    }

    fn fire(&self, op: impl FnOnce(&Sink<'_>)) {
        let frame = self.device.frame().expect("a frame");
        op(&Sink::new(
            &self.device,
            &frame,
            &self.pipelines,
            &self.handles,
        ));
        frame.commit().expect("commit");
    }

    fn read(&self, t: Tensor, each: u32) -> Vec<u8> {
        (self.handles.read(t.buf, u64::from(t.rows * t.width * each))).expect("read")
    }
}

#[test]
fn a_grouped_route_a_windowed_latent_read_and_a_head_mix_answer_the_host() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let mut bench = Bench {
        device,
        pipelines: Pipelines::new(),
        handles: Handles::new(),
        held: Vec::new(),
    };
    for (experts, top_k, count, kept) in [(16, 4, 8, 4), (256, 8, 8, 4), (60, 6, 3, 1)] {
        route(&mut bench, experts, top_k, RouteGroups { count, kept });
    }
    for window in [None, Some(1), Some(5), Some(20), Some(900)] {
        latent_read(&mut bench, 96, window, false);
        latent_read(&mut bench, 1024, window, false);
    }
    latent_read(&mut bench, 512, None, true);
    for (heads, ratio, repeat) in [(64, 1, 1), (12, 1, 20), (72, 2, 1), (4, 4, 1)] {
        index_pick(&mut bench, heads, ratio, repeat);
    }
    for w_transposed in [true, false] {
        mix(&mut bench, w_transposed);
        within(&mut bench, w_transposed);
    }
}

fn route(bench: &mut Bench, experts: u32, top_k: u32, groups: RouteGroups) {
    const ROWS: u32 = 6;
    let mut seed = u64::from(experts * 31 + top_k);
    let logits = plane(&mut seed, ROWS * experts, 6.0);
    let bias = plane(&mut seed, experts, 0.3);
    let l = bench.tensor(&bf16_bytes(&logits), ROWS, experts, Dtype::Bf16);
    let b = bench.tensor(&le(&bias, f32::to_le_bytes), 1, experts, Dtype::F32);
    let routes = bench.zeroed(ROWS, top_k, Dtype::I32);
    let weights = bench.zeroed(ROWS, top_k, Dtype::F32);
    bench.fire(|sink| {
        moe::topk_sigmoid_biased(
            sink,
            l,
            b,
            experts,
            top_k,
            true,
            2.5,
            Some(groups),
            routes,
            weights,
        )
        .expect("the router");
    });
    let routes = bench.read(routes, 4);
    let weights = bench.read(weights, 4);
    let mut limited = false;
    for (r, row) in logits.chunks(experts as usize).enumerate() {
        let score = |e: usize| 1.0 / (1.0 + (-row[e]).exp());
        let key = |e: usize| score(e) + bias[e];
        let best = |of: &mut Vec<usize>| of.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
        let size = (experts / groups.count) as usize;
        let mut ranked: Vec<(f32, usize)> = (0..groups.count as usize)
            .map(|g| {
                let mut of: Vec<usize> = (g * size..(g + 1) * size).collect();
                best(&mut of);
                (key(of[0]) + key(of[1]), g)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut open: Vec<usize> = (ranked[..groups.kept as usize].iter())
            .flat_map(|&(_, g)| g * size..(g + 1) * size)
            .collect();
        best(&mut open);
        let want = &open[..top_k as usize];
        let mut all: Vec<usize> = (0..experts as usize).collect();
        best(&mut all);
        limited |= want != &all[..top_k as usize];
        let sum: f32 = want.iter().map(|&e| score(e)).sum();
        for (k, &e) in want.iter().enumerate() {
            let at = (r * top_k as usize + k) * 4;
            let got = i32::from_le_bytes(routes[at..at + 4].try_into().unwrap());
            let weight = f32::from_le_bytes(weights[at..at + 4].try_into().unwrap());
            assert_eq!(got, e as i32, "{experts} experts, row {r}, pick {k}");
            let held = score(e) * 2.5 / sum;
            assert!((weight - held).abs() < 1e-5, "{weight} is not {held}");
        }
    }
    assert!(limited, "the groups change some row's pick");
}

/// The pages two lanes' keys lie on, in a scattered order, so a slot is found
/// through its table.
fn pages(count: u32) -> Vec<u32> {
    (0..count).map(|page| (page * 5 + 3) % count).collect()
}

fn pool(
    bench: &mut Bench,
    keys: &[f32],
    width: u32,
    ropes: &[f32],
    rope: u32,
    page: u32,
) -> KvPool {
    let rows = keys.len() as u32 / width;
    let count = rows / page;
    let mut table = |values: &[u32]| {
        let bytes = le(values, u32::to_le_bytes);
        bench.tensor(&bytes, values.len() as u32, 1, Dtype::U32)
    };
    let page_indices = table(&pages(count));
    let page_indptr = table(&[0, count / 2, count]);
    KvPool {
        keys: bench.tensor(&bf16_bytes(keys), rows, width, Dtype::Bf16),
        values: bench.tensor(&bf16_bytes(ropes), rows, rope, Dtype::Bf16),
        page_indices,
        page_indptr,
        page_size: page as i32,
        seq_stride: u64::from(width),
        head_stride: u64::from(width),
        q8: false,
        page_stride: [u64::from(page * width * 2), u64::from(page * rope * 2)],
    }
}

/// Where key `j` of lane `lane` lies, of two lanes of `keys` in all.
fn slot(keys: u32, page: u32, lane: u32, j: usize) -> usize {
    let count = keys / page;
    let at = (lane * count / 2) as usize + j / page as usize;
    (pages(count)[at] * page) as usize + j % page as usize
}

/// The latent attention of two lanes in one fire, over every key its window
/// holds or over a selection of them; a selection's and a window's land each
/// head's log-sum-exp.
fn latent_read(bench: &mut Bench, latent: u32, window: Option<u32>, selected: bool) {
    const HEADS: u32 = 10;
    const ROPE: u32 = 32;
    const PAGE: u32 = 4;
    const KEYS: u32 = 96;
    const BUDGET: u32 = 36;
    let at = [
        (0u32, 0usize),
        (0, 3),
        (1, 47),
        (0, 4),
        (0, 11),
        (0, 40),
        (1, 9),
    ];
    let rows = at.len() as u32;
    let mut seed = 7;
    let q = plane(&mut seed, rows * HEADS * latent, 2.0);
    let q_pe = plane(&mut seed, rows * HEADS * ROPE, 2.0);
    let keys = plane(&mut seed, KEYS * latent, 2.0);
    let ropes = plane(&mut seed, KEYS * ROPE, 2.0);
    // Scores of one spread at either width.
    let (scale, heads) = (3.2 / (latent as f32).sqrt(), HEADS as usize);
    let reads: Vec<Vec<usize>> = (at.iter())
        .map(|&(_, position)| {
            let end = position + 1;
            let first = end.saturating_sub(window.map_or(end, |w| w as usize));
            (first..end).filter(|j| !selected || j % 4 != 1).collect()
        })
        .collect();
    let picks: Vec<i32> = (reads.iter())
        .flat_map(|read| (0..BUDGET as usize).map(|n| read.get(n).map_or(-1, |&j| j as i32)))
        .collect();
    let positions: Vec<i32> = at.iter().map(|&(_, position)| position as i32).collect();
    let lanes: Vec<i32> = at.iter().map(|&(lane, _)| lane as i32).collect();

    let pool = pool(bench, &keys, latent, &ropes, ROPE, PAGE);
    let qt = bench.tensor(&bf16_bytes(&q), rows, HEADS * latent, Dtype::Bf16);
    let pt = bench.tensor(&bf16_bytes(&q_pe), rows, HEADS * ROPE, Dtype::Bf16);
    let [at_t, of] =
        [&positions, &lanes].map(|v| bench.tensor(&le(v, i32::to_le_bytes), rows, 1, Dtype::I32));
    let sel = bench.tensor(&le(&picks, i32::to_le_bytes), rows, BUDGET, Dtype::I32);
    let o = bench.zeroed(rows, HEADS * latent, Dtype::Bf16);
    let lse = bench.zeroed(rows, HEADS, Dtype::F32);
    bench.fire(|sink| {
        if selected {
            mla::attention_decode_selected(
                sink,
                qt,
                pt,
                sel,
                &pool,
                at_t,
                of,
                HEADS,
                latent,
                scale,
                o,
                Some(lse),
            )
        } else {
            mla::attention_decode(
                sink,
                qt,
                pt,
                &pool,
                window,
                at_t,
                of,
                HEADS,
                latent,
                scale,
                o,
                window.map(|_| lse),
            )
        }
        .expect("the latent attention");
    });
    let got = bf16_floats(&bench.read(o, 2));
    let lse = bench.read(lse, 4);
    let (rank, rope) = (latent as usize, ROPE as usize);
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    for (r, read) in reads.iter().enumerate() {
        for h in 0..heads {
            let row = r * heads + h;
            let read: Vec<(f32, &[f32])> = (read.iter())
                .map(|&j| {
                    let slot = slot(KEYS, PAGE, at[r].0, j);
                    let key = &keys[slot * rank..][..rank];
                    let score = dot(&q[row * rank..][..rank], key)
                        + dot(&q_pe[row * rope..][..rope], &ropes[slot * rope..][..rope]);
                    ((score * scale).exp(), key)
                })
                .collect();
            let sum: f32 = read.iter().map(|(p, _)| p).sum();
            if selected || window.is_some() {
                let got = f32::from_le_bytes(lse[row * 4..][..4].try_into().unwrap());
                assert!(
                    (got - sum.log2()).abs() < 1e-3,
                    "{got} is not {}",
                    sum.log2()
                );
            }
            for d in 0..rank {
                let held: f32 = read.iter().map(|(p, key)| p * key[d]).sum::<f32>() / sum;
                let got = got[row * rank + d];
                assert!(
                    (got - held).abs() < 6e-3,
                    "{latent} wide, window {window:?}, row {r}, head {h}, {d}: {got} is not {held}"
                );
            }
        }
    }
}

/// The index's pick of the budget's best keys, over whole numbers, so every
/// score is exact and many are equal: an equal score to the earlier key.
fn index_pick(bench: &mut Bench, heads: u32, ratio: u32, repeat: usize) {
    const WIDTH: u32 = 128;
    const PAGE: u32 = 16;
    const HELD: u32 = 1600;
    const BUDGET: u32 = 100;
    let at = [
        (0u32, 60 * ratio as usize),
        (1, 799),
        (0, 100 * ratio as usize - 1),
        (0, 777),
    ];
    let at = at.repeat(repeat);
    let rows = at.len() as u32;
    let mut seed = u64::from(heads);
    let mut whole = |count: u32| -> Vec<f32> {
        plane(&mut seed, count, 3.0)
            .iter()
            .map(|v| v.round())
            .collect()
    };
    let (q, keys) = (whole(rows * heads * WIDTH), whole(HELD * WIDTH));
    let weights: Vec<f32> = whole(rows * heads).iter().map(|w| w + 1.0).collect();
    let pool = pool(bench, &keys, WIDTH, &keys, WIDTH, PAGE);
    let qt = bench.tensor(&bf16_bytes(&q), rows, heads * WIDTH, Dtype::Bf16);
    let wt = bench.tensor(&bf16_bytes(&weights), rows, heads, Dtype::Bf16);
    let positions: Vec<i32> = at.iter().map(|&(_, position)| position as i32).collect();
    let lanes: Vec<i32> = at.iter().map(|&(lane, _)| lane as i32).collect();
    let [at_t, of] =
        [&positions, &lanes].map(|v| bench.tensor(&le(v, i32::to_le_bytes), rows, 1, Dtype::I32));
    let scores = bench.zeroed(rows, HELD / 2, Dtype::F32);
    let picks = bench.zeroed(rows, BUDGET, Dtype::I32);
    bench.fire(|sink| {
        index::topk(
            sink,
            qt,
            Some(wt),
            &pool,
            at_t,
            of,
            scores,
            heads,
            WIDTH,
            BUDGET,
            ratio,
            picks,
        )
        .expect("the index");
    });
    let got = bench.read(picks, 4);
    let width = WIDTH as usize;
    for (r, &(lane, position)) in at.iter().enumerate() {
        let ranked = (position + 1) / ratio as usize;
        let score = |j: usize| -> f32 {
            let slot = slot(HELD, PAGE, lane, (j + 1) * ratio as usize - 1);
            (0..heads as usize)
                .map(|h| {
                    let q = &q[(r * heads as usize + h) * width..][..width];
                    let dot: f32 = q
                        .iter()
                        .zip(&keys[slot * width..])
                        .map(|(a, b)| a * b)
                        .sum();
                    dot.max(0.0) * weights[r * heads as usize + h]
                })
                .sum()
        };
        let mut order: Vec<(f32, usize)> = (0..ranked).map(|j| (score(j), j)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut want: Vec<i32> = (order.iter().take(BUDGET as usize))
            .map(|o| o.1 as i32)
            .collect();
        want.sort_unstable();
        want.resize(BUDGET as usize, -1);
        let got: Vec<i32> = (got[r * BUDGET as usize * 4..][..BUDGET as usize * 4]
            .as_chunks()
            .0)
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        assert_eq!(
            got, want,
            "{heads} heads, a key a {ratio}, row {r} of {ranked} keys"
        );
    }
}

fn mix(bench: &mut Bench, w_transposed: bool) {
    let (rows, heads, n, dim) = (3usize, 7usize, 5usize, 96usize);
    let mut seed = 11;
    let act = plane(&mut seed, (rows * heads * dim) as u32, 2.0);
    let w = plane(&mut seed, (heads * n) as u32, 2.0);
    let shape = if w_transposed { (n, heads) } else { (heads, n) };
    let a = bench.tensor(
        &bf16_bytes(&act),
        rows as u32,
        (heads * dim) as u32,
        Dtype::Bf16,
    );
    let wt = bench.tensor(&bf16_bytes(&w), shape.0 as u32, shape.1 as u32, Dtype::Bf16);
    let y = bench.zeroed(rows as u32, (n * dim) as u32, Dtype::Bf16);
    bench.fire(|sink| {
        let (heads, n, dim) = (heads as u32, n as u32, dim as u32);
        mix_heads::mix_heads(sink, a, wt, heads, n, dim, w_transposed, y).expect("the mix");
    });
    let got = bf16_floats(&bench.read(y, 2));
    for (at, got) in got.iter().enumerate() {
        let (t, o, d) = (at / (n * dim), at / dim % n, at % dim);
        let held: f32 = (0..heads)
            .map(|h| {
                let weight = if w_transposed {
                    w[o * heads + h]
                } else {
                    w[h * n + o]
                };
                weight * act[(t * heads + h) * dim + d]
            })
            .sum();
        assert!(
            (got - held).abs() < 1.6e-2,
            "row {t}, {o}, {d}: {got} is not {held}"
        );
    }
}

fn within(bench: &mut Bench, w_transposed: bool) {
    let (rows, heads, k, n) = (3usize, 7usize, 96usize, 5usize);
    let mut seed = 13;
    let act = plane(&mut seed, (rows * heads * k) as u32, 2.0);
    let w = plane(&mut seed, (heads * n * k) as u32, 2.0);
    let shape = if w_transposed { (n, k) } else { (k, n) };
    let a = bench.tensor(
        &bf16_bytes(&act),
        rows as u32,
        (heads * k) as u32,
        Dtype::Bf16,
    );
    let (tall, wide) = ((heads * shape.0) as u32, shape.1 as u32);
    let wt = bench.tensor(&bf16_bytes(&w), tall, wide, Dtype::Bf16);
    let y = bench.zeroed(rows as u32, (heads * n) as u32, Dtype::Bf16);
    bench.fire(|sink| {
        let (heads, k, n) = (heads as u32, k as u32, n as u32);
        mix_heads::batched_matmul(sink, a, wt, heads, k, n, w_transposed, y).expect("the product");
    });
    let got = bf16_floats(&bench.read(y, 2));
    for (at, got) in got.iter().enumerate() {
        let (t, h, o) = (at / (heads * n), at / n % heads, at % n);
        let held: f32 = (0..k)
            .map(|i| {
                let within = if w_transposed { o * k + i } else { i * n + o };
                w[h * n * k + within] * act[(t * heads + h) * k + i]
            })
            .sum();
        assert!(
            (got - held).abs() < 4e-2,
            "row {t}, head {h}, {o}: {got} is not {held}"
        );
    }
}
