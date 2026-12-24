#![cfg(target_vendor = "apple")]

//! Three kernels held to a host reference: the sigmoid router whose pick is
//! limited to its best groups of experts, the latent attention that reads a
//! window of its rows, and the mix over an attention's heads, its weight
//! stored either way.

use crate::common::{bf16, bf16_bytes, bf16_floats};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::attn::mla;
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
        latent_read(&mut bench, 64, window);
        latent_read(&mut bench, 1024, window);
    }
    for w_transposed in [true, false] {
        mix(&mut bench, w_transposed);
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

fn latent_read(bench: &mut Bench, latent: u32, window: Option<u32>) {
    const HEADS: u32 = 2;
    const ROPE: u32 = 32;
    const PAGE: u32 = 4;
    const KEYS: u32 = 24;
    // The pages in a scattered order, so a slot is found through its table.
    const PAGES: [u32; 6] = [3, 0, 5, 1, 4, 2];
    let positions = [0, 3, 4, 11, 23];
    let rows = positions.len() as u32;
    let mut seed = 7;
    let q = plane(&mut seed, rows * HEADS * latent, 2.0);
    let q_pe = plane(&mut seed, rows * HEADS * ROPE, 2.0);
    let keys = plane(&mut seed, KEYS * latent, 2.0);
    let ropes = plane(&mut seed, KEYS * ROPE, 2.0);
    // Scores of one spread at either width.
    let (scale, heads) = (3.2 / (latent as f32).sqrt(), HEADS as usize);
    let table = |t: &mut Bench, values: &[u32]| {
        t.tensor(
            &le(values, u32::to_le_bytes),
            values.len() as u32,
            1,
            Dtype::U32,
        )
    };
    let pool = KvPool {
        keys: bench.tensor(&bf16_bytes(&keys), KEYS, latent, Dtype::Bf16),
        values: bench.tensor(&bf16_bytes(&ropes), KEYS, ROPE, Dtype::Bf16),
        page_indices: table(bench, &PAGES),
        page_indptr: table(bench, &[0, PAGES.len() as u32]),
        page_size: PAGE as i32,
        seq_stride: u64::from(latent),
        head_stride: u64::from(latent),
        q8: false,
        page_stride: [u64::from(PAGE * latent * 2), u64::from(PAGE * ROPE * 2)],
    };
    let qt = bench.tensor(&bf16_bytes(&q), rows, HEADS * latent, Dtype::Bf16);
    let pt = bench.tensor(&bf16_bytes(&q_pe), rows, HEADS * ROPE, Dtype::Bf16);
    let at = bench.tensor(&le(&positions, i32::to_le_bytes), rows, 1, Dtype::I32);
    let of = bench.zeroed(rows, 1, Dtype::I32);
    let o = bench.zeroed(rows, HEADS * latent, Dtype::Bf16);
    bench.fire(|sink| {
        mla::attention_decode(sink, qt, pt, &pool, window, at, of, HEADS, latent, scale, o)
            .expect("the latent attention");
    });
    let got = bf16_floats(&bench.read(o, 2));
    let (rank, rope) = (latent as usize, ROPE as usize);
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    for (r, &position) in positions.iter().enumerate() {
        let end = position as usize + 1;
        let first = end.saturating_sub(window.map_or(end, |w| w as usize));
        for h in 0..heads {
            let row = r * heads + h;
            let read: Vec<(f32, &[f32])> = (first..end)
                .map(|j| {
                    let slot =
                        PAGES[j / PAGE as usize] as usize * PAGE as usize + j % PAGE as usize;
                    let key = &keys[slot * rank..][..rank];
                    let score = dot(&q[row * rank..][..rank], key)
                        + dot(&q_pe[row * rope..][..rope], &ropes[slot * rope..][..rope]);
                    ((score * scale).exp(), key)
                })
                .collect();
            let sum: f32 = read.iter().map(|(p, _)| p).sum();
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
