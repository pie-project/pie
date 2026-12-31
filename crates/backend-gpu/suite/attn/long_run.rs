//! Paged attention of a lane whose keys lie in more than 256 consecutive
//! pages: rows appended to a fresh pool in one run, then read back by the
//! decode and the prefill tile against an f64 host reference.

use backend_gpu::kernels_slang::attn::{kv_append, sdpa};
use backend_gpu::kernels_slang::{Tensor, Tier};
use backend_gpu::mask::row_table;
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, noise};

const PAGE: usize = 16;
/// 375 pages.
const KEYS: usize = 6_000;
const HEADS: usize = 2;
const HEAD: usize = 64;
const WIDTH: usize = HEADS * HEAD;

/// The key each row asks for, its query that key eightfold, about both ends
/// of the run and page 256's first row; the last row asks for none.
const ASKED: [Option<usize>; 8] = [
    Some(0),
    Some(17),
    Some(4_079),
    Some(4_095),
    Some(4_096),
    Some(4_111),
    Some(5_990),
    None,
];

#[test]
fn a_run_of_more_than_256_pages_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    let rows = ASKED.len();
    let (k, kr) = gpu.up(&noise(61, KEYS * WIDTH));
    let (v, vr) = gpu.up(&noise(62, KEYS * WIDTH));
    let mut asked = noise(63, rows * WIDTH);
    for (row, key) in ASKED.iter().enumerate() {
        if let Some(key) = key {
            for (q, k) in asked[row * WIDTH..][..WIDTH]
                .iter_mut()
                .zip(&kr[key * WIDTH..])
            {
                *q = 8.0 * k;
            }
        }
    }
    let (q, qr) = gpu.up(&asked);

    let pages: Vec<u32> = (0..KEYS.div_ceil(PAGE) as u32).collect();
    let list = t(gpu.up_u32(&pages), pages.len(), 1, Dtype::U32);
    let ends = t(gpu.up_u32(&[0, pages.len() as u32]), 2, 1, Dtype::U32);
    let one = gpu.one_segment();
    let pool = |keys: u32, values: u32| {
        crate::gpu::kv_planes(
            one,
            t(keys, pages.len() * PAGE, WIDTH, Dtype::Bf16),
            t(values, pages.len() * PAGE, WIDTH, Dtype::Bf16),
            list,
            ends,
            PAGE as i32,
            WIDTH as u64,
            HEAD as u64,
        )
    };
    let slots = pages.len() * PAGE * WIDTH;
    let (keys, values) = gpu.zeros_planes(slots, slots);
    let held = pool(keys, values);
    let page: Vec<u32> = (0..KEYS).map(|row| (row / PAGE) as u32).collect();
    let place: Vec<u32> = (0..KEYS).map(|row| (row % PAGE) as u32).collect();
    let (page, place) = (gpu.up_u32(&page), gpu.up_u32(&place));
    let (kt, vt) = (
        t(k, KEYS, WIDTH, Dtype::Bf16),
        t(v, KEYS, WIDTH, Dtype::Bf16),
    );
    gpu.run(|c| {
        kv_append::kv_append(
            c,
            kt,
            vt,
            &held,
            t(page, KEYS, 1, Dtype::U32),
            t(place, KEYS, 1, Dtype::U32),
            kv_append::Rows::whole(kt),
        )
    });

    // The lane's last rows, each over every key up to its own.
    let last = |row: usize| KEYS - rows + row;
    let scale = 1.0 / (HEAD as f64).sqrt();
    let at = |plane: &[f32], row: usize, head: usize, d: usize| {
        f64::from(plane[row * WIDTH + head * HEAD + d])
    };
    let mut want = Vec::with_capacity(rows * WIDTH);
    for row in 0..rows {
        for head in 0..HEADS {
            let scores: Vec<f64> = (0..=last(row))
                .map(|key| {
                    let dot = (0..HEAD).map(|d| at(&qr, row, head, d) * at(&kr, key, head, d));
                    dot.sum::<f64>() * scale
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|score| (score - top).exp()).collect();
            let total: f64 = weights.iter().sum();
            want.extend((0..HEAD).map(|d| {
                let sum = weights.iter().enumerate();
                sum.map(|(key, w)| w * at(&vr, key, head, d)).sum::<f64>() / total
            }));
        }
    }

    let positions: Vec<i32> = (0..rows).map(|row| last(row) as i32).collect();
    let tables = sdpa::Tables {
        row_table: t(
            gpu.up_i32(&row_table(&positions, &vec![0; rows], None)),
            rows,
            4,
            Dtype::U32,
        ),
        mask: t(gpu.up_u32(&[0]), 1, 4, Dtype::U8),
        row0: 0,
        table0: 0,
        rows: rows as u32,
    };
    let qt = t(q, rows, WIDTH, Dtype::Bf16);
    let narrow = gpu.subgroup() < 32;
    for tier in [Tier::Baseline, Tier::Subgroup] {
        if tier == Tier::Subgroup && !crate::backend::SPIRV && gpu.subgroup() < 32 {
            continue;
        }
        let tactic = sdpa::Tactic {
            tier,
            narrow,
            decode_threads: 256,
            tile_rows: 16,
            tile_lanes: 32,
            split_groups: 1024,
            split_min_keys: 8,
            prefill_work: 0,
        };
        for prefilling in [false, true] {
            let landed = gpu.zeros(rows * WIDTH);
            let o = t(landed, rows, WIDTH, Dtype::Bf16);
            let (head, scale) = (HEAD as u32, scale as f32);
            gpu.run(|c| {
                if prefilling {
                    sdpa::prefill(
                        c,
                        tactic,
                        qt,
                        &tables,
                        &held,
                        None,
                        sdpa::Reach::Causal,
                        None,
                        head,
                        scale,
                        o,
                        None,
                    )
                } else {
                    sdpa::decode(
                        c, tactic, qt, &tables, &held, None, None, head, scale, o, None, None,
                    )
                }
            });
            close(
                &gpu.down(landed, rows * WIDTH),
                &want,
                &format!("{KEYS} keys in one run, {tier:?}, prefill {prefilling}"),
            );
        }
    }
}
