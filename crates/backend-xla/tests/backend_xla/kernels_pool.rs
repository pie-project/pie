//! The compressed-attention (pool) family against host references.

use crate::common::host::{CELLS, Rng, cell, kv_pool};
use backend_xla::bench::{Bench, assert_close};
use backend_xla::lower::attn::pool;
use dtype::Dtype;

#[test]
fn pooled_readers_attend_over_closed_blocks() {
    let (hd, heads, ratio) = (8usize, 3usize, 2usize);
    let mut rng = Rng(9);
    // kv_append: entries land at their boundary cells.
    let entries = rng.bf16s(4 * hd, 1.0);
    let bpos = [1i32, -1, 5, 3];
    let breq = [0i32, 0, 1, 1];
    let keys0 = rng.bf16s(CELLS * hd, 1.0);
    let mut b = Bench::new();
    let et = b.bf16(4, hd as u32, &entries);
    let bp = b.i32(4, 1, &bpos);
    let br = b.i32(4, 1, &breq);
    let keys = b.bf16(CELLS as u32, hd as u32, &keys0);
    let _wp = b.u32(4, 1, &[0; 4]);
    let pages = kv_pool(&mut b, keys);
    if !b
        // A bound of 4 rows a block: three of the four rows filed, compacted.
        .run(|ctx| pool::kv_append(ctx, et, bp, br, &pages, 4))
        .unwrap()
    {
        return;
    }
    let mut want = keys0.clone();
    for r in 0..4 {
        if bpos[r] >= 0 {
            let c = cell(breq[r] as usize, bpos[r] as usize);
            want[c * hd..(c + 1) * hd].copy_from_slice(&entries[r * hd..(r + 1) * hd]);
        }
    }
    assert_close(&b.read_f32(keys), &want, 0.0, 0.0);

    // Readers: five query rows over the two requests' closed blocks.
    let rows = 5usize;
    let positions = [0i32, 4, 11, 1, 7];
    let reqs = [0i32, 0, 0, 1, 1];
    let q = rng.bf16s(rows * heads * hd, 1.0);
    let top_k = 3usize;
    let selection = [0i32, 2, -1, 1, 5, 0, 3, 4, 1, 0, 0, 0, 2, -1, 1];
    let scale = 0.4f32;
    for selected in [false, true] {
        let mut b = Bench::new();
        let qt = b.bf16(rows as u32, (heads * hd) as u32, &q);
        let pt = b.i32(rows as u32, 1, &positions);
        let rt = b.i32(rows as u32, 1, &reqs);
        let st = b.i32(rows as u32, top_k as u32, &selection);
        let keys = b.bf16(CELLS as u32, hd as u32, &keys0);
        let o = b.zeros(Dtype::Bf16, rows as u32, (heads * hd) as u32);
        let lse = b.zeros(Dtype::F32, rows as u32, heads as u32);
        let pages = kv_pool(&mut b, keys);
        b.run(|ctx| {
            use backend_xla::lower::stablehlo::attn::pool as call;
            let c = if selected {
                call::attention_lse_selected(
                    qt,
                    pt,
                    rt,
                    st,
                    &pages,
                    ratio as u32,
                    top_k as u32,
                    heads as u32,
                    hd as u32,
                    scale,
                    o,
                    lse,
                )?
            } else {
                call::attention_lse(
                    qt,
                    pt,
                    rt,
                    &pages,
                    ratio as u32,
                    heads as u32,
                    hd as u32,
                    scale,
                    o,
                    lse,
                )?
            };
            pool::lse(ctx, c, pages)
        })
        .unwrap();
        let (go, gl) = (b.read_f32(o), b.read_f32(lse));
        for r in 0..rows {
            let visible = (positions[r] + 1) / ratio as i32;
            let ids: Vec<i32> = if selected {
                selection[r * top_k..(r + 1) * top_k]
                    .iter()
                    .copied()
                    .filter(|&c| c >= 0 && c < visible)
                    .collect()
            } else {
                (0..visible).collect()
            };
            for h in 0..heads {
                let qh = &q[(r * heads + h) * hd..(r * heads + h + 1) * hd];
                let ks: Vec<&[f32]> = ids
                    .iter()
                    .map(|&c| {
                        let at = cell(reqs[r] as usize, (c as usize + 1) * ratio - 1);
                        &keys0[at * hd..(at + 1) * hd]
                    })
                    .collect();
                let s: Vec<f32> = ks
                    .iter()
                    .map(|k| k.iter().zip(qh).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .collect();
                let at = (r * heads + h) * hd;
                if s.is_empty() {
                    assert_eq!(gl[r * heads + h], f32::NEG_INFINITY);
                    assert_close(&go[at..at + hd], &vec![0.0; hd], 0.0, 0.0);
                    continue;
                }
                let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = s.iter().map(|v| (v - m).exp()).sum();
                let want: Vec<f32> = (0..hd)
                    .map(|d| {
                        s.iter()
                            .zip(&ks)
                            .map(|(v, k)| (v - m).exp() * k[d])
                            .sum::<f32>()
                            / z
                    })
                    .collect();
                assert_close(&go[at..at + hd], &want, 1e-2, 1e-2);
                let lw = (z.ln() + m) * std::f32::consts::LOG2_E;
                assert_close(&gl[r * heads + h..r * heads + h + 1], &[lw], 1e-4, 1e-4);
            }
        }
    }
}
