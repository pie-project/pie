//! The layout family against host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::handle::Bank;
use backend_xla::lower::stablehlo::{gather, sampling};
use dtype::Dtype;

fn data(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40503));
            round_bf16(((h >> 8) % 2000) as f32 / 1000.0 - 1.0)
        })
        .collect()
}

fn rows_of(x: &[f32], width: usize, ids: &[i32]) -> Vec<f32> {
    ids.iter()
        .flat_map(|&i| x[i as usize * width..(i as usize + 1) * width].to_vec())
        .collect()
}

#[test]
fn embeds_and_select_answer_the_host() {
    let (vocab, width) = (11u32, 24u32);
    let table = data((vocab * width) as usize, 1);
    let ids = [3, 0, 10, -1, 11, 7];
    let n = ids.len() as u32;
    // Concat: 3 rows x 2 ids.
    let cids = [1, 2, 99, 4, 5, -3];
    // Weighted: 3 rows x 2 taps.
    let wids = [1, 2, 20, 4, 5, 6];
    let ws = [0.25f32, 0.75, 0.5, 0.5, -1.0, 2.0];
    // Select: layer 1 of a 3 x 8 relay.
    let relay = data((4 * 24) as usize, 9);

    let mut b = Bench::new();
    let t = b.bf16(vocab, width, &table);
    let i = b.i32(n, 1, &ids);
    let y = b.zeros(Dtype::Bf16, n, width);
    let ci = b.i32(3, 2, &cids);
    let cy = b.zeros(Dtype::Bf16, 3, 2 * width);
    let wi = b.i32(3, 2, &wids);
    let ww = b.f32(3, 2, &ws);
    let wy = b.zeros(Dtype::Bf16, 3, width);
    let rt = b.bf16(4, 24, &relay);
    let sy = b.zeros(Dtype::Bf16, 3, 8);
    // Shard 1 of a two-rank split of the same table: rows 6..12 (5 real).
    let shard = b.bf16(
        6,
        width,
        &[
            &table[(6 * width) as usize..],
            &vec![0.0; width as usize][..],
        ]
        .concat(),
    );
    let vy = b.zeros(Dtype::Bf16, n, width);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let ids_v = l.read(i)?;
                let table_v = l.read(t)?;
                let o_y = y;
                let v = gather::embed(l.f(), ids_v, table_v, vocab, o_y.landing())?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let ids_v = l.read(ci)?;
                let table_v = l.read(t)?;
                let o_y = cy;
                let v = gather::embed_concat(l.f(), ids_v, table_v, vocab, 1, o_y.landing())?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let table_v = l.read(t)?;
                let ids_v = l.read(wi)?;
                let weights_v = l.read(ww)?;
                let o_y = wy;
                let v =
                    gather::embed_weighted(l.f(), ids_v, weights_v, table_v, vocab, o_y.landing())?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let table_v = l.read(rt)?;
                let o_y = sy;
                let v = gather::slice(l.f(), table_v, 8, 8, o_y.landing())?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let ids_v = l.read(i)?;
                let table_v = l.read(shard)?;
                let o_y = vy;
                let v = gather::embed_vocab_shard(l.f(), ids_v, table_v, 1, o_y.landing())?;
                l.land(o_y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let w = width as usize;
    let guard = |i: i32| if (0..vocab as i32).contains(&i) { i } else { 0 };
    let want: Vec<i32> = ids.iter().map(|&i| guard(i)).collect();
    assert_close(&b.read_f32(y), &rows_of(&table, w, &want), 0.0, 0.0);

    let mut want = Vec::new();
    for &id in &cids {
        if (0..vocab as i32).contains(&id) {
            want.extend_from_slice(&table[id as usize * w..(id as usize + 1) * w]);
        } else {
            want.extend(std::iter::repeat_n(0.0, w));
        }
    }
    assert_close(&b.read_f32(cy), &want, 0.0, 0.0);

    let mut want = vec![0.0f32; 3 * w];
    for r in 0..3 {
        for c in 0..w {
            let mut acc = 0.0f32;
            for tap in 0..2 {
                let id = guard(wids[r * 2 + tap]) as usize;
                acc += ws[r * 2 + tap] * table[id * w + c];
            }
            want[r * w + c] = round_bf16(acc);
        }
    }
    assert_close(&b.read_f32(wy), &want, 1e-6, 1e-2);

    let want: Vec<f32> = (0..3)
        .flat_map(|r| relay[r * 24 + 8..r * 24 + 16].to_vec())
        .collect();
    assert_close(&b.read_f32(sy), &want, 0.0, 0.0);

    let mut want = Vec::new();
    for &id in &ids {
        // Id 11 lands on the band's zero pad row.
        if (6..11).contains(&id) {
            want.extend_from_slice(&table[id as usize * w..(id as usize + 1) * w]);
        } else {
            want.extend(std::iter::repeat_n(0.0, w));
        }
    }
    assert_close(&b.read_f32(vy), &want, 0.0, 0.0);
}

/// Packs `codes` (each < 2^bits) LSB-first into little-endian bytes.
fn pack(codes: &[u32], bits: u32) -> Vec<u8> {
    let per = 8 / bits;
    codes
        .chunks(per as usize)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u8, |acc, (i, &v)| acc | ((v as u8) << (i as u32 * bits)))
        })
        .collect()
}

#[test]
fn affine_embeds_decode_their_rows() {
    let (vocab, width, group) = (7u32, 128u32, 32u32);
    let groups = width / group;
    let mut b = Bench::new();
    let make = |b: &mut Bench, bits: u32, words: bool, seed: u32| -> (Bank, Vec<f32>) {
        let codes: Vec<u32> = (0..vocab * width)
            .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(seed) >> 7) % (1 << bits))
            .collect();
        let scales = data((vocab * groups) as usize, seed + 1)
            .iter()
            .map(|s| round_bf16(s * 0.1))
            .collect::<Vec<_>>();
        let biases = data((vocab * groups) as usize, seed + 2);
        let bytes = pack(&codes, bits);
        let plane = if words {
            let w: Vec<u32> = bytes
                .chunks(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            b.u32(vocab, width * bits / 32, &w)
        } else {
            b.u8(vocab, width * bits / 8, &bytes)
        };
        let bank = Bank {
            codes: plane,
            scales: b.bf16(vocab, groups, &scales),
            biases: Some(b.bf16(vocab, groups, &biases)),
            group,
            bits,
        };
        let full: Vec<f32> = (0..(vocab * width) as usize)
            .map(|i| {
                let g = i / group as usize;
                round_bf16(scales[g] * codes[i] as f32 + biases[g])
            })
            .collect();
        (bank, full)
    };
    let (b4, full4) = make(&mut b, 4, true, 3);
    let (b2, full2) = make(&mut b, 2, false, 5);
    let ids = [6, 0, 9, 2, -1];
    let i = b.i32(5, 1, &ids);
    let y = b.zeros(Dtype::Bf16, 5, width);
    let cids = [1, 3, 5, 7];
    let ci = b.i32(2, 2, &cids);
    let cy = b.zeros(Dtype::Bf16, 2, 2 * width);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let ids_v = l.read(i)?;
                let table_v = l.bank(b4)?;
                let o_y = y;
                let v = gather::embed_gather_mb_4bit(l.f(), ids_v, table_v, vocab, o_y.landing())?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let ids_v = l.read(ci)?;
                let table_v = l.bank(b2)?;
                let o_y = cy;
                let v = gather::embed_concat_mb_4bit(l.f(), ids_v, table_v, vocab, o_y.landing())?;
                l.land(o_y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let w = width as usize;
    let rows = |full: &[f32], ids: &[i32]| -> Vec<f32> {
        ids.iter()
            .flat_map(|&id| {
                if (0..vocab as i32).contains(&id) {
                    full[id as usize * w..(id as usize + 1) * w].to_vec()
                } else {
                    vec![0.0; w]
                }
            })
            .collect()
    };
    assert_close(&b.read_f32(y), &rows(&full4, &ids), 1e-6, 1e-2);
    assert_close(&b.read_f32(cy), &rows(&full2, &cids), 1e-6, 1e-2);
}

/// A table landed folded (`[V/f, f·row]` bytes, scales and biases each by
/// their own `f`, as backend-xla lands a gather-only table) reads the rows
/// it unfolds to.
#[test]
fn a_folded_affine_table_reads_its_rows() {
    let (rows, fold, width, group, bits) = (12u32, 4u32, 128u32, 64u32, 4u32);
    let groups = width / group;
    let vocab = 11; // the last stored row is padding past the vocabulary
    let codes: Vec<u32> = (0..rows * width)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 9) % (1 << bits))
        .collect();
    let scales: Vec<f32> = data((rows * groups) as usize, 7)
        .iter()
        .map(|s| round_bf16(s * 0.1))
        .collect();
    let biases = data((rows * groups) as usize, 8);
    let mut b = Bench::new();
    let bank = Bank {
        codes: b.u8(rows / fold, fold * width * bits / 8, &pack(&codes, bits)),
        // Each plane folds by its own factor.
        scales: b.bf16(rows / 2, 2 * groups, &scales),
        biases: Some(b.bf16(rows / fold, fold * groups, &biases)),
        group,
        bits,
    };
    let ids = [10, 0, 5, 11, 3, -2, 7];
    let i = b.i32(ids.len() as u32, 1, &ids);
    let y = b.zeros(Dtype::Bf16, ids.len() as u32, width);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let ids_v = l.read(i)?;
                let table_v = l.bank(bank)?;
                let o_y = y;
                let v = gather::embed_gather_mb_4bit(l.f(), ids_v, table_v, vocab, o_y.landing())?;
                l.land(o_y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let w = width as usize;
    let want: Vec<f32> = ids
        .iter()
        .flat_map(|&id| {
            if (0..vocab as i32).contains(&id) {
                (0..w)
                    .map(|c| {
                        let at = id as usize * w + c;
                        let g = at / group as usize;
                        round_bf16(scales[g] * codes[at] as f32 + biases[g])
                    })
                    .collect()
            } else {
                vec![0.0; w]
            }
        })
        .collect();
    assert_close(&b.read_f32(y), &want, 1e-6, 1e-2);
}

#[test]
fn splits_cut_where_they_state() {
    let rows = 3u32;
    let (qw, kw) = (12u32, 6u32);
    let packed = data((rows * (qw + 2 * kw)) as usize, 1);
    let (hd, heads) = (6u32, 3u32);
    let qg = data((rows * 2 * hd * heads) as usize, 2);
    let lr = data((rows * 10) as usize, 3);
    let mut b = Bench::new();
    let p = b.bf16(rows, qw + 2 * kw, &packed);
    let q = b.zeros(Dtype::Bf16, rows, qw);
    let k = b.zeros(Dtype::Bf16, rows, kw);
    let v = b.zeros(Dtype::Bf16, rows, kw);
    let g_in = b.bf16(rows, 2 * hd * heads, &qg);
    let gq = b.zeros(Dtype::Bf16, rows, hd * heads);
    let gg = b.zeros(Dtype::Bf16, rows, hd * heads);
    let x = b.f32(rows, 10, &lr);
    let l = b.zeros(Dtype::F32, rows, 4);
    let r = b.zeros(Dtype::F32, rows, 6);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let packed_v = l.read(p)?;
                let o_q = q;
                let o_k = k;
                let o_v = v;
                let (v0, v1, v2) = gather::split_qkv(
                    l.f(),
                    packed_v,
                    qw,
                    kw,
                    o_q.landing(),
                    o_k.landing(),
                    o_v.landing(),
                )?;
                l.land(o_q, v0)?;
                l.land(o_k, v1)?;
                l.land(o_v, v2)?;
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let packed_v = l.read(g_in)?;
                let o_q = gq;
                let o_gate = gg;
                let (v0, v1) =
                    gather::split_q_gate(l.f(), packed_v, hd, o_q.landing(), o_gate.landing())?;
                l.land(o_q, v0)?;
                l.land(o_gate, v1)?;
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |lw| {
                let x_v = lw.read(x)?;
                let o_left = l;
                let o_right = r;
                let (v0, v1) =
                    gather::split_rows(lw.f(), x_v, 4, o_left.landing(), o_right.landing())?;
                lw.land(o_left, v0)?;
                lw.land(o_right, v1)?;
                Ok(())
            })
        })
        .unwrap()
    {
        return;
    }
    let cut = |x: &[f32], width: usize, lo: usize, hi: usize| -> Vec<f32> {
        x.chunks(width)
            .flat_map(|row| row[lo..hi].to_vec())
            .collect()
    };
    let pw = (qw + 2 * kw) as usize;
    let (qw, kw) = (qw as usize, kw as usize);
    assert_close(&b.read_f32(q), &cut(&packed, pw, 0, qw), 0.0, 0.0);
    assert_close(&b.read_f32(k), &cut(&packed, pw, qw, qw + kw), 0.0, 0.0);
    assert_close(&b.read_f32(v), &cut(&packed, pw, qw + kw, pw), 0.0, 0.0);
    let hd = hd as usize;
    assert_close(&b.read_f32(gq), &cut(&qg, 2 * hd, 0, hd), 0.0, 0.0);
    assert_close(&b.read_f32(gg), &cut(&qg, 2 * hd, hd, 2 * hd), 0.0, 0.0);
    assert_close(&b.read_f32(l), &cut(&lr, 10, 0, 4), 0.0, 0.0);
    assert_close(&b.read_f32(r), &cut(&lr, 10, 4, 10), 0.0, 0.0);
}

#[test]
fn row_moves_gather_scatter_and_permute() {
    let width = 5usize;
    let wide = data(7 * width, 1);
    let tight = data(3 * width, 2);
    let mut b = Bench::new();
    let w = b.bf16(7, width as u32, &wide);
    let gi = b.i32(3, 1, &[6, 0, 3]);
    let g = b.zeros(Dtype::Bf16, 3, width as u32);
    let t = b.bf16(3, width as u32, &tight);
    let si = b.i32(3, 1, &[4, 99, 1]);
    let s = b.bf16(7, width as u32, &wide);
    let li = b.i32(3, 1, &[-1, 2, 5]);
    let live = b.bf16(7, width as u32, &wide);
    let pi = b.i32(4, 1, &[2, 5, 0, 1]);
    let pk = b.zeros(Dtype::Bf16, 3, width as u32);
    let un = b.bf16(7, width as u32, &wide);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let index_v = l.read(gi)?;
                let wide_v = l.read(w)?;
                let o_tight = g;
                let v = gather::gather_rows(l.f(), wide_v, index_v, o_tight.landing())?;
                l.land(o_tight, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let index_v = l.read(si)?;
                let tight_v = l.read(t)?;
                let wide_v = l.read(s)?;
                let o_wide = s;
                let v = gather::scatter_rows(l.f(), tight_v, index_v, wide_v)?;
                l.land(o_wide, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let routes_v = l.read(li)?;
                let src_v = l.read(t)?;
                let y_v = l.read(live)?;
                let o_y = live;
                let v = gather::scatter_live_rows(l.f(), src_v, routes_v, y_v)?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let perm_v = l.read(pi)?;
                let x_v = l.read(w)?;
                let o_y = pk;
                let v = gather::pack_rows(l.f(), x_v, perm_v, o_y.landing())?;
                l.land(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let perm_v = l.read(pi)?;
                let x_v = l.read(t)?;
                let y_v = l.read(un)?;
                let o_y = un;
                let v = gather::unpack_rows(l.f(), x_v, perm_v, y_v)?;
                l.land(o_y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    assert_close(&b.read_f32(g), &rows_of(&wide, width, &[6, 0, 3]), 0.0, 0.0);
    let scattered = |routes: &[i32]| {
        let mut out = wide.clone();
        for (i, &r) in routes.iter().enumerate() {
            if (0..7).contains(&r) {
                out[r as usize * width..(r as usize + 1) * width]
                    .copy_from_slice(&tight[i * width..(i + 1) * width]);
            }
        }
        out
    };
    assert_close(&b.read_f32(s), &scattered(&[4, 99, 1]), 0.0, 0.0);
    assert_close(&b.read_f32(live), &scattered(&[-1, 2, 5]), 0.0, 0.0);
    assert_close(
        &b.read_f32(pk),
        &rows_of(&wide, width, &[2, 5, 0]),
        0.0,
        0.0,
    );
    assert_close(&b.read_f32(un), &scattered(&[2, 5, 0]), 0.0, 0.0);
}

#[test]
fn folds_pool_and_merge_blocks_of_rows() {
    let (side, width) = (2u32, 6usize);
    // 9 rows: two whole 4-row blocks and one row left over.
    let x = data(9 * width, 4);
    let mut b = Bench::new();
    let xs = b.bf16(9, width as u32, &x);
    let tail = data(3 * width, 5);
    let pool = b.bf16(3, width as u32, &tail);
    let merge = b.zeros(Dtype::Bf16, 2, 4 * width as u32);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(xs)?;
                let o_y = pool;
                let v = gather::pool_rows(l.f(), x_v, side, o_y.landing())?;
                l.land_head(o_y, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(xs)?;
                let o_y = merge;
                let v = gather::merge_rows(l.f(), x_v, side, o_y.landing())?;
                l.land_head(o_y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let mut want = tail.clone();
    for o in 0..2 {
        for c in 0..width {
            let s: f32 = (0..4).map(|r| x[(o * 4 + r) * width + c]).sum();
            want[o * width + c] = round_bf16(s * 0.25);
        }
    }
    assert_close(&b.read_f32(pool), &want, 0.0, 0.0);
    assert_close(&b.read_f32(merge), &x[..8 * width], 0.0, 0.0);
}

/// Each lane's rows pooled to one f32 row: an empty lane between two, and
/// one of a single row. Held to the sums written out below.
#[test]
fn a_segment_pool_answers_the_reference() {
    pool_lanes(|_| {});
}

/// A NaN in one lane's rows and an infinity in another's stay in those two:
/// a lane beside them, and the empty one, pool as they would alone.
#[test]
fn a_segment_pool_keeps_a_lane_s_nan_to_itself() {
    pool_lanes(|x| {
        // Lane 0's middle row, which its mean alone reads, and lane 3's last.
        x[POOL_WIDTH + 2] = f32::NAN;
        x[9 * POOL_WIDTH + 4] = f32::INFINITY;
    });
}

const POOL_WIDTH: usize = 6;

fn pool_lanes(edit: impl FnOnce(&mut [f32])) {
    let width = POOL_WIDTH;
    let lanes = [3usize, 0, 1, 6];
    let rows: usize = lanes.iter().sum();
    let mut x = data(rows * width, 6);
    edit(&mut x);
    let csr: Vec<i32> = lanes
        .iter()
        .scan(0i32, |at, n| {
            let was = *at;
            *at += *n as i32;
            Some(was)
        })
        .chain(std::iter::once(rows as i32))
        .collect();
    let mut b = Bench::new();
    let xs = b.bf16(rows as u32, width as u32, &x);
    let cs = b.i32(csr.len() as u32, 1, &csr);
    let outs: Vec<_> = [
        poem_ir::Pooling::First,
        poem_ir::Pooling::Last,
        poem_ir::Pooling::Mean,
    ]
    .map(|p| (p, b.zeros(Dtype::F32, lanes.len() as u32, width as u32)))
    .to_vec();
    if !b
        .run(|ctx| {
            for (pooling, o_y) in &outs {
                backend_xla::lower::lower(ctx, |l| {
                    let x_v = l.read(xs)?;
                    let c_v = l.read(cs)?;
                    let v = gather::segment_pool(l.f(), x_v, c_v, *pooling, o_y.landing())?;
                    l.land_head(*o_y, v)
                })?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    for (pooling, o_y) in &outs {
        let mut want = vec![0.0f32; lanes.len() * width];
        for (l, o) in want.chunks_exact_mut(width).enumerate() {
            let (lo, hi) = (csr[l] as usize, csr[l + 1] as usize);
            if hi <= lo {
                continue;
            }
            for (c, o) in o.iter_mut().enumerate() {
                let row = |r: usize| x[r * width + c];
                *o = match pooling {
                    poem_ir::Pooling::First => row(lo),
                    poem_ir::Pooling::Last => row(hi - 1),
                    poem_ir::Pooling::Mean => (lo..hi).map(row).sum::<f32>() / (hi - lo) as f32,
                };
            }
        }
        let got = b.read_f32(*o_y);
        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
            let (lane, col) = (at / width, at % width);
            assert!(
                (g.is_nan() && w.is_nan()) || g == w || (g - w).abs() <= 1e-6,
                "{pooling:?}: lane {lane} column {col} is {g}, not {w}"
            );
        }
    }
}

/// `(byte / 255 - mean[ch]) / std[ch]` laid out channel- or pixel-major,
/// the frame repeated `temporal` times.
fn pixels_ref(
    x: &[u8],
    patch: usize,
    mean: [f32; 3],
    std: [f32; 3],
    channel_major: bool,
    temporal: usize,
) -> Vec<f32> {
    let (px, in_width) = (patch * patch, 3 * patch * patch);
    let width = temporal * in_width;
    x.chunks(in_width)
        .flat_map(|row| {
            (0..width).map(move |c| {
                let (ch, at) = if channel_major {
                    let ch = c / (temporal * px);
                    (ch, (c % px) * 3 + ch)
                } else {
                    let k = c % in_width;
                    (k % 3, k)
                };
                round_bf16((f32::from(row[at]) / 255.0 - mean[ch]) / std[ch])
            })
        })
        .collect()
}

/// Bilinear (4) or axes (2) taps of each patch over a `side`-wide table.
fn taps_ref(
    positions: &[i32],
    grids: &[i32],
    segments: &[i32],
    bilinear: bool,
    side: i32,
) -> (Vec<i32>, Vec<f32>) {
    let axis = |index: i32, size: i32| -> ([i32; 2], [f32; 2]) {
        let src = index as f32 * (side - 1) as f32 / (size - 1).max(1) as f32;
        let fl = src.floor();
        let mut taps = [0; 2];
        let mut w = [0.0; 2];
        for t in 0..2 {
            taps[t] = (fl as i32 + t as i32).clamp(0, side - 1);
            w[t] = (1.0 - (src - fl - t as f32).abs()).max(0.0);
        }
        (taps, w)
    };
    let (mut ids, mut weights) = (Vec::new(), Vec::new());
    for (n, p) in positions.chunks(3).enumerate() {
        let (row, col) = (p[1], p[2]);
        if !bilinear {
            ids.extend([col.min(side - 1), side + row.min(side - 1)]);
            weights.extend([1.0, 1.0]);
            continue;
        }
        let image = segments[..segments.len() - 1]
            .iter()
            .rposition(|&s| s <= n as i32)
            .unwrap_or(0);
        let (ht, hw) = axis(row, grids[image * 3 + 1]);
        let (wt, ww) = axis(col, grids[image * 3 + 2]);
        for a in 0..2 {
            for b in 0..2 {
                ids.push(ht[a] * side + wt[b]);
                weights.push(hw[a] * ww[b]);
            }
        }
    }
    (ids, weights)
}

#[test]
fn pixels_and_grid_taps_answer_the_host() {
    let patch = 2u32;
    let in_width = 3 * patch * patch;
    // Two images: a 2 x 2 patch grid and a 1 x 3 one, seven patch rows.
    let grids = [1, 2, 2, 1, 1, 3];
    let segments = [0, 4, 7];
    let positions = [
        0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 2,
    ];
    let n = 7u32;
    let bytes: Vec<u8> = (0..n * in_width)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect();
    let (mean, std) = ([0.5f32, 0.4, 0.3], [0.5f32, 0.25, 0.2]);
    let side = 4u32;

    let mut b = Bench::new();
    let x = b.u8(n, in_width, &bytes);
    // One spare row past the patches stays as it was.
    let chw = b.zeros(Dtype::Bf16, n + 1, 2 * in_width);
    let hwc = b.zeros(Dtype::Bf16, n, in_width);
    let pos = b.i32(n, 3, &positions);
    let grid = b.i32(2, 3, &grids);
    let seg = b.i32(3, 1, &segments);
    let bi = b.zeros(Dtype::I32, n, 4);
    let bw = b.zeros(Dtype::F32, n, 4);
    let ai = b.zeros(Dtype::I32, n, 2);
    let aw = b.zeros(Dtype::F32, n, 2);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let o_y = chw;
                if let Some(v) =
                    gather::pixels(l.f(), x_v, patch, mean, std, true, 2, o_y.landing())?
                {
                    l.land_head(o_y, v)?;
                }
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let o_y = hwc;
                if let Some(v) =
                    gather::pixels(l.f(), x_v, patch, mean, std, false, 1, o_y.landing())?
                {
                    l.land_head(o_y, v)?;
                }
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let positions_v = l.read(pos)?;
                let segments_v = l.read(seg)?;
                let bilinear = Some(gather::Bilinear {
                    segments: segments_v,
                    grids: l.read(grid)?,
                });
                let o_ids = bi;
                let o_weights = bw;
                if let Some((v0, v1)) = gather::grid_taps(
                    l.f(),
                    positions_v,
                    grid,
                    seg,
                    bilinear,
                    side,
                    o_ids.landing(),
                    o_weights.landing(),
                )? {
                    l.land_head(o_ids, v0)?;
                    l.land_head(o_weights, v1)?;
                }
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let positions_v = l.read(pos)?;
                let bilinear = None;
                let o_ids = ai;
                let o_weights = aw;
                if let Some((v0, v1)) = gather::grid_taps(
                    l.f(),
                    positions_v,
                    grid,
                    seg,
                    bilinear,
                    side,
                    o_ids.landing(),
                    o_weights.landing(),
                )? {
                    l.land_head(o_ids, v0)?;
                    l.land_head(o_weights, v1)?;
                }
                Ok(())
            })
        })
        .unwrap()
    {
        return;
    }
    let p = patch as usize;
    let mut want = pixels_ref(&bytes, p, mean, std, true, 2);
    want.extend(std::iter::repeat_n(0.0, 2 * in_width as usize));
    assert_close(&b.read_f32(chw), &want, 1e-6, 1e-2);
    let want = pixels_ref(&bytes, p, mean, std, false, 1);
    assert_close(&b.read_f32(hwc), &want, 1e-6, 1e-2);

    let (ids, weights) = taps_ref(&positions, &grids, &segments, true, side as i32);
    assert_eq!(b.read_i32(bi), ids);
    assert_close(&b.read_f32(bw), &weights, 1e-6, 1e-6);
    let (ids, weights) = taps_ref(&positions, &grids, &segments, false, side as i32);
    assert_eq!(b.read_i32(ai), ids);
    assert_close(&b.read_f32(aw), &weights, 0.0, 0.0);
}

fn top(row: &[f32], k: usize) -> Vec<(f32, i32)> {
    let mut idx: Vec<usize> = (0..row.len()).filter(|&i| !row[i].is_nan()).collect();
    idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
    let mut out: Vec<(f32, i32)> = idx.iter().take(k).map(|&i| (row[i], i as i32)).collect();
    out.resize(k, (0.0, 0));
    out
}

#[test]
fn argmax_and_topk_rank_rows_lowest_index_first() {
    let width = 37usize;
    let mut x = data(4 * width, 6);
    // Row 0: a tie at the max; row 1: NaN everywhere but two; row 2: all NaN;
    // row 3: -inf alone after NaN.
    x[5] = 2.0;
    x[30] = 2.0;
    for c in 0..width {
        x[width + c] = f32::NAN;
        x[2 * width + c] = f32::NAN;
        x[3 * width + c] = if c == 0 { f32::NAN } else { f32::NEG_INFINITY };
    }
    x[width + 9] = -0.5;
    x[width + 20] = 0.5;
    let x2 = data(4 * width, 7);
    let mut b = Bench::new();
    let xs = b.f32(4, width as u32, &x);
    let xb = b.bf16(4, width as u32, &x2);
    let y = b.i32(4, 2, &[-7; 8]);
    let k = 3u32;
    let tv = b.zeros(Dtype::F32, 4, k);
    let ti = b.zeros(Dtype::I32, 4, k);
    let bv = b.zeros(Dtype::F32, 4, k);
    let bi = b.zeros(Dtype::I32, 4, k);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(xs)?;
                let o_y = y;
                let v = sampling::argmax(l.f(), x_v, 0, o_y.landing())?;
                l.land_column(o_y, 0, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(xb)?;
                let o_y = y;
                let v = sampling::argmax(l.f(), x_v, 1, o_y.landing())?;
                l.land_column(o_y, 1, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(xs)?;
                let o_values = tv;
                let o_indices = ti;
                let (v0, v1) =
                    sampling::topk(l.f(), x_v, k, o_values.landing(), o_indices.landing())?;
                l.land(o_values, v0)?;
                l.land(o_indices, v1)?;
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(xb)?;
                let o_values = bv;
                let o_indices = bi;
                let (v0, v1) =
                    sampling::topk(l.f(), x_v, k, o_values.landing(), o_indices.landing())?;
                l.land(o_values, v0)?;
                l.land(o_indices, v1)?;
                Ok(())
            })
        })
        .unwrap()
    {
        return;
    }
    let mut want_y = Vec::new();
    let (mut wv, mut wi, mut wbv, mut wbi) = (vec![], vec![], vec![], vec![]);
    for r in 0..4 {
        let row = &x[r * width..(r + 1) * width];
        let rb = &x2[r * width..(r + 1) * width];
        want_y.push(top(row, 1)[0].1);
        want_y.push(top(rb, 1)[0].1);
        for (v, i) in top(row, k as usize) {
            wv.push(v);
            wi.push(i);
        }
        for (v, i) in top(rb, k as usize) {
            wbv.push(v);
            wbi.push(i);
        }
    }
    assert_eq!(b.read_i32(y), want_y);
    assert_eq!(b.read_i32(ti), wi);
    assert_eq!(b.read_i32(bi), wbi);
    assert_eq!(b.read_f32(tv), wv);
    assert_eq!(b.read_f32(bv), wbv);
}
