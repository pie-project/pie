//! The layout family against host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::lower::stablehlo::gather;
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

/// Each seat's rows pooled wherever the packing laid them: the seats' rows
/// last seat first past two rows of another stream, a lane of none among
/// them and a padding seat after.
#[test]
fn a_seat_s_rows_pool_to_its_first_last_or_mean() {
    let width = 5usize;
    let x = data(9 * width, 3);
    let seats = [[6i32, 9], [6, 6], [5, 6], [2, 5], [0, 0]];
    let mut b = Bench::new();
    let t = b.bf16(9, width as u32, &x);
    let bounds = b.i32(5, 2, seats.as_flattened());
    let poolings = [
        poem_ir::Pooling::First,
        poem_ir::Pooling::Last,
        poem_ir::Pooling::Mean,
    ];
    let ys = poolings.map(|_| b.zeros(Dtype::F32, 5, width as u32));
    if !b
        .run(|ctx| {
            for (pooling, o_y) in poolings.into_iter().zip(ys) {
                backend_xla::lower::lower(ctx, |l| {
                    let x_v = l.read(t)?;
                    let bounds_v = l.read(bounds)?;
                    let v = gather::segment_pool(l.f(), x_v, bounds_v, pooling, o_y.landing())?;
                    l.land(o_y, v)
                })?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    for (pooling, y) in poolings.into_iter().zip(ys) {
        let mut want = vec![0.0f32; 5 * width];
        for (seat, [lo, hi]) in seats.into_iter().enumerate() {
            let rows: Vec<i32> = match pooling {
                _ if lo == hi => continue,
                poem_ir::Pooling::First => vec![lo],
                poem_ir::Pooling::Last => vec![hi - 1],
                poem_ir::Pooling::Mean => (lo..hi).collect(),
            };
            for c in 0..width {
                let sum: f32 = rows.iter().map(|&r| x[r as usize * width + c]).sum();
                want[seat * width + c] = sum / rows.len() as f32;
            }
        }
        assert_close(&b.read_f32(y), &want, 1e-6, 1e-6);
    }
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

/// `gather.split_qkv_padded` against the host's cut: a packed row of query,
/// key and value heads of their own widths, each head landed in a wider
/// head and zero past its width.
#[test]
fn a_padded_head_split_answers_the_host_s_cut() {
    use backend_xla::lower::stablehlo::gather::split_qkv_padded;
    let (rows, qh, kvh, wk, wv, d) = (2usize, 3usize, 1usize, 5usize, 4usize, 8usize);
    let width = (qh + kvh) * wk + kvh * wv;
    let packed: Vec<f32> = (0..rows * width).map(|i| (i as f32) / 4.0).collect();
    let mut b = backend_xla::bench::Bench::new();
    let p = b.f32(rows as u32, width as u32, &packed);
    let q = b.zeros(dtype::Dtype::F32, rows as u32, (qh * d) as u32);
    let k = b.zeros(dtype::Dtype::F32, rows as u32, (kvh * d) as u32);
    let v = b.zeros(dtype::Dtype::F32, rows as u32, (kvh * d) as u32);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let p_v = l.read(p)?;
                let (qv, kv, vv) = split_qkv_padded(
                    l.f(),
                    p_v,
                    [qh as u32, kvh as u32],
                    [wk as u32, wv as u32],
                    d as u32,
                    q.landing(),
                    k.landing(),
                    v.landing(),
                )?;
                l.land(q, qv)?;
                l.land(k, kv)?;
                l.land(v, vv)
            })
        })
        .unwrap()
    {
        return;
    }
    let cut = |base: usize, n: usize, w: usize| {
        let mut out = vec![0.0f32; rows * n * d];
        for t in 0..rows {
            for h in 0..n {
                for c in 0..w {
                    out[t * n * d + h * d + c] = packed[t * width + base + h * w + c];
                }
            }
        }
        out
    };
    backend_xla::bench::assert_close(&b.read_f32(q), &cut(0, qh, wk), 0.0, 0.0);
    backend_xla::bench::assert_close(&b.read_f32(k), &cut(qh * wk, kvh, wk), 0.0, 0.0);
    backend_xla::bench::assert_close(&b.read_f32(v), &cut((qh + kvh) * wk, kvh, wv), 0.0, 0.0);
}

/// A row of `width` values, no two alike and each exact in bf16.
fn apart(width: usize) -> impl Fn(usize) -> f32 {
    move |i| f32::from_bits(((0x0080 + i % width + i / width) as u32) << 16)
}

/// A row's axes land in the order stated, bit for bit; a fifth axis is
/// refused by name.
#[test]
fn a_row_s_axes_land_in_the_order_stated() {
    let cases: [(&[u32], &[u8]); 7] = [
        (&[64, 10], &[1, 0]),
        (&[64, 49], &[1, 0]),
        (&[59, 64], &[1, 0]),
        (&[2, 768], &[1, 0]),
        (&[3, 5], &[1, 0]),
        (&[15, 3, 64], &[1, 0, 2]),
        (&[2, 3, 4, 5], &[3, 1, 0, 2]),
    ];
    let mut b = Bench::new();
    let mut runs = Vec::new();
    for (dims, perm) in cases {
        let width: usize = dims.iter().map(|&d| d as usize).product();
        for rows in [1usize, 3, 33] {
            let x: Vec<f32> = (0..rows * width).map(apart(width)).collect();
            for dtype in [Dtype::F32, Dtype::Bf16] {
                let (r, w) = (rows as u32, width as u32);
                let xt = match dtype {
                    Dtype::F32 => b.f32(r, w, &x),
                    _ => b.bf16(r, w, &x),
                };
                runs.push((dims, perm, x.clone(), xt, b.zeros(dtype, r, w)));
            }
        }
    }
    let five = b.f32(1, 32, &[0.0; 32]);
    if !b
        .run(|ctx| {
            for (dims, perm, _, x, y) in &runs {
                backend_xla::lower::lower(ctx, |l| {
                    let v = l.read(*x)?;
                    let v = gather::transpose(l.f(), v, dims, perm, y.landing())?;
                    l.land(*y, v)
                })?;
            }
            let why = backend_xla::lower::lower(ctx, |l| {
                let v = l.read(five)?;
                gather::transpose(l.f(), v, &[2; 5], &[4, 3, 2, 1, 0], five.landing()).map(drop)
            })
            .expect_err("a row of five axes");
            assert!(why.to_string().contains("gather.transpose"), "{why}");
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    for (dims, perm, x, _, y) in &runs {
        let width: usize = dims.iter().map(|&d| d as usize).product();
        // The step in the source row of each axis of the result.
        let step = |p: u8| -> usize {
            dims[usize::from(p) + 1..]
                .iter()
                .map(|&d| d as usize)
                .product()
        };
        let mut from = vec![0usize];
        for &p in *perm {
            let n = dims[usize::from(p)] as usize;
            from = (from.iter())
                .flat_map(|&at| (0..n).map(move |i| at + i * step(p)))
                .collect();
        }
        let want: Vec<u32> = (x.chunks(width))
            .flat_map(|row| from.iter().map(|&at| row[at].to_bits()))
            .collect();
        let got: Vec<u32> = b.read_f32(*y).iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want, "{dims:?} by {perm:?}, {:?}", y.dtype);
    }
}
