//! The embedding lookups on the first device against an f64 host
//! reference: a bf16 table by id (out-of-range ids read row 0), rows side by
//! side (out of range lands zeros), weighted taps, and affine-quantized
//! banks.

use crate::gpu::{Gpu, close, noise};
use backend_gpu::kernels_slang::{Bank, Tensor};
use poem_ir::Dtype;

const VOCAB: usize = 10;

/// A small deterministic stream of 32-bit words.
fn words(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 16) as u32
        })
        .collect()
}

#[test]
fn the_embeddings_answer_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let sb = |b: Bank| backend_gpu::kernels_slang::Bank {
        codes: b.codes,
        scales: b.scales,
        biases: b.biases,
        group: b.group,
        bits: b.bits,
    };
    let hidden = 128usize;
    let (tbuf, tr) = gpu.up(&noise(5, VOCAB * hidden));
    let tr = tr.as_slice();
    let table = Tensor::new(tbuf, VOCAB as u32, hidden as u32, Dtype::Bf16);
    let row = |id: i32| -> &[f32] { &tr[id as usize * hidden..][..hidden] };

    // By id; 12 and -1 are out of range.
    let idv = [3i32, 0, 9, 12, -1, 7];
    let ids = gpu.up_i32(&idv);
    let n = idv.len();
    let it = Tensor::new(ids, n as u32, 1, Dtype::I32);
    let yt = |buf: u32, rows: usize, width: usize| {
        Tensor::new(buf, rows as u32, width as u32, Dtype::Bf16)
    };
    let want: Vec<f64> = idv
        .iter()
        .flat_map(|&i| {
            row(if (0..VOCAB as i32).contains(&i) { i } else { 0 })
                .iter()
                .map(|v| f64::from(*v))
        })
        .collect();
    let y = gpu.zeros(n * hidden);
    gpu.run(|c| {
        backend_gpu::kernels_slang::gather::embed::embed(
            c,
            it,
            table,
            VOCAB as u32,
            yt(y, n, hidden),
            backend_gpu::kernels_slang::ssm::RowSpan::whole(yt(y, n, hidden)),
        )
    });
    close(&gpu.down(y, n * hidden), &want, "embed");

    // Side by side: three ids a row.
    let cat = Tensor::new(ids, 2, 3, Dtype::I32);
    let want: Vec<f64> = idv
        .iter()
        .flat_map(|&i| {
            let inside = (0..VOCAB as i32).contains(&i);
            (0..hidden).map(move |c| {
                if inside {
                    f64::from(tr[i as usize * hidden + c])
                } else {
                    0.0
                }
            })
        })
        .collect();
    let y = gpu.zeros(n * hidden);
    gpu.run(|c| {
        backend_gpu::kernels_slang::gather::embed::embed_concat(
            c,
            cat,
            table,
            VOCAB as u32,
            yt(y, 2, 3 * hidden),
            backend_gpu::kernels_slang::ssm::RowSpan::whole(yt(y, 2, 3 * hidden)),
        )
    });
    close(&gpu.down(y, n * hidden), &want, "embed concat");

    // Weighted: two rows of three taps.
    let wv = [0.5f32, 0.25, 0.25, 1.0, -0.5, 2.0];
    let weights = gpu.up_f32(&wv);
    let wt = Tensor::new(weights, 2, 3, Dtype::F32);
    let want: Vec<f64> = (0..2)
        .flat_map(|r| {
            let (idv, wv, tr) = (&idv, &wv, &tr);
            (0..hidden).map(move |c| {
                (0..3)
                    .map(|t| {
                        let i = idv[r * 3 + t];
                        let at = if (0..VOCAB as i32).contains(&i) {
                            i as usize
                        } else {
                            0
                        };
                        f64::from(wv[r * 3 + t]) * f64::from(tr[at * hidden + c])
                    })
                    .sum::<f64>()
            })
        })
        .collect();
    let y = gpu.zeros(2 * hidden);
    gpu.run(|c| {
        backend_gpu::kernels_slang::gather::embed::embed_weighted(
            c,
            cat,
            wt,
            table,
            VOCAB as u32,
            yt(y, 2, hidden),
            backend_gpu::kernels_slang::ssm::RowSpan::whole(yt(y, 2, hidden)),
        )
    });
    close(&gpu.down(y, 2 * hidden), &want, "embed weighted");

    // Affine banks, by id and side by side.
    for (group, bits) in [(32usize, 4usize), (64, 8), (128, 2)] {
        let per_word = 32 / bits;
        let codes = gpu.up_u32(&words(
            group as u64 + bits as u64,
            VOCAB * hidden / per_word,
        ));
        let cv = words(group as u64 + bits as u64, VOCAB * hidden / per_word);
        let groups = VOCAB * hidden / group;
        let (scales, sr) = gpu.up(&noise(group as u64, groups)
            .iter()
            .map(|v| v * 0.1)
            .collect::<Vec<_>>());
        let (biases, br) = gpu.up(&noise(group as u64 + 1, groups));
        let bank = Bank {
            codes: Tensor::new(codes, VOCAB as u32, (hidden / per_word) as u32, Dtype::U32),
            scales: Tensor::new(scales, VOCAB as u32, (hidden / group) as u32, Dtype::Bf16),
            biases: Some(Tensor::new(
                biases,
                VOCAB as u32,
                (hidden / group) as u32,
                Dtype::Bf16,
            )),
            group: group as u32,
            bits: bits as u32,
        };
        let value = |id: i32, k: usize| -> f64 {
            if !(0..VOCAB as i32).contains(&id) {
                return 0.0;
            }
            let r = id as usize;
            let word = cv[r * (hidden / per_word) + k / per_word];
            let code = (word >> ((k % per_word) * bits)) & ((1u32 << bits) - 1);
            let g = r * (hidden / group) + k / group;
            f64::from(sr[g]) * f64::from(code) + f64::from(br[g])
        };
        let want: Vec<f64> = idv
            .iter()
            .flat_map(|&i| (0..hidden).map(move |k| value(i, k)))
            .collect();
        let shape = format!("group {group}, {bits} bits");
        let y = gpu.zeros(n * hidden);
        gpu.run(|c| {
            backend_gpu::kernels_slang::gather::embed::embed_banked(
                c,
                it,
                sb(bank),
                VOCAB as u32,
                yt(y, n, hidden),
                backend_gpu::kernels_slang::ssm::RowSpan::whole(yt(y, n, hidden)),
            )
        });
        close(
            &gpu.down(y, n * hidden),
            &want,
            &format!("embed bank {shape}"),
        );
        let y = gpu.zeros(n * hidden);
        gpu.run(|c| {
            backend_gpu::kernels_slang::gather::embed::embed_concat_banked(
                c,
                cat,
                sb(bank),
                VOCAB as u32,
                yt(y, 2, 3 * hidden),
                backend_gpu::kernels_slang::ssm::RowSpan::whole(yt(y, 2, 3 * hidden)),
            )
        });
        close(
            &gpu.down(y, n * hidden),
            &want,
            &format!("embed concat bank {shape}"),
        );

        // The bank in two runs of its rows: the first lands an id outside
        // it as zeros, the second leaves it.
        let (wpr, gpr) = (hidden / per_word, hidden / group);
        let sv: Vec<f32> = noise(group as u64, groups)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let bv = noise(group as u64 + 1, groups);
        let mut runs = Vec::new();
        for (a, b) in [(0usize, 6usize), (6, VOCAB)] {
            let rows = (b - a) as u32;
            runs.push((
                a as u32,
                Bank {
                    codes: Tensor::new(
                        gpu.up_u32(&cv[a * wpr..b * wpr]),
                        rows,
                        wpr as u32,
                        Dtype::U32,
                    ),
                    scales: Tensor::new(
                        gpu.up(&sv[a * gpr..b * gpr]).0,
                        rows,
                        gpr as u32,
                        Dtype::Bf16,
                    ),
                    biases: Some(Tensor::new(
                        gpu.up(&bv[a * gpr..b * gpr]).0,
                        rows,
                        gpr as u32,
                        Dtype::Bf16,
                    )),
                    group: group as u32,
                    bits: bits as u32,
                },
            ));
        }
        let (y, _) = gpu.up(&noise(99, n * hidden));
        gpu.run(|c| {
            for &(first, bank) in &runs {
                backend_gpu::kernels_slang::gather::embed::embed_banked_rows(
                    c,
                    it,
                    bank,
                    first,
                    bank.codes.rows,
                    yt(y, n, hidden),
                    backend_gpu::kernels_slang::ssm::RowSpan::whole(yt(y, n, hidden)),
                )?;
            }
            Ok(())
        });
        close(
            &gpu.down(y, n * hidden),
            &want,
            &format!("embed bank {shape} in two runs"),
        );
    }
}

/// An f32 table of an odd width lands its rows as they are.
#[test]
fn an_f32_table_gathers_its_rows() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let (hidden, ids) = (33usize, [3usize, 0, 9]);
    let rows = noise(6, VOCAB * hidden);
    let table = Tensor::new(gpu.up_f32(&rows), VOCAB as u32, hidden as u32, Dtype::F32);
    let at = gpu.up_i32(&ids.map(|id| id as i32));
    let y = gpu.up_f32(&vec![0.0; ids.len() * hidden]);
    let landed = Tensor::new(y, ids.len() as u32, hidden as u32, Dtype::F32);
    let ids_t = Tensor::new(at, ids.len() as u32, 1, Dtype::I32);
    gpu.run(|c| {
        backend_gpu::kernels_slang::gather::embed::embed(
            c,
            ids_t,
            table,
            VOCAB as u32,
            landed,
            backend_gpu::kernels_slang::ssm::RowSpan::whole(landed),
        )
    });
    let want: Vec<f32> = (ids.iter())
        .flat_map(|id| rows[id * hidden..][..hidden].to_vec())
        .collect();
    assert_eq!(gpu.down_f32(y, want.len()), want);
}

/// Rows bound whole and landed from a row past their first: what the same
/// ids land from row 0, and no row before them or after.
#[test]
fn a_gather_lands_its_window_s_rows_and_no_other() {
    use backend_gpu::kernels_slang::gather::embed::{embed, embed_concat, embed_weighted};
    use backend_gpu::kernels_slang::ssm::RowSpan;
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const HIDDEN: usize = 8;
    let (table, values) = gpu.up(&noise(17, VOCAB * HIDDEN));
    let table = Tensor::new(table, VOCAB as u32, HIDDEN as u32, Dtype::Bf16);
    let ids = [3i32, 0, 9, 1, 7, 2, 5, 4, 8, 6];
    for per in [1usize, 2] {
        let rows = ids.len() / per;
        let of = |buf, width: usize, dtype| Tensor::new(buf, rows as u32, width as u32, dtype);
        let taps = of(gpu.up_i32(&ids), per, Dtype::I32);
        let ones = of(gpu.up_f32(&vec![1.0; ids.len()]), per, Dtype::F32);
        for (row0, count) in [(0, rows), (1, 3), (3, rows - 3)] {
            let window = RowSpan {
                row0: row0 as u32,
                rows: count as u32,
            };
            let inside = |row: usize| (row0..row0 + count).contains(&row);
            let side: Vec<f64> = (0..ids.len() * HIDDEN)
                .map(|at| {
                    let taken = values[ids[at / HIDDEN] as usize * HIDDEN + at % HIDDEN];
                    f64::from(if inside(at / HIDDEN / per) {
                        taken
                    } else {
                        0.0
                    })
                })
                .collect();
            let y = gpu.zeros(side.len());
            let landed = of(y, per * HIDDEN, Dtype::Bf16);
            gpu.run(|c| match per {
                1 => embed(c, taps, table, VOCAB as u32, landed, window),
                _ => embed_concat(c, taps, table, VOCAB as u32, landed, window),
            });
            close(&gpu.down(y, side.len()), &side, "a window's rows");
            let sum: Vec<f64> = (0..rows * HIDDEN)
                .map(|at| {
                    let of_tap = |tap| side[(at / HIDDEN * per + tap) * HIDDEN + at % HIDDEN];
                    (0..per).map(of_tap).sum()
                })
                .collect();
            let y = gpu.zeros(sum.len());
            let landed = of(y, HIDDEN, Dtype::Bf16);
            gpu.run(|c| embed_weighted(c, taps, ones, table, VOCAB as u32, landed, window));
            close(&gpu.down(y, sum.len()), &sum, "a window's weighted rows");
        }
    }
}

/// Rows of 33 values, which start or end mid-word, from the whole table and
/// from its runs: each lands beside its neighbours, and the values of the
/// rows around the window stay as they were.
#[test]
fn rows_of_an_odd_width_land_beside_their_neighbours() {
    use backend_gpu::kernels_slang::gather::embed::{embed, embed_rows};
    use backend_gpu::kernels_slang::ssm::RowSpan;
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const WIDE: usize = 33;
    let half = |rows: usize| Tensor::new(0, rows as u32, WIDE as u32, Dtype::Bf16);
    let (whole, values) = gpu.up(&noise(23, VOCAB * WIDE));
    // The table's runs: rows `0..6` and `6..`.
    let runs = [0, 6].map(|first: usize| {
        let rows = &values[first * WIDE..][..WIDE * if first == 0 { 6 } else { VOCAB - 6 }];
        (first as u32, gpu.up(rows).0, rows.len() / WIDE)
    });
    let ids = [7i32, 0, 3, 9, -1, 12, 6];
    let named = Tensor::new(gpu.up_i32(&ids), ids.len() as u32, 1, Dtype::I32);
    let over = |buf: u32, t: Tensor| Tensor { buf, ..t };
    for (row0, count) in [(0, ids.len()), (1, 1), (1, 4), (2, 5)] {
        let window = RowSpan {
            row0: row0 as u32,
            rows: count as u32,
        };
        let want: Vec<f64> = (0..ids.len() * WIDE)
            .map(|at| {
                let id = usize::try_from(ids[at / WIDE]).unwrap_or(VOCAB);
                let row = if id < VOCAB { id } else { 0 };
                let inside = (row0..row0 + count).contains(&(at / WIDE));
                f64::from(if inside {
                    values[row * WIDE + at % WIDE]
                } else {
                    1.0
                })
            })
            .collect();
        for cut in [false, true] {
            let y = gpu.up(&vec![1.0; want.len() + 1]).0;
            let landed = over(y, half(ids.len()));
            gpu.run(|c| {
                if !cut {
                    return embed(
                        c,
                        named,
                        over(whole, half(VOCAB)),
                        VOCAB as u32,
                        landed,
                        window,
                    );
                }
                for (first, buf, rows) in runs {
                    embed_rows(
                        c,
                        named,
                        over(buf, half(rows)),
                        first,
                        VOCAB as u32,
                        landed,
                        window,
                    )?;
                }
                Ok(())
            });
            close(&gpu.down(y, want.len()), &want, "rows of an odd width");
        }
    }
}
