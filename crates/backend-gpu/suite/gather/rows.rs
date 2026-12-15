//! Row movement on the first device: gather, scatter (live rows
//! skipping a negative route), permutation packing, the pool and merge
//! folds, a layer's slice, the splits, and a flat word copy. The movers are
//! exact, so the reference is the moved values themselves.

use crate::gpu::{Gpu, landed, noise};
use backend_gpu::kernels_slang::Tensor;
use poem_ir::Dtype;

const W: usize = 48;

fn t(buf: u32, r: usize, w: usize, d: Dtype) -> Tensor {
    Tensor::new(buf, r as u32, w as u32, d)
}

/// Each lane's rows of a fire pooled to one f32 row, over bf16 and f32
/// rows: an empty lane between two, and one of a single row.
#[test]
fn a_segment_pool_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const LANES: [usize; 4] = [3, 0, 1, 6];
    let rows: usize = LANES.iter().sum();
    let csr: Vec<i32> = LANES
        .iter()
        .scan(0i32, |at, n| {
            let was = *at;
            *at += *n as i32;
            Some(was)
        })
        .chain(std::iter::once(rows as i32))
        .collect();
    let ct = Tensor::new(gpu.up_i32(&csr), csr.len() as u32, 1, Dtype::I32);
    // bf16-exact values, so both elements pool the same numbers.
    let (xb, xr) = gpu.up(&noise(7, rows * W));
    let xf = gpu.up_f32(&xr);
    let xv: Vec<f64> = xr.iter().map(|v| f64::from(*v)).collect();
    for (dtype, src) in [(Dtype::Bf16, xb), (Dtype::F32, xf)] {
        for (pooling, name) in [
            (poem_ir::Pooling::First, "first"),
            (poem_ir::Pooling::Last, "last"),
            (poem_ir::Pooling::Mean, "mean"),
        ] {
            let mut want = vec![0.0; LANES.len() * W];
            for (l, o) in want.chunks_exact_mut(W).enumerate() {
                let (lo, hi) = (csr[l] as usize, csr[l + 1] as usize);
                if hi <= lo {
                    continue;
                }
                let row = |r: usize| &xv[r * W..][..W];
                match pooling {
                    poem_ir::Pooling::First => o.copy_from_slice(row(lo)),
                    poem_ir::Pooling::Last => o.copy_from_slice(row(hi - 1)),
                    poem_ir::Pooling::Mean => {
                        for (c, o) in o.iter_mut().enumerate() {
                            *o = (lo..hi).map(|r| row(r)[c]).sum::<f64>() / (hi - lo) as f64;
                        }
                    }
                }
            }
            landed(
                &mut gpu,
                &format!("segment pool {name} {dtype:?}"),
                &|g| vec![(g.zeros(2 * LANES.len() * W), LANES.len() * W, true)],
                &[want],
                &|g, o| {
                    g.run(|c| {
                        backend_gpu::kernels_slang::gather::rows::segment_pool(
                            c,
                            t(src, rows, W, dtype),
                            ct,
                            pooling,
                            t(o[0].0, LANES.len(), W, Dtype::F32),
                        )
                    })
                },
            );
        }
    }
}

#[test]
fn the_row_movers_answer_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let rows = 6usize;
    let (xb, xr) = gpu.up(&noise(1, rows * W));
    let xv = noise(2, rows * W);
    let xf = gpu.up_f32(&xv);
    let xr: Vec<f64> = xr.iter().map(|v| f64::from(*v)).collect();
    let xf64: Vec<f64> = xv.iter().map(|v| f64::from(*v)).collect();
    let pick = [4i32, 0, 5, 2];
    let idx = gpu.up_i32(&pick);
    let it = t(idx, pick.len(), 1, Dtype::I32);
    let k = pick.len();

    for (dtype, src, vals, f32) in [(Dtype::Bf16, xb, &xr, false), (Dtype::F32, xf, &xf64, true)] {
        let words = if f32 { 2 } else { 1 };
        // gather: tight[i] = wide[pick[i]]
        let want: Vec<f64> = pick
            .iter()
            .flat_map(|&r| vals[r as usize * W..][..W].to_vec())
            .collect();
        landed(
            &mut gpu,
            &format!("gather rows {dtype:?}"),
            &|g| vec![(g.zeros(words * k * W), k * W, f32)],
            &[want],
            &|g, o| {
                g.run(|c| {
                    backend_gpu::kernels_slang::gather::rows::gather_rows(
                        c,
                        t(src, rows, W, dtype),
                        it,
                        t(o[0].0, k, W, dtype),
                    )
                })
            },
        );
        // scatter: wide[pick[i]] = tight[i], the other rows left as zeros
        let mut want = vec![0.0; rows * W];
        for (i, &r) in pick.iter().enumerate() {
            want[r as usize * W..][..W].copy_from_slice(&vals[i * W..][..W]);
        }
        landed(
            &mut gpu,
            &format!("scatter rows {dtype:?}"),
            &|g| vec![(g.zeros(words * rows * W), rows * W, f32)],
            &[want],
            &|g, o| {
                g.run(|c| {
                    backend_gpu::kernels_slang::gather::rows::scatter_rows(
                        c,
                        t(src, k, W, dtype),
                        it,
                        t(o[0].0, rows, W, dtype),
                    )
                })
            },
        );
    }

    // live scatter: a negative route drops its row
    let routes = [3i32, -1, 0];
    let rt = t(gpu.up_i32(&routes), 3, 1, Dtype::I32);
    let mut want = vec![0.0; rows * W];
    for (i, &r) in routes.iter().enumerate() {
        if r >= 0 {
            want[r as usize * W..][..W].copy_from_slice(&xr[i * W..][..W]);
        }
    }
    landed(
        &mut gpu,
        "scatter live rows",
        &|g| vec![(g.zeros(rows * W), rows * W, false)],
        &[want],
        &|g, o| {
            g.run(|c| {
                backend_gpu::kernels_slang::gather::rows::scatter_live_rows(
                    c,
                    t(xb, 3, W, Dtype::Bf16),
                    rt,
                    t(o[0].0, rows, W, Dtype::Bf16),
                )
            })
        },
    );

    // pack, then unpack back
    let perm = [5i32, 3, 1, 0, 2, 4];
    let pt = t(gpu.up_i32(&perm), rows, 1, Dtype::I32);
    let packed_want: Vec<f64> = perm
        .iter()
        .flat_map(|&r| xr[r as usize * W..][..W].to_vec())
        .collect();
    let packed = gpu.zeros(rows * W);
    gpu.run(|c| {
        backend_gpu::kernels_slang::gather::rows::pack_rows(
            c,
            t(xb, rows, W, Dtype::Bf16),
            pt,
            t(packed, rows, W, Dtype::Bf16),
        )
    });
    crate::gpu::close(&gpu.down(packed, rows * W), &packed_want, "pack rows");
    let back = gpu.zeros(rows * W);
    gpu.run(|c| {
        backend_gpu::kernels_slang::gather::rows::unpack_rows(
            c,
            t(packed, rows, W, Dtype::Bf16),
            pt,
            t(back, rows, W, Dtype::Bf16),
        )
    });
    crate::gpu::close(&gpu.down(back, rows * W), &xr, "unpack rows");

    // pool and merge: 4 rows of a 2 x 2 fold (an 8-row source, 2 blocks)
    let (sb, sr) = gpu.up(&noise(3, 8 * W));
    let sr: Vec<f64> = sr.iter().map(|v| f64::from(*v)).collect();
    let pooled: Vec<f64> = (0..2 * W)
        .map(|i| {
            (0..4)
                .map(|r| sr[((i / W) * 4 + r) * W + i % W])
                .sum::<f64>()
                / 4.0
        })
        .collect();
    landed(
        &mut gpu,
        "pool rows",
        &|g| vec![(g.zeros(2 * W), 2 * W, false)],
        &[pooled],
        &|g, o| {
            g.run(|c| {
                backend_gpu::kernels_slang::gather::rows::pool_rows(
                    c,
                    t(sb, 8, W, Dtype::Bf16),
                    2,
                    t(o[0].0, 2, W, Dtype::Bf16),
                )
            })
        },
    );
    landed(
        &mut gpu,
        "merge rows",
        &|g| vec![(g.zeros(8 * W), 8 * W, false)],
        std::slice::from_ref(&sr),
        &|g, o| {
            g.run(|c| {
                backend_gpu::kernels_slang::gather::rows::merge_rows(
                    c,
                    t(sb, 8, W, Dtype::Bf16),
                    2,
                    t(o[0].0, 2, 4 * W, Dtype::Bf16),
                )
            })
        },
    );

    // slice columns 16..32 of each 48-wide row
    let want: Vec<f64> = (0..rows * 16)
        .map(|i| xr[(i / 16) * W + 16 + i % 16])
        .collect();
    landed(
        &mut gpu,
        "slice",
        &|g| vec![(g.zeros(rows * 16), rows * 16, false)],
        &[want],
        &|g, o| {
            g.run(|c| {
                backend_gpu::kernels_slang::gather::rows::slice(
                    c,
                    t(xb, rows, W, Dtype::Bf16),
                    16,
                    16,
                    t(o[0].0, rows, 16, Dtype::Bf16),
                )
            })
        },
    );

    // split 48 into 20 + 28; into q 16, k 16, v 16; heads of 8 into q and gate
    let cut = |a: usize, w: usize| -> Vec<f64> {
        (0..rows * w).map(|i| xr[(i / w) * W + a + i % w]).collect()
    };
    landed(
        &mut gpu,
        "split rows",
        &|g| {
            vec![
                (g.zeros(rows * 20), rows * 20, false),
                (g.zeros(rows * 28), rows * 28, false),
            ]
        },
        &[cut(0, 20), cut(20, 28)],
        &|g, o| {
            g.run(|c| {
                backend_gpu::kernels_slang::gather::rows::split_rows(
                    c,
                    t(xb, rows, W, Dtype::Bf16),
                    20,
                    t(o[0].0, rows, 20, Dtype::Bf16),
                    t(o[1].0, rows, 28, Dtype::Bf16),
                )
            })
        },
    );
    let three = |g: &mut Gpu| {
        (0..3)
            .map(|_| (g.zeros(rows * 16), rows * 16, false))
            .collect::<Vec<_>>()
    };
    landed(
        &mut gpu,
        "split qkv",
        &three,
        &[cut(0, 16), cut(16, 16), cut(32, 16)],
        &|g, o| {
            let p = |i: usize| t(o[i].0, rows, 16, Dtype::Bf16);
            g.run(|c| {
                backend_gpu::kernels_slang::gather::rows::split_qkv(
                    c,
                    t(xb, rows, W, Dtype::Bf16),
                    16,
                    16,
                    p(0),
                    p(1),
                    p(2),
                )
            })
        },
    );
    // three heads of 8 query + 8 gate columns
    let (q_want, g_want): (Vec<f64>, Vec<f64>) = (
        (0..rows * 24)
            .map(|i| xr[(i / 24) * W + ((i % 24) / 8) * 16 + i % 8])
            .collect(),
        (0..rows * 24)
            .map(|i| xr[(i / 24) * W + ((i % 24) / 8) * 16 + 8 + i % 8])
            .collect(),
    );
    landed(
        &mut gpu,
        "split q gate",
        &|g| {
            vec![
                (g.zeros(rows * 24), rows * 24, false),
                (g.zeros(rows * 24), rows * 24, false),
            ]
        },
        &[q_want, g_want],
        &|g, o| {
            g.run(|c| {
                backend_gpu::kernels_slang::gather::rows::split_q_gate(
                    c,
                    t(xb, rows, W, Dtype::Bf16),
                    8,
                    t(o[0].0, rows, 24, Dtype::Bf16),
                    t(o[1].0, rows, 24, Dtype::Bf16),
                )
            })
        },
    );

    // a flat copy of the f32 rows
    landed(
        &mut gpu,
        "copy words",
        &|g| vec![(g.zeros(2 * rows * W), rows * W, true)],
        std::slice::from_ref(&xf64),
        &|g, o| {
            g.run(|c| {
                backend_gpu::kernels_slang::gather::rows::copy_words(
                    c,
                    t(xf, rows * W, 1, Dtype::U32),
                    0,
                    t(o[0].0, 2 * rows * W, 1, Dtype::U32),
                    0,
                    (rows * W * 4) as u64,
                )
            })
        },
    );
}

/// A run copied from a word offset of one whole buffer to a word offset of
/// another lands there and nowhere else, and a run past either buffer's
/// words is refused before it fires.
#[test]
fn a_copy_lands_its_run_at_its_offsets_and_no_further() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const N: usize = 4096;
    let src: Vec<u32> = (0..N as u32)
        .map(|w| w.wrapping_mul(2_654_435_761) | 1)
        .collect();
    let (s, d) = (gpu.up_u32(&src), gpu.up_u32(&vec![0; N]));
    let t = |b: u32, words: usize| Tensor::new(b, words as u32, 1, Dtype::U32);
    let (src_at, dst_at, words) = (37u32, 1001u32, 523usize);
    gpu.run(|c| {
        backend_gpu::kernels_slang::gather::rows::copy_words(
            c,
            t(s, N),
            src_at,
            t(d, N),
            dst_at,
            (words * 4) as u64,
        )
    });
    let got: Vec<u32> = gpu.down_f32(d, N).iter().map(|v| v.to_bits()).collect();
    let mut want = vec![0u32; N];
    want[dst_at as usize..][..words].copy_from_slice(&src[src_at as usize..][..words]);
    assert!(got == want, "the run did not land at word {dst_at} alone");
    gpu.run(|c| {
        for (from, into) in [(N as u32 - 4, 0), (0, N as u32 - 4)] {
            let refused = backend_gpu::kernels_slang::gather::rows::copy_words(
                c,
                t(s, N),
                from,
                t(d, N),
                into,
                32,
            );
            assert!(
                refused.is_err(),
                "a run of 8 words at {from} -> {into} of {N} was not refused"
            );
        }
        Ok(())
    });
}
