#![cfg(target_vendor = "apple")]
//! A relative-position attention answers a host reference: two clips of a
//! fire, whole and by chunks, at a head as wide as a kernel's column and at
//! wider ones.

use crate::common::{bytes, f32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::attn::rel_pos::{Planes, attention, table_rows};
use poem_ir::{Chunks, Dtype};

const BASE: f32 = 10_000.0;

/// `R(r)`, `rel_k` over the interleaved sinusoid of `r`.
fn distance(rel_k: &[f32], c: usize, r: i64) -> Vec<f64> {
    let wave: Vec<f64> = (0..c)
        .map(|at| {
            let f = f64::from(BASE).powf(-((at / 2 * 2) as f64) / c as f64);
            let (sin, cos) = (r as f64 * f).sin_cos();
            [sin, cos][at % 2]
        })
        .collect();
    (rel_k.chunks(c))
        .map(|row| row.iter().zip(&wave).map(|(w, p)| f64::from(*w) * p).sum())
        .collect()
}

#[test]
fn a_relative_position_attention_answers_its_host_reference() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipes = Pipelines::new();
    let upload = |bytes: &[u8]| {
        let mut buffer = Buffer::zeroed(&dev, bytes.len() as u64).unwrap();
        buffer.write(0, bytes).unwrap();
        buffer
    };
    let at = |b: &Buffer, from: usize, rows: usize, width: usize, dtype: Dtype| {
        let len = rows as u64 * width as u64 * dtype.bytes_ceil();
        let handle = handles.bind(b, from as u64, len).unwrap();
        Tensor::new(handle, rows as u32, width as u32, dtype)
    };
    let floats = |v: &[f32]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>();
    let chunked = Some(Chunks { size: 4, left: 2 });
    for (heads, dim, lens, chunks) in [
        (3usize, 32usize, [13usize, 30], None),
        (2, 128, [37, 90], None),
        (2, 128, [37, 90], chunked),
        (2, 160, [1, 21], chunked),
    ] {
        let c = heads * dim;
        let rows = lens[0] + lens[1];
        let scale = 1.0 / (dim as f32).sqrt();
        let [q, k, v] = [3, 5, 11].map(|seed| vals(rows * c, seed));
        let rel_k: Vec<f32> = (vals(c * c, 7).iter())
            .map(|w| crate::common::bf16_round(w / (c as f32).sqrt()))
            .collect();
        let [u_bias, v_bias] = [13, 17].map(|seed| vals(c, seed));
        let mut want = Vec::new();
        let far = |r: i64| distance(&rel_k, c, r);
        let most = lens[1] as i64;
        let far: Vec<Vec<f64>> = (1 - most..most).map(far).collect();
        for (len, from) in [(lens[0], 0), (lens[1], lens[0])] {
            for i in 0..len {
                let (begin, end) = Chunks::bounds(chunks, len as u32, i as u32);
                for head in 0..heads {
                    let columns = head * dim..(head + 1) * dim;
                    let scores: Vec<f64> = (begin as usize..end as usize)
                        .map(|j| {
                            let r = &far[(i as i64 - j as i64 + most - 1) as usize];
                            let score: f64 = (columns.clone())
                                .map(|e| {
                                    let x = f64::from(q[(from + i) * c + e]);
                                    let key = f64::from(k[(from + j) * c + e]);
                                    (x + f64::from(u_bias[e])) * key
                                        + (x + f64::from(v_bias[e])) * r[e]
                                })
                                .sum();
                            score * f64::from(scale)
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let total: f64 = scores.iter().map(|s| (s - top).exp()).sum();
                    want.extend(columns.map(|e| {
                        (scores.iter().zip(begin as usize..))
                            .map(|(s, j)| (s - top).exp() * f64::from(v[(from + j) * c + e]))
                            .sum::<f64>()
                            / total
                    }));
                }
            }
        }
        let grid: Vec<u8> = [
            1,
            1,
            lens[0] as i32,
            0,
            1,
            1,
            lens[1] as i32,
            lens[0] as i32,
        ]
        .iter()
        .flat_map(|n| n.to_le_bytes())
        .collect();
        let taken = table_rows(rows as u32, chunks) as usize;
        let [qb, kb, vb] = [&q, &k, &v].map(|x| upload(&bytes(x)));
        let (rb, gb) = (upload(&bytes(&rel_k)), upload(&grid));
        let (ub, wb) = (upload(&floats(&u_bias)), upload(&floats(&v_bias)));
        let tables = upload(&vec![0xa5; taken * c * 4]);
        let out = upload(&vec![0xa5; want.len() * 2]);
        let frame = dev.frame().unwrap();
        attention(
            &Sink::new(&dev, &frame, &pipes, &handles),
            Planes {
                q: at(&qb, 0, rows, c, Dtype::Bf16),
                k: at(&kb, 0, rows, c, Dtype::Bf16),
                v: at(&vb, 0, rows, c, Dtype::Bf16),
                grid: at(&gb, 0, 2, 4, Dtype::I32),
                rel_k: at(&rb, 0, c, c, Dtype::Bf16),
                bias_u: at(&ub, 0, heads, dim, Dtype::F32),
                bias_v: at(&wb, 0, heads, dim, Dtype::F32),
                tables: [0, 1].map(|half| {
                    let from = half * taken / 2 * c * 4;
                    at(&tables, from, taken / 2, c, Dtype::F32)
                }),
                o: at(&out, 0, rows, c, Dtype::Bf16),
            },
            heads as u32,
            scale,
            BASE,
            chunks,
            0,
        )
        .unwrap();
        frame.commit().unwrap();
        let raw = handles
            .read(handles.bind(&out, 0, out.bytes()).unwrap(), out.bytes())
            .unwrap();
        let size = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
        for (cell, (got, want)) in f32s(&raw).iter().zip(&want).enumerate() {
            assert!(
                (f64::from(*got) - want).abs() < 0.03 * size,
                "{heads} heads of {dim}, clips {lens:?}, chunks {chunks:?}, cell {cell}: \
                 {got}, not {want}"
            );
        }
    }
}
