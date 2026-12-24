#![cfg(target_vendor = "apple")]
//! An attention whose rows each read a span of keys (a segment table's, or a
//! picture's clips') answers a host reference on every kernel that runs it:
//! each head width a program states, spans no tile divides, grouped key heads,
//! a stated mask and a relative bias, and rows of no segment left unwritten.

use crate::common::{bytes, f32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::attn::{ragged, voxel};
use poem_ir::{Dtype, VoxelSegment};

const REACH: usize = 5;

/// What one row of a head answers over `keys`, each score plus `extra`'s
/// (`None` drops the key).
fn answer(
    q: &[f32],
    keys: std::ops::Range<usize>,
    row: impl Fn(usize) -> std::ops::Range<usize>,
    [k, v]: [&[f32]; 2],
    scale: f32,
    extra: impl Fn(usize) -> Option<f32>,
) -> Vec<f64> {
    let scores: Vec<(usize, f64)> = keys
        .filter_map(|key| {
            let dot: f64 = (q.iter().zip(&k[row(key)]))
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            Some((key, dot * f64::from(scale) + f64::from(extra(key)?)))
        })
        .collect();
    let most = scores.iter().fold(f64::NEG_INFINITY, |m, s| m.max(s.1));
    let total: f64 = scores.iter().map(|s| (s.1 - most).exp()).sum();
    let mut out = vec![0.0; q.len()];
    for (key, score) in scores {
        for (out, v) in out.iter_mut().zip(&v[row(key)]) {
            *out += (score - most).exp() / total * f64::from(*v);
        }
    }
    out
}

fn close(raw: &[u8], want: &[f64], what: &str) {
    let (got, past) = raw.split_at(want.len() * 2);
    assert!(
        past.iter().all(|b| *b == 0xa5),
        "{what} wrote past its rows"
    );
    let size = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
    for (i, (got, want)) in f32s(got).iter().zip(want).enumerate() {
        assert!(
            (f64::from(*got) - want).abs() < 0.03 * size,
            "{what} cell {i}: {got}, not {want}"
        );
    }
}

#[test]
fn an_attention_over_spans_answers_its_host_reference() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipes = Pipelines::new();
    let plain = backend_metal::chip::tuning("", false);
    let tunings = [plain.clone(), plain.with_family(dev.family())];
    let upload = |bytes: &[u8]| {
        let mut buffer = Buffer::zeroed(&dev, bytes.len() as u64).unwrap();
        buffer.write(0, bytes).unwrap();
        buffer
    };
    let tensor = |b: &Buffer, rows: usize, width: usize, dtype| {
        let handle = handles.bind(b, 0, b.bytes()).unwrap();
        Tensor::new(handle, rows as u32, width as u32, dtype)
    };
    let words = |v: &[i32]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>();

    // Rows 0..5 and 90..93 lie in no segment: another lane's, left as they were.
    let (q_at, k_at) = ([5i32, 28, 28, 60, 90], [0i32, 77, 80, 81, 145]);
    let (rows, keys) = (93usize, 145usize);
    for (at, (dim, heads, kv_heads, mask)) in [
        (128usize, 6usize, 6usize, "none"),
        (64, 4, 2, "bias"),
        (64, 4, 2, "gated"),
        (40, 3, 3, "gated"),
        (40, 8, 8, "none"),
        (40, 2, 2, "custom"),
        (80, 3, 3, "none"),
        (160, 2, 2, "none"),
        (256, 2, 1, "none"),
        (6, 3, 3, "none"),
    ]
    .into_iter()
    .enumerate()
    {
        let q = vals(rows * heads * dim, 3);
        let k = vals(keys * kv_heads * dim, 5);
        let v = vals(keys * kv_heads * dim, 11);
        let scale = 1.0 / (dim as f32).sqrt();
        let span = 2 * REACH - 1;
        let bias = vals(heads * span, 13);
        let gate = vals(rows * heads, 17);
        let mut starts = vec![0i32];
        for s in 0..4 {
            let cells = (q_at[s + 1] - q_at[s]) * (k_at[s + 1] - k_at[s]);
            starts.push(starts[s] + (cells + 7) / 8);
        }
        let bits: Vec<u8> = (0..starts[4] as usize)
            .map(|i| (i * 37 + 11) as u8)
            .collect();
        let mut want = Vec::new();
        for row in 0..rows {
            let s = (0..4).find(|&s| (q_at[s]..q_at[s + 1]).contains(&(row as i32)));
            for head in 0..heads {
                let q = &q[(row * heads + head) * dim..][..dim];
                let Some(s) = s else {
                    want.extend(vec![0.0; dim]);
                    continue;
                };
                let (from, to) = (k_at[s] as usize, k_at[s + 1] as usize);
                let qi = row - q_at[s] as usize;
                let kv = head / (heads / kv_heads);
                want.extend(answer(
                    q,
                    from..to,
                    |key| (key * kv_heads + kv) * dim..(key * kv_heads + kv + 1) * dim,
                    [&k, &v],
                    scale,
                    |key| match mask {
                        "bias" => {
                            let reach = (key - from + REACH - 1).saturating_sub(qi).min(span - 1);
                            Some(bias[head * span + reach])
                        }
                        "gated" => {
                            let reach = (key - from + REACH - 1).saturating_sub(qi).min(span - 1);
                            Some(bias[head * span + reach] * gate[row * heads + head])
                        }
                        "custom" => {
                            let cell = qi * (to - from) + key - from;
                            let byte = bits[starts[s] as usize + cell / 8];
                            (byte >> (cell % 8) & 1 == 1).then_some(0.0)
                        }
                        _ => Some(0.0),
                    },
                ));
            }
        }
        let floats = |v: &[f32]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>();
        let (qb, kb, vb) = (upload(&bytes(&q)), upload(&bytes(&k)), upload(&bytes(&v)));
        let (qi, ki) = (upload(&words(&q_at)), upload(&words(&k_at)));
        let (tb, bb, sb) = (
            upload(&floats(&bias)),
            upload(&bits),
            upload(&words(&starts)),
        );
        let gb = upload(&floats(&gate));
        let mask = match mask {
            "bias" | "gated" => ragged::RaggedMask::RelativeBias {
                table: tensor(&tb, heads, span, Dtype::F32),
                max_len: REACH as u32,
                gate: (mask == "gated").then(|| tensor(&gb, rows, heads, Dtype::F32)),
            },
            "custom" => ragged::RaggedMask::Custom {
                bits: tensor(&bb, 1, bits.len(), Dtype::U8),
                indptr: tensor(&sb, 1, starts.len(), Dtype::I32),
            },
            _ => ragged::RaggedMask::Segments,
        };
        for tuning in &tunings {
            let out = upload(&vec![0xa5; want.len() * 2 + 64]);
            let frame = dev.frame().unwrap();
            let _ = backend_metal::encode::record_fired(true);
            ragged::forward(
                &Sink::new(&dev, &frame, &pipes, &handles),
                tuning,
                tensor(&qb, rows, heads * dim, Dtype::Bf16),
                tensor(&kb, keys, kv_heads * dim, Dtype::Bf16),
                tensor(&vb, keys, kv_heads * dim, Dtype::Bf16),
                tensor(&qi, 1, q_at.len(), Dtype::I32),
                tensor(&ki, 1, k_at.len(), Dtype::I32),
                dim as u32,
                kv_heads as u32,
                scale,
                &mask,
                tensor(&out, rows, heads * dim, Dtype::Bf16),
            )
            .unwrap();
            frame.commit().unwrap();
            let fired = backend_metal::encode::record_fired(false);
            let nax = tuning.tensor_ops() && dim.is_multiple_of(4);
            assert_eq!(
                fired,
                [["attn/ragged.metal", "attn/ragged_mpp.metal"][usize::from(nax)]]
            );
            let raw = handles
                .read(handles.bind(&out, 0, out.bytes()).unwrap(), out.bytes())
                .unwrap();
            let what = format!("case {at} on {}", fired[0]);
            close(&raw, &want, &what);
            let (before, after) = (5 * heads * dim * 2, 90 * heads * dim * 2);
            assert!(
                (raw[..before].iter().chain(&raw[after..])).all(|b| *b == 0xa5),
                "{what} wrote a row of no segment"
            );
        }
    }

    // Two clips over the voxels, whole and a frame at a time.
    let grid = [2i32, 5, 7, 0, 1, 9, 11, 70];
    let rows = 169usize;
    for (channels, segment) in [
        (512usize, VoxelSegment::Clip),
        (384, VoxelSegment::Frames(1)),
        (96, VoxelSegment::Clip),
        (1152, VoxelSegment::Clip),
    ] {
        let (q, k, v) = (
            vals(rows * channels, 3),
            vals(rows * channels, 5),
            vals(rows * channels, 11),
        );
        let scale = 1.0 / (channels as f32).sqrt();
        let mut want = Vec::new();
        for row in 0..rows {
            let span = match (row, segment) {
                (70.., _) => 70..169,
                (_, VoxelSegment::Clip) => 0..70,
                _ => row / 35 * 35..row / 35 * 35 + 35,
            };
            want.extend(answer(
                &q[row * channels..][..channels],
                span,
                |key| key * channels..(key + 1) * channels,
                [&k, &v],
                scale,
                |_| Some(0.0),
            ));
        }
        let (qb, kb, vb) = (upload(&bytes(&q)), upload(&bytes(&k)), upload(&bytes(&v)));
        let gb = upload(&words(&grid));
        for tuning in &tunings {
            let out = upload(&vec![0xa5; want.len() * 2 + 64]);
            let frame = dev.frame().unwrap();
            let _ = backend_metal::encode::record_fired(true);
            voxel::attention(
                &Sink::new(&dev, &frame, &pipes, &handles),
                tuning,
                tensor(&qb, rows, channels, Dtype::Bf16),
                tensor(&kb, rows, channels, Dtype::Bf16),
                tensor(&vb, rows, channels, Dtype::Bf16),
                tensor(&gb, 2, 4, Dtype::I32),
                segment,
                scale,
                tensor(&out, rows, channels, Dtype::Bf16),
                0,
            )
            .unwrap();
            frame.commit().unwrap();
            let fired = backend_metal::encode::record_fired(false);
            let file = ["attn/voxel.metal", "attn/ragged_mpp.metal"];
            let split = ragged::nax_split(tuning, channels as u32);
            assert_eq!(fired, [file[usize::from(split.is_some())]]);
            let raw = handles
                .read(handles.bind(&out, 0, out.bytes()).unwrap(), out.bytes())
                .unwrap();
            close(&raw, &want, &format!("{channels} channels on {}", fired[0]));
        }
    }
}
