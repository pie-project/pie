#![cfg(target_vendor = "apple")]

//! The kernels an f16 model takes (`models/f5_tts.poem`) answer the host's
//! f64 over f16 planes: a dense product, the convolutions, both rotations and
//! the two attentions. Their terms run past f16's largest, 65504, so a sum or
//! a score kept in f16 would answer an infinity. What only moves rows lands
//! their bits, infinities and NaNs among them. A product, a
//! convolution that mixes its channels and the attentions take the tensor ops
//! where the GPU has them.

use backend_metal::chip::tuning;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::attn::{ragged, voxel};
use backend_metal::kernels_metal::conv::conv3d::{Conv3d, conv3d};
use backend_metal::kernels_metal::elemwise::rope;
use backend_metal::kernels_metal::linear::gemm::matmul;
use backend_metal::kernels_metal::{Error, Tensor, Tuning, gather};
use poem_ir::{Dtype, PadMode, VoxelSegment};

/// `v`, which an f16 holds exactly, as its bits.
fn f16_bits(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exponent) && bits & 0x1fff == 0, "{v}");
    ((bits >> 16) & 0x8000) as u16 | (exponent as u16) << 10 | ((bits >> 13) & 0x3ff) as u16
}

fn f16_value(bits: u16) -> f64 {
    let (exponent, fraction) = (i32::from(bits >> 10 & 0x1f), f64::from(bits & 0x3ff));
    let v = match exponent {
        0 => fraction * 2f64.powi(-24),
        31 if fraction == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15),
    };
    if bits >> 15 == 0 { v } else { -v }
}

/// `n` multiples of 1/8 under `most`, in no order.
fn values(n: usize, salt: usize, most: f32) -> Vec<f32> {
    (0..n)
        .map(|at| {
            let word = (at * 2_654_435 + salt * 7919) % 4001;
            let v = (word as f32 / 2000.0 - 1.0) * most;
            (v * 8.0).round() / 8.0
        })
        .collect()
}

struct Bench {
    device: Context,
    handles: Handles,
    pipelines: Pipelines,
    held: std::cell::RefCell<Vec<Buffer>>,
}

impl Bench {
    fn plane(&self, bytes: &[u8], rows: usize, dtype: Dtype) -> Tensor {
        let mut buffer = Buffer::zeroed(&self.device, bytes.len() as u64).expect("a buffer");
        buffer.write(0, bytes).expect("its bytes");
        let handle = (self.handles)
            .bind(&buffer, 0, buffer.bytes())
            .expect("a handle");
        self.held.borrow_mut().push(buffer);
        let width = bytes.len() / rows / (dtype.bits() as usize / 8);
        Tensor::new(handle, rows as u32, width as u32, dtype)
    }

    fn bits(&self, v: &[u16], rows: usize) -> Tensor {
        let bytes: Vec<u8> = v.iter().flat_map(|b| b.to_le_bytes()).collect();
        self.plane(&bytes, rows, Dtype::F16)
    }

    fn half(&self, v: &[f32], rows: usize) -> Tensor {
        let bits: Vec<u16> = v.iter().map(|&v| f16_bits(v)).collect();
        self.bits(&bits, rows)
    }

    fn ints(&self, v: &[i32], rows: usize) -> Tensor {
        let bytes: Vec<u8> = v.iter().flat_map(|b| b.to_le_bytes()).collect();
        self.plane(&bytes, rows, Dtype::I32)
    }

    fn zeros(&self, rows: usize, width: usize) -> Tensor {
        self.bits(&vec![0; rows * width], rows)
    }

    /// Runs `launch`; answers the kernel files it fired.
    fn run(&self, launch: impl FnOnce(&Sink<'_>) -> Result<(), Error>) -> Vec<&'static str> {
        let _ = backend_metal::encode::record_fired(true);
        let frame = self.device.frame().expect("a frame");
        launch(&Sink::new(
            &self.device,
            &frame,
            &self.pipelines,
            &self.handles,
        ))
        .expect("the launch");
        frame.commit().expect("the commit");
        backend_metal::encode::record_fired(false)
    }

    fn read(&self, t: Tensor) -> Vec<u16> {
        let bytes = u64::from(t.rows) * u64::from(t.width) * 2;
        let read = self.handles.read(t.buf, bytes).expect("a read");
        (read.as_chunks::<2>().0.iter())
            .map(|b| u16::from_le_bytes(*b))
            .collect()
    }

    /// `t` holds `want`, each value within `ulps` of an f16's last place.
    fn close(&self, what: &str, t: Tensor, want: &[f64], ulps: f64) {
        self.near(what, t, want, |want| (want.abs() / 1024.0).max(1e-4) * ulps);
    }

    /// `t` holds `want`, each value as near it as `near` says of it.
    fn near(&self, what: &str, t: Tensor, want: &[f64], near: impl Fn(f64) -> f64) {
        let got = self.read(t);
        assert_eq!(got.len(), want.len(), "{what}");
        for (at, (&got, &want)) in got.iter().zip(want).enumerate() {
            let got = f16_value(got);
            assert!(
                (got - want).abs() <= near(want),
                "{what} [{at}] = {got}, not {want}"
            );
        }
    }
}

/// The softmax attention of one query over `keys`' rows.
fn attended(q: &[f32], keys: &[f32], values: &[f32], scale: f64) -> Vec<f64> {
    let wide = q.len();
    let scores: Vec<f64> = (keys.chunks(wide))
        .map(|k| q.iter().zip(k).map(|(a, b)| f64::from(a * b)).sum::<f64>() * scale)
        .collect();
    let most = scores.iter().copied().fold(f64::MIN, f64::max);
    let weights: Vec<f64> = scores.iter().map(|s| (s - most).exp()).collect();
    let sum: f64 = weights.iter().sum();
    (0..wide)
        .map(|d| {
            (weights.iter().zip(values.chunks(wide)))
                .map(|(w, v)| w * f64::from(v[d]))
                .sum::<f64>()
                / sum
        })
        .collect()
}

#[test]
fn an_f16_plane_runs_as_the_host_does() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let bench = Bench {
        device,
        handles: Handles::new(),
        pipelines: Pipelines::new(),
        held: std::cell::RefCell::default(),
    };
    let plain = tuning("", false);
    let tunings = [plain.clone().with_family(bench.device.family()), plain];

    // A dense product, its rows under a tile and past one, whole tiles of
    // columns and not. Each row of the weight adds 32 terms of 40000 and takes
    // them off again.
    for (columns, contraction) in [(70usize, 100usize), (64, 128), (256, 192)] {
        let mut w = values(columns * contraction, 3, 2.0);
        for row in w.chunks_mut(contraction) {
            row[..32].fill(200.0);
            row[32..64].fill(-200.0);
        }
        for rows in [1usize, 3, 45, 64, 100] {
            let mut act = values(rows * contraction, rows, 30.0);
            for row in act.chunks_mut(contraction) {
                row[..64].fill(200.0);
            }
            let want: Vec<f64> = (act.chunks(contraction))
                .flat_map(|a| {
                    w.chunks(contraction)
                        .map(|w| a.iter().zip(w).map(|(a, w)| f64::from(a * w)).sum())
                })
                .collect();
            let (a, wt) = (bench.half(&act, rows), bench.half(&w, columns));
            for tuning in &tunings {
                let y = bench.zeros(rows, columns);
                let fired = bench.run(|sink| matmul(sink, tuning, a, wt, y));
                let tiled = columns != 70 && rows > 40 && tuning.tensor_ops();
                let file = ["linear/gemm.metal", "linear/gemm_mpp.metal"][usize::from(tiled)];
                assert_eq!(fired, [file], "{rows} rows into {columns}");
                bench.close(
                    &format!("{rows} rows into {columns} by {file}"),
                    y,
                    &want,
                    1.0,
                );
            }
        }
    }
    let [tuning, plain] = tunings;

    // Convolutions along a clip of 70 frames: a depthwise one, and one that
    // mixes its channels.
    let frames = 70usize;
    let grid = bench.ints(&[70, 1, 1, 0], 1);
    for (c_in, c_out, depthwise) in [(64usize, 64usize, true), (64, 32, false)] {
        let taps = 7usize;
        let per = if depthwise { 1 } else { c_in };
        let x = values(frames * c_in, 11, 200.0);
        let w = values(c_out * taps * per, 13, 2.0);
        let mut want = Vec::new();
        for frame in 0..frames {
            for n in 0..c_out {
                let mut sum = 0.0;
                for tap in 0..taps {
                    let Some(from) = (frame + tap).checked_sub(taps / 2) else {
                        continue;
                    };
                    for c in 0..if from < frames { per } else { 0 } {
                        let channel = if depthwise { n } else { c };
                        sum += f64::from(x[from * c_in + channel])
                            * f64::from(w[(n * taps + tap) * per + c]);
                    }
                }
                want.push(sum);
            }
        }
        let shape = Conv3d {
            k: [taps as u32, 1, 1],
            stride: [1; 3],
            pad: [taps as u32 / 2, 0, 0],
            pad_back: [taps as u32 / 2, 0, 0],
            causal_t: false,
            pad_mode: [PadMode::Zero; 3],
            dilation: [1; 3],
            depthwise,
        };
        let (x, w) = (bench.half(&x, frames), bench.half(&w, c_out));
        for tuning in [&tuning, &plain] {
            let y = bench.zeros(frames, c_out);
            let fired = bench
                .run(|sink| conv3d(sink, tuning, x, grid, w, None, None, shape, grid, y, [0, 0]));
            let tiled = !depthwise && tuning.tensor_ops();
            let file = ["conv/conv3d.metal", "conv/conv3d_mpp.metal"][usize::from(tiled)];
            assert_eq!(fired, [file]);
            bench.close(&format!("depthwise {depthwise} by {file}"), y, &want, 1.0);
        }
    }

    // A query's and a key's heads turned, adjacent pairs and half a head apart.
    let (rows, head) = (6usize, 64usize);
    let positions: Vec<i32> = (0..rows as i32).map(|r| 37 * r).collect();
    let at = bench.ints(&positions, rows);
    for interleaved in [false, true] {
        let x = values(rows * 2 * head, 17, 100.0);
        let mut want: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        for (row, &position) in want.chunks_mut(2 * head).zip(&positions) {
            for head_ in row.chunks_mut(head) {
                for i in 0..head / 2 {
                    let (a, b) = if interleaved {
                        (2 * i, 2 * i + 1)
                    } else {
                        (i, i + head / 2)
                    };
                    let angle = f64::from(position) * 1e4f64.powf(-2.0 * i as f64 / head as f64);
                    let (x, y) = (head_[a], head_[b]);
                    head_[a] = x * angle.cos() - y * angle.sin();
                    head_[b] = y * angle.cos() + x * angle.sin();
                }
            }
        }
        let (q, k) = (bench.half(&x, rows), bench.half(&x, rows));
        bench.run(|sink| rope::full(sink, q, k, at, head as u32, 1e4, interleaved));
        for t in [q, k] {
            bench.close(&format!("interleaved {interleaved}"), t, &want, 4.0);
        }
    }

    // Two lanes' rows, each attended among its own, two heads; and a clip's
    // rows, one head. A score reaches 64 x 60 x 60 before its scale.
    let bounds = [0usize, 4, 7];
    let rows = bounds[2];
    let scale = 1e-4f32;
    let [q, k, v] = [23, 29, 31].map(|salt| values(rows * 2 * head, salt, 60.0));
    let mut k = k;
    k[..head].copy_from_slice(&q[..head]);
    let mut want = Vec::new();
    for lane in bounds.windows(2) {
        for row in lane[0]..lane[1] {
            for h in 0..2 {
                let of = |x: &[f32], row: usize| x[(row * 2 + h) * head..][..head].to_vec();
                let rows = |x: &[f32]| {
                    (lane[0]..lane[1])
                        .flat_map(|r| of(x, r))
                        .collect::<Vec<_>>()
                };
                want.extend(attended(&of(&q, row), &rows(&k), &rows(&v), scale.into()));
            }
        }
    }
    let [qt, kt, vt] = [&q, &k, &v].map(|x| bench.half(x, rows));
    let indptr = bench.ints(&[0, 4, 7], 3);
    // Unmasked, and under a mask that keeps every key.
    let kept = ragged::RaggedMask::Custom {
        bits: bench.plane(&[0xff; 4], 1, Dtype::U8),
        indptr: bench.ints(&[0, 2, 4], 3),
    };
    // The tensor-op form weighs values, here of up to 60, by an f16 softmax.
    let near = |want: f64| want.abs() / 512.0 + 60.0 / 2048.0;
    let took = |tuning: &Tuning, plain| {
        ["attn/ragged_mpp.metal", plain][usize::from(!tuning.tensor_ops())]
    };
    for (mask, tuning) in [ragged::RaggedMask::Segments, kept]
        .iter()
        .flat_map(|mask| [(mask, &tuning), (mask, &plain)])
    {
        let y = bench.zeros(rows, 2 * head);
        let fired = bench.run(|sink| {
            let head = head as u32;
            ragged::forward(
                sink, tuning, qt, kt, vt, indptr, indptr, head, 2, scale, mask, y,
            )
        });
        assert_eq!(fired, [took(tuning, "attn/ragged.metal")]);
        bench.near(&format!("lanes attended by {}", fired[0]), y, &want, near);
    }

    let clip = bench.ints(&[7, 1, 1, 0], 1);
    let want: Vec<f64> = (q.chunks(2 * head))
        .flat_map(|q| attended(q, &k, &v, scale.into()))
        .collect();
    for tuning in [&tuning, &plain] {
        let y = bench.zeros(rows, 2 * head);
        let fired = bench.run(|sink| {
            voxel::attention(
                sink,
                tuning,
                qt,
                kt,
                vt,
                clip,
                VoxelSegment::Clip,
                scale,
                y,
                0,
            )
        });
        assert_eq!(fired, [took(tuning, "attn/voxel.metal")]);
        bench.near(&format!("a clip attended by {}", fired[0]), y, &want, near);
    }

    // Rows moved: their bits.
    let (rows, width) = (5usize, 3usize);
    let mut bits: Vec<u16> = (0..(rows * width) as u16)
        .map(|at| 0x3801 + 77 * at)
        .collect();
    bits[..4].copy_from_slice(&[0x7c00, 0xfc00, 0x7e01, 0x0001]);
    let order = [3usize, 0, 4, 1, 2];
    let x = bench.bits(&bits, rows);
    let at = bench.ints(&order.map(|at| at as i32), rows);
    let picked: Vec<u16> = (order.iter())
        .flat_map(|&at| bits[at * width..][..width].to_vec())
        .collect();
    let [packed, back, gathered, looked] = [(); 4].map(|()| bench.zeros(rows, width));
    let beside = bench.zeros(rows, 2 * width);
    bench.run(|sink| {
        gather::pack_rows(sink, x, at, packed)?;
        gather::gather_rows(sink, x, at, gathered)?;
        gather::embed(sink, at, x, rows as u32, looked)
    });
    bench.run(|sink| {
        gather::unpack_rows(sink, packed, at, back)?;
        gather::concat_cols(sink, &[x, packed], beside)
    });
    for t in [packed, gathered, looked] {
        assert_eq!(bench.read(t), picked);
    }
    assert_eq!(bench.read(back), bits);
    let joined: Vec<u16> = (bits.chunks(width).zip(picked.chunks(width)))
        .flat_map(|(a, b)| [a, b].concat())
        .collect();
    assert_eq!(bench.read(beside), joined);
}
