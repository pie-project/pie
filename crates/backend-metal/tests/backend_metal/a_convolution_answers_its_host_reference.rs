#![cfg(target_vendor = "apple")]
//! A convolution answers a host reference over every way its taps reach its
//! voxels: neighbours, strides, dilations, edges padded with zeros, their
//! edge voxel or the voxels mirrored inside them, frames causal in time, pictures narrower than the kernel, and
//! two clips of a fire.

use crate::common::{bytes, f32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::conv::conv3d::{Conv3d, conv3d};
use poem_ir::{Dtype, PadMode};

struct Case {
    k: [u32; 3],
    stride: [u32; 3],
    pad: [u32; 3],
    dilation: [u32; 3],
    causal: bool,
    mode: PadMode,
    channels: [usize; 2],
    clips: &'static [[usize; 3]],
}

#[test]
fn a_convolution_answers_its_host_reference() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipes = Pipelines::new();
    // The forms of a GPU without tensor ops, and the tensor-op one where this
    // GPU has it.
    let plain_tuning = backend_metal::chip::tuning("", false);
    let tunings = [plain_tuning.clone(), plain_tuning.with_family(dev.family())];
    let plain = Case {
        k: [1, 3, 3],
        stride: [1; 3],
        pad: [0, 1, 1],
        dilation: [1; 3],
        causal: false,
        mode: PadMode::Zero,
        channels: [64, 128],
        clips: &[[1, 17, 40]],
    };
    let cases = [
        Case {
            channels: [320, 64],
            clips: &[[1, 64, 64]],
            ..plain
        },
        Case {
            channels: [4, 32],
            clips: &[[1, 9, 31], [1, 12, 7]],
            ..plain
        },
        Case {
            mode: PadMode::Replicate,
            channels: [48, 80],
            ..plain
        },
        Case {
            k: [1; 3],
            pad: [0; 3],
            ..plain
        },
        Case {
            stride: [1, 2, 2],
            clips: &[[1, 34, 80], [1, 6, 10]],
            ..plain
        },
        Case {
            pad: [0, 2, 2],
            dilation: [1, 2, 2],
            ..plain
        },
        Case {
            k: [1, 5, 7],
            pad: [0, 2, 3],
            clips: &[[1, 90, 1], [1, 1, 3]],
            ..plain
        },
        Case {
            k: [3; 3],
            pad: [2, 1, 1],
            causal: true,
            clips: &[[4, 6, 9], [1, 5, 5]],
            ..plain
        },
        Case {
            k: [3; 3],
            pad: [2, 1, 1],
            mode: PadMode::Reflect,
            clips: &[[3, 6, 9], [4, 3, 2]],
            ..plain
        },
        Case {
            k: [2, 5, 3],
            pad: [1, 2, 1],
            causal: true,
            mode: PadMode::Reflect,
            channels: [6, 3],
            clips: &[[2, 3, 9]],
            ..plain
        },
        // Channels no tile divides: the form of an element at a time.
        Case {
            channels: [6, 3],
            ..plain
        },
    ];
    for (at, case) in cases.iter().enumerate() {
        let [c_in, c_out] = case.channels;
        let out = |axis: usize, n: usize| {
            let pads = if axis == 0 && case.causal { 1 } else { 2 };
            let reach = (case.dilation[axis] * (case.k[axis] - 1)) as usize;
            (n + pads * case.pad[axis] as usize - reach - 1) / case.stride[axis] as usize + 1
        };
        let (mut grid, mut o_grid, mut rows, mut o_rows) = (vec![], vec![], 0, 0);
        for clip in case.clips {
            let o = [out(0, clip[0]), out(1, clip[1]), out(2, clip[2])];
            grid.extend(clip.iter().chain([&rows]).map(|&n| n as u32));
            o_grid.extend(o.iter().chain([&o_rows]).map(|&n| n as u32));
            rows += clip.iter().product::<usize>();
            o_rows += o.iter().product::<usize>();
        }
        let taps = case.k.iter().product::<u32>() as usize;
        let x = vals(rows * c_in, 7);
        let w = vals(c_out * taps * c_in, 19);
        let bias = vals(c_out, 41);

        let mut want = Vec::with_capacity(o_rows * c_out);
        for (clip, o) in grid.chunks(4).zip(o_grid.chunks(4)) {
            for row in 0..o[..3].iter().product::<u32>() {
                let voxel = [row / (o[1] * o[2]), row / o[2] % o[1], row % o[2]];
                let mut sums: Vec<f64> = bias.iter().map(|b| f64::from(*b)).collect();
                for tap in 0..taps as u32 {
                    let [_, kh, kw] = case.k;
                    let tapped = [tap / (kh * kw), tap / kw % kh, tap % kw];
                    let mut from = clip[3] as usize;
                    let mut stride = clip[..3].iter().product::<u32>() as usize;
                    let mut lies = true;
                    for axis in 0..3 {
                        let place = (voxel[axis] * case.stride[axis]
                            + tapped[axis] * case.dilation[axis])
                            as i64
                            - i64::from(case.pad[axis]);
                        let read = case.mode.read(place, clip[axis] as usize);
                        lies &= read.is_some();
                        stride /= clip[axis] as usize;
                        from += read.unwrap_or(0) * stride;
                    }
                    if lies {
                        for (n, sum) in sums.iter_mut().enumerate() {
                            let slab = (n * taps + tap as usize) * c_in;
                            *sum += (0..c_in)
                                .map(|c| f64::from(x[from * c_in + c]) * f64::from(w[slab + c]))
                                .sum::<f64>();
                        }
                    }
                }
                want.extend(sums);
            }
        }

        let upload = |bytes: &[u8]| {
            let mut buffer = Buffer::zeroed(&dev, bytes.len() as u64).unwrap();
            buffer.write(0, bytes).unwrap();
            buffer
        };
        let words = |v: &[u32]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>();
        let floats = |v: &[f32]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>();
        for tuning in &tunings {
            let answer = upload(&vec![0xa5; o_rows * c_out * 2 + 64]);
            let (xb, wb, bb) = (
                upload(&bytes(&x)),
                upload(&bytes(&w)),
                upload(&floats(&bias)),
            );
            let (gb, ob) = (upload(&words(&grid)), upload(&words(&o_grid)));
            let tensor = |b: &Buffer, rows: usize, width: usize, dtype| {
                let handle = handles.bind(b, 0, b.bytes()).unwrap();
                Tensor::new(handle, rows as u32, width as u32, dtype)
            };
            let clips = case.clips.len();
            let frame = dev.frame().unwrap();
            let _ = backend_metal::encode::record_fired(true);
            conv3d(
                &Sink::new(&dev, &frame, &pipes, &handles),
                tuning,
                tensor(&xb, rows, c_in, Dtype::Bf16),
                tensor(&gb, clips, 4, Dtype::I32),
                tensor(&wb, c_out, taps * c_in, Dtype::Bf16),
                Some(tensor(&bb, 1, c_out, Dtype::F32)),
                None,
                Conv3d {
                    k: case.k,
                    stride: case.stride,
                    pad: case.pad,
                    pad_back: case.pad,
                    causal_t: case.causal,
                    pad_mode: [case.mode; 3],
                    dilation: case.dilation,
                    depthwise: false,
                },
                tensor(&ob, clips, 4, Dtype::I32),
                tensor(&answer, o_rows, c_out, Dtype::Bf16),
                [0; 2],
            )
            .unwrap();
            frame.commit().unwrap();
            let file = match tuning.tensor_ops() {
                true if c_out.is_multiple_of(32) => "conv/conv3d_mpp.metal",
                false if c_in.is_multiple_of(8) && c_out.is_multiple_of(16) => {
                    "conv/conv3d_mma.metal"
                }
                _ => "conv/conv3d.metal",
            };
            assert_eq!(
                backend_metal::encode::record_fired(false),
                [file],
                "case {at}"
            );
            let raw = handles
                .read(
                    handles.bind(&answer, 0, answer.bytes()).unwrap(),
                    answer.bytes(),
                )
                .unwrap();
            let (got, past) = raw.split_at(o_rows * c_out * 2);
            assert!(
                past.iter().all(|b| *b == 0xa5),
                "case {at} wrote past its rows"
            );
            let size = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
            for (i, (got, want)) in f32s(got).iter().zip(&want).enumerate() {
                assert!(
                    (f64::from(*got) - want).abs() < 0.02 * size,
                    "case {at} voxel {} channel {}: {got}, not {want}",
                    i / c_out,
                    i % c_out
                );
            }
        }
    }
}
