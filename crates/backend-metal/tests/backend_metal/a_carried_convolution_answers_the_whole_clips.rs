#![cfg(target_vendor = "apple")]
//! A causal convolution over a clip cut into fires, each reading the frames
//! the last one left, answers the host's over the clip whole: two clips of
//! different planes a fire, of one frame and of more than the taps reach, on
//! every kernel that runs it.

use crate::common::{bytes, f32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::conv::conv3d::{Conv3d, conv3d};
use backend_metal::kernels_metal::conv::resample::{cache_gather, cache_store};
use backend_metal::kernels_metal::{StateMap, Tensor};
use poem_ir::{Dtype, PadMode};

#[test]
fn a_carried_convolution_answers_the_whole_clips() {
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
    let bound = |b: &Buffer, rows: usize, width: usize, dtype: Dtype| {
        let handle = handles.bind(b, 0, b.bytes()).unwrap();
        Tensor::new(handle, rows as u32, width as u32, dtype)
    };
    let words =
        |v: &[usize]| -> Vec<u8> { (v.iter()).flat_map(|&n| (n as i32).to_le_bytes()).collect() };
    let (c_in, c_out, carried) = (8usize, 16usize, 2usize);
    let planes = [[6usize, 9usize], [5, 4]];
    // Each fire's frames of each clip, the last longer than the carry.
    let fires = [[1usize, 1usize], [2, 1], [1, 3]];
    let frames = [4, 5];
    let x: Vec<Vec<f32>> = (planes.iter().zip(frames).zip([7, 23]))
        .map(|(([h, w], t), seed)| vals(t * h * w * c_in, seed))
        .collect();
    let w = vals(c_out * 27 * c_in, 19);

    let wb = upload(&bytes(&w));
    let plain = backend_metal::chip::tuning("", false);
    for tuning in [plain.clone(), plain.with_family(dev.family())] {
        // A record a clip, cut into pieces of 40 voxels a chunk each, the pieces
        // of the two interleaved and out of order.
        let (stride, piece, pieces) = (carried * 6 * 9 * c_in, 40, 3);
        let slab = upload(&vec![0; 2 * pieces * piece * c_in * 2]);
        let map = upload(
            &StateMap {
                piece_atoms: piece as u32,
                pieces: pieces as u32,
                ..StateMap::whole((piece * c_in) as u64)
            }
            .bytes(),
        );
        let slots = upload(&words(&[5, 0, 2, 1, 4, 3]));
        let mut done = [0usize; 2];
        for lens in fires {
            let (mut grid, mut fed, mut want, mut rows, mut held) = (vec![], vec![], vec![], 0, 0);
            for clip in 0..2 {
                let ([h, wide], t) = (planes[clip], lens[clip]);
                let plane = h * wide;
                grid.extend([t, h, wide, rows]);
                fed.extend_from_slice(&x[clip][done[clip] * plane * c_in..][..t * plane * c_in]);
                rows += t * plane;
                held += carried * plane;
                for row in 0..t * plane {
                    let at = [done[clip] + row / plane, row / wide % h, row % wide];
                    let mut sums = vec![0f64; c_out];
                    for tap in 0..27 {
                        let from = [at[0] + tap / 9, at[1] + tap / 3 % 3, at[2] + tap % 3];
                        if from[0] < 2
                            || from[1] < 1
                            || from[2] < 1
                            || from[1] > h
                            || from[2] > wide
                        {
                            continue;
                        }
                        let voxel = ((from[0] - 2) * h + from[1] - 1) * wide + from[2] - 1;
                        for (n, sum) in sums.iter_mut().enumerate() {
                            *sum += (0..c_in)
                                .map(|c| {
                                    f64::from(x[clip][voxel * c_in + c])
                                        * f64::from(w[(n * 27 + tap) * c_in + c])
                                })
                                .sum::<f64>();
                        }
                    }
                    want.extend(sums);
                }
                done[clip] += t;
            }
            let (xb, gb) = (upload(&bytes(&fed)), upload(&words(&grid)));
            let cache = upload(&vec![0xa5; held * c_in * 2]);
            // Three rows past the last clip's: left as they were.
            let out = upload(&vec![0xa5; (rows + 3) * c_out * 2]);
            let frame = dev.frame().unwrap();
            let sink = Sink::new(&dev, &frame, &pipes, &handles);
            let slab = bound(&slab, 2, stride, Dtype::Bf16);
            let slots = bound(&slots, 2, pieces, Dtype::I32);
            let map = bound(&map, 1, StateMap::HEAD + 1, Dtype::U64);
            let grid = bound(&gb, 2, 4, Dtype::I32);
            let x = bound(&xb, rows, c_in, Dtype::Bf16);
            let cache = bound(&cache, held, c_in, Dtype::Bf16);
            cache_gather(&sink, slab, slots, map, grid, carried as u32, cache).unwrap();
            conv3d(
                &sink,
                &tuning,
                x,
                grid,
                bound(&wb, c_out, 27 * c_in, Dtype::Bf16),
                None,
                Some(cache),
                Conv3d {
                    k: [3; 3],
                    stride: [1; 3],
                    pad: [2, 1, 1],
                    pad_back: [0, 1, 1],
                    causal_t: true,
                    pad_mode: [PadMode::Zero; 3],
                    dilation: [1; 3],
                    depthwise: false,
                },
                grid,
                bound(&out, rows + 3, c_out, Dtype::Bf16),
                [0; 2],
            )
            .unwrap();
            cache_store(&sink, x, cache, slots, map, grid, carried as u32, slab, 0).unwrap();
            frame.commit().unwrap();
            let raw = handles
                .read(handles.bind(&out, 0, out.bytes()).unwrap(), out.bytes())
                .unwrap();
            assert!(
                raw[rows * c_out * 2..].iter().all(|b| *b == 0xa5),
                "a row of no clip was written"
            );
            let size = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
            for (cell, (got, want)) in f32s(&raw).iter().zip(&want).enumerate() {
                assert!(
                    (f64::from(*got) - want).abs() < 0.02 * size,
                    "frames {lens:?} cell {cell}: {got}, not {want}"
                );
            }
        }
    }
}
