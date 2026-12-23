#![cfg(target_vendor = "apple")]
//! What moves a plane's voxels without weights answers a host reference over
//! two clips of a fire: a bilinear resize, a block's largest value, and
//! windows (padded, whole and one across an axis) with their bounds and
//! their inverse.

use crate::common::{bytes, f32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::conv::resample::{max_down, resize_bilinear, unwindows, windows};
use poem_ir::{Dtype, Tiling};

const C: usize = 5;
/// What bf16 `0xa5a5` holds.
const UNWRITTEN: f32 = f32::from_bits(0xa5a5_0000);

fn table(clips: &[[usize; 3]]) -> (Vec<u8>, usize) {
    let mut rows = 0;
    let mut out = Vec::new();
    for clip in clips {
        out.extend(
            clip.iter()
                .chain([&rows])
                .flat_map(|&n| (n as i32).to_le_bytes()),
        );
        rows += clip.iter().product::<usize>();
    }
    (out, rows)
}

/// Each voxel of `clips`: its clip, that clip's first row, its place.
fn voxels(clips: &[[usize; 3]]) -> Vec<(usize, usize, [usize; 3])> {
    let mut first = 0;
    let mut out = Vec::new();
    for (l, &[t, h, w]) in clips.iter().enumerate() {
        out.extend((0..t * h * w).map(|r| (l, first, [r / (h * w), r / w % h, r % w])));
        first += t * h * w;
    }
    out
}

#[test]
fn a_resampled_plane_answers_its_host_reference() {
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
    let at = |b: &Buffer, rows: usize, width: usize, dtype: Dtype| {
        let handle = handles.bind(b, 0, b.bytes()).unwrap();
        Tensor::new(handle, rows as u32, width as u32, dtype)
    };
    let read = |b: &Buffer| {
        handles
            .read(handles.bind(b, 0, b.bytes()).unwrap(), b.bytes())
            .unwrap()
    };
    let fire = |encode: &dyn Fn(&Sink<'_>)| {
        let frame = dev.frame().unwrap();
        encode(&Sink::new(&dev, &frame, &pipes, &handles));
        frame.commit().unwrap();
    };
    let clips = [[3usize, 6, 10], [2, 4, 7]];
    let (grid, rows) = table(&clips);
    let x = vals(rows * C, 3);
    let (xb, gb) = (upload(&bytes(&x)), upload(&grid));
    let (xt, gt) = (at(&xb, rows, C, Dtype::Bf16), at(&gb, 2, 4, Dtype::I32));
    let cell = |first: usize, [_, h, w]: [usize; 3], [a, b, c]: [usize; 3], col: usize| {
        x[(first + (a * h + b) * w + c) * C + col]
    };
    let firsts = [0, clips[0].iter().product::<usize>()];

    for align in [false, true] {
        let out = [[3, 9, 4], [2, 1, 21]];
        let (o_grid, o_rows) = table(&out);
        let (ob, yb) = (upload(&o_grid), upload(&vec![0xa5; o_rows * C * 2]));
        fire(&|sink| {
            let y = at(&yb, o_rows, C, Dtype::Bf16);
            resize_bilinear(sink, xt, gt, align, at(&ob, 2, 4, Dtype::I32), y, [0, 0]).unwrap();
        });
        let taps = |n: usize, out: usize, o: usize| {
            let src = match (align, out) {
                (true, 1) => 0.0,
                (true, _) => o as f64 * (n - 1) as f64 / (out - 1) as f64,
                _ => ((o as f64 + 0.5) * n as f64 / out as f64 - 0.5).max(0.0),
            };
            let lo = (src as usize).min(n - 1);
            [
                (lo, 1.0 - (src - lo as f64)),
                ((lo + 1).min(n - 1), src - lo as f64),
            ]
        };
        let got = f32s(&read(&yb));
        for (row, (l, _, [t, h, w])) in voxels(&out).into_iter().enumerate() {
            for col in 0..C {
                let mut want = 0.0;
                for (b, bw) in taps(clips[l][1], out[l][1], h) {
                    for (c, cw) in taps(clips[l][2], out[l][2], w) {
                        want += bw * cw * f64::from(cell(firsts[l], clips[l], [t, b, c], col));
                    }
                }
                let got = f64::from(got[row * C + col]);
                assert!(
                    (got - want).abs() < 0.02,
                    "align {align}, row {row}: {got}, not {want}"
                );
            }
        }
    }

    // The first clip's three frames pad to four, at its front.
    let out = [[2, 3, 5], [1, 2, 3]];
    let (o_grid, o_rows) = table(&out);
    let (ob, yb) = (upload(&o_grid), upload(&vec![0xa5; o_rows * C * 2]));
    fire(&|sink| {
        let y = at(&yb, o_rows, C, Dtype::Bf16);
        max_down(
            sink,
            xt,
            gt,
            [2, 2, 2],
            at(&ob, 2, 4, Dtype::I32),
            y,
            [0, 0],
        )
        .unwrap();
    });
    let got = f32s(&read(&yb));
    for (row, (l, _, [t, h, w])) in voxels(&out).into_iter().enumerate() {
        for col in 0..C {
            let want = (0..8)
                .filter_map(|tap| {
                    let from = (t * 2 + tap / 4).checked_sub(clips[l][0] % 2)?;
                    let place = [from, h * 2 + tap / 2 % 2, w * 2 + tap % 2];
                    Some(cell(firsts[l], clips[l], place, col))
                })
                .fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(got[row * C + col], want, "the largest of row {row}");
        }
    }

    for size in [[4, 4], [2, 1], [0, 3]] {
        let tiling = Tiling {
            size,
            share: [4, 1],
        };
        let (mut want, mut bounds) = (Vec::new(), vec![0i32]);
        for (l, clip) in clips.iter().enumerate() {
            let plane = [clip[1] as u32, clip[2] as u32];
            let [wh, ww] = tiling.window(plane).map(|n| n as usize);
            let [nh, nw] = tiling.across(plane).map(|n| n as usize);
            for window in 0..clip[0] * nh * nw {
                let (t, a, b) = (window / (nh * nw), window / nw % nh, window % nw);
                for of in 0..wh * ww {
                    let (h, w) = (a * wh + of / ww, b * ww + of % ww);
                    let held = h < clip[1] && w < clip[2];
                    want.extend((0..C).map(|col| {
                        if held {
                            cell(firsts[l], *clip, [t, h, w], col)
                        } else {
                            0.0
                        }
                    }));
                }
                bounds.push((want.len() / C) as i32);
            }
        }
        // Three rows, left as they were, and two bounds past the last window's.
        want.extend([UNWRITTEN; 3 * C]);
        bounds.extend([*bounds.last().unwrap(); 2]);
        let (yb, pb) = (
            upload(&vec![0xa5; want.len() * 2]),
            upload(&vec![0xa5; bounds.len() * 4]),
        );
        let back = upload(&vec![0xa5; rows * C * 2]);
        let y = at(&yb, want.len() / C, C, Dtype::Bf16);
        fire(&|sink| {
            let indptr = at(&pb, bounds.len(), 1, Dtype::I32);
            windows(sink, xt, gt, size, y, indptr, 0).unwrap();
        });
        fire(&|sink| {
            unwindows(sink, y, gt, size, at(&back, rows, C, Dtype::Bf16), 0).unwrap();
        });
        assert_eq!(f32s(&read(&yb)), want, "windows of {size:?}");
        let held: Vec<u8> = bounds.iter().flat_map(|n| n.to_le_bytes()).collect();
        assert_eq!(read(&pb), held, "the bounds of windows of {size:?}");
        assert_eq!(f32s(&read(&back)), x, "back from windows of {size:?}");
    }
}
