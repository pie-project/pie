#![cfg(feature = "cuda")]
//! Kernels fired by hand over rows no small program lays: each answers a
//! reference written out here.

use crate::common::card::{read, tensor, upload};
use crate::common::{bf16, bf16_bytes, bf16s, f32_bytes, f32s, i32_bytes, i32s};
use backend_cuda::device::{Buffer, Context};
use backend_cuda::kernels_cuda::jit::{Arg, ArgValue, Fire, Launch, kernel};
use poem::Dtype;
use poem_ir::TapKind;

/// `entry` of `file` over `blocks` blocks of `threads`.
fn fired(
    device: &Context,
    (file, entry): (&'static str, &str),
    (blocks, threads, smem): (usize, u32, u32),
    args: &[ArgValue],
) {
    let grid = Launch::grid([blocks as u32, 1, 1], [threads, 1, 1]).smem(smem);
    (device.ctx())
        .fire("test", Fire::at(kernel(file, entry)).apply(grid), args)
        .unwrap_or_else(|why| panic!("{entry} launches: {why}"));
    device.synchronize().expect("the stream drains");
}

fn near(what: &str, got: &[f32], want: &[f32], within: f32) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= within, "{what} [{at}]: {g}, want {w}");
    }
}

/// Memory no kernel has written.
fn unwritten(bytes: usize) -> Buffer {
    upload(&vec![0xff; bytes])
}

/// `gather.segment_pool`: each lane's rows, seated out of order, pooled to
/// their first, their last or their mean, zeros for a lane of none.
#[test]
fn a_segment_pool_answers_the_host_reference() {
    if !crate::common::require_device() {
        return;
    }
    const WIDTH: usize = 300;
    const LANES: [usize; 4] = [3, 0, 1, 6];
    let device = Context::bind(0, None).expect("the device binds");
    let rows: usize = LANES.iter().sum();
    let mut end = rows;
    let seats = LANES.map(|n| {
        end -= n;
        [end, end + n]
    });
    let x: Vec<f32> = (0..rows * WIDTH)
        .map(|i| bf16(((i as u32).wrapping_mul(2_654_435_761) >> 20) as f32 / 4096.0 - 0.5))
        .collect();
    let bounds: Vec<i32> = seats.iter().flatten().map(|&n| n as i32).collect();
    let bounds = upload(&i32_bytes(&bounds));
    for (element, bytes) in [("::pie::bf16", bf16_bytes(&x)), ("float", f32_bytes(&x))] {
        let d_x = upload(&bytes);
        for pooling in 0..3 {
            let y = unwritten(LANES.len() * WIDTH * 4);
            fired(
                &device,
                (
                    "gather/rows.cu",
                    &format!("::pie::gather::segment_pool<{element}>"),
                ),
                (LANES.len(), 128, 0),
                &[
                    tensor(&d_x, rows, WIDTH, Dtype::Bf16).arg(),
                    tensor(&bounds, LANES.len(), 2, Dtype::I32).arg(),
                    tensor(&y, LANES.len(), WIDTH, Dtype::F32).arg(),
                    (WIDTH as i32).arg(),
                    (rows as i32).arg(),
                    (LANES.len() as i32).arg(),
                    pooling.arg(),
                ],
            );
            let want: Vec<f32> = (0..LANES.len() * WIDTH)
                .map(|at| {
                    let [lo, hi] = seats[at / WIDTH];
                    let of = |row: usize| x[row * WIDTH + at % WIDTH];
                    match pooling {
                        _ if lo == hi => 0.0,
                        0 => of(lo),
                        1 => of(hi - 1),
                        _ => (lo..hi).map(of).sum::<f32>() / (hi - lo) as f32,
                    }
                })
                .collect();
            let got = f32s(&read(&y, want.len() * 4));
            near(&format!("{element} pooled {pooling}"), &got, &want, 1e-5);
        }
    }
}

/// `gather.grid_taps` over stills smaller and larger than the table: corners
/// (the grid stretched corner to corner), axes (a unit tap a coordinate) and
/// centres (a tap off the table weighing nothing or reading its edge).
#[test]
fn a_grid_tap_answers_the_host_reference() {
    if !crate::common::require_device() {
        return;
    }
    const SIDE: i32 = 32;
    const GRIDS: [(i32, i32); 4] = [(1, 1), (3, 5), (40, 24), (32, 32)];
    let axis = |index: i32, size: i32, kind: TapKind| -> [(i32, f32); 2] {
        let at = match kind {
            TapKind::Corners => index as f32 * (SIDE - 1) as f32 / (size - 1).max(1) as f32,
            _ => (index as f32 + 0.5) * SIDE as f32 / size as f32 - 0.5,
        };
        [0, 1].map(|t| {
            let tap = at.floor() as i32 + t;
            let off = kind == TapKind::CentresZeros && !(0..SIDE).contains(&tap);
            let weight = (1.0 - (at - at.floor() - t as f32).abs()).max(0.0);
            (tap.clamp(0, SIDE - 1), if off { 0.0 } else { weight })
        })
    };
    let reference = |kind, [row, col, rows, cols]: [i32; 4]| -> Vec<(i32, f32)> {
        if kind == TapKind::Axes {
            return vec![(col.min(SIDE - 1), 1.0), (SIDE + row.min(SIDE - 1), 1.0)];
        }
        let across = axis(col, cols, kind);
        (axis(row, rows, kind).iter())
            .flat_map(|&(h, hw)| across.map(|(w, ww)| (h * SIDE + w, hw * ww)))
            .collect()
    };

    let device = Context::bind(0, None).expect("the device binds");
    let (mut patches, mut positions) = (Vec::new(), Vec::new());
    // (the stills lie behind another tower's 700 patches)
    let mut segments = vec![700];
    for (rows, cols) in GRIDS {
        for (r, c) in (0..rows).flat_map(|r| (0..cols).map(move |c| (r, c))) {
            positions.extend([0, r, c]);
            patches.push([r, c, rows, cols]);
        }
        segments.push(segments[segments.len() - 1] + rows * cols);
    }
    let grids: Vec<i32> = GRIDS.iter().flat_map(|&(r, c)| [1, r, c]).collect();
    let n = patches.len();
    let [positions, grids, segments] =
        [positions, grids, segments].map(|ints| upload(&i32_bytes(&ints)));
    let ints = |buffer: &Buffer| tensor(buffer, 1, 1, Dtype::I32).arg();
    for kind in [
        TapKind::Corners,
        TapKind::Axes,
        TapKind::CentresZeros,
        TapKind::CentresEdge,
    ] {
        let taps = n * kind.taps() as usize;
        let (ids, weights) = (unwritten(taps * 4), unwritten(taps * 4));
        fired(
            &device,
            ("gather/pixels.cu", "::pie::gather::grid_taps"),
            (n.div_ceil(256), 256, 0),
            &[
                ints(&positions),
                ints(&grids),
                ints(&segments),
                ints(&ids),
                ints(&weights),
                (kind.code() as i32).arg(),
                SIDE.arg(),
                (GRIDS.len() as i32).arg(),
                (n as i32).arg(),
            ],
        );
        let (want_ids, want): (Vec<i32>, Vec<f32>) = (patches.iter())
            .flat_map(|&patch| reference(kind, patch))
            .unzip();
        assert_eq!(i32s(&read(&ids, taps * 4)), want_ids, "{kind:?}");
        let got = f32s(&read(&weights, taps * 4));
        near(&format!("{kind:?}"), &got, &want, 1e-6);
    }
}

/// `gather.pixels` in f32: bytes normalized a channel each, laid channel or
/// pixel first, a frame or the frame twice.
#[test]
fn a_patch_s_pixels_land_in_f32_as_the_host_normalizes_them() {
    if !crate::common::require_device() {
        return;
    }
    const SIDE: usize = 14;
    const RGB: usize = 3 * SIDE * SIDE;
    const ROWS: usize = 7;
    let mean = [0.481_454_66f32, 0.457_827_5, 0.408_210_73];
    let std = [0.268_629_54f32, 0.261_302_6, 0.275_777_1];
    let device = Context::bind(0, None).expect("the device binds");
    let bytes: Vec<u8> = (0..ROWS * RGB).map(|i| (i * 37 % 251) as u8).collect();
    let x = upload(&bytes);
    for (chw, frames) in [(true, 1), (true, 2), (false, 1), (false, 2)] {
        let wide = frames * RGB;
        let y = unwritten(ROWS * wide * 4);
        let mut args = vec![
            tensor(&x, ROWS, RGB, Dtype::U8).arg(),
            tensor(&y, ROWS, wide, Dtype::F32).arg(),
            (SIDE as i32).arg(),
            (wide as i32).arg(),
            i32::from(!chw).arg(),
        ];
        args.extend(mean.iter().chain(&std).map(|v| v.arg()));
        let entry = "::pie::gather::pixels<float>";
        fired(&device, ("gather/pixels.cu", entry), (ROWS, 256, 0), &args);
        let want: Vec<f32> = (0..ROWS * wide)
            .map(|at| {
                let (row, col) = (at / wide, at % wide);
                let (channel, pixel) = match chw {
                    true => (col / (frames * SIDE * SIDE), col % (SIDE * SIDE)),
                    false => (col % 3, col % RGB / 3),
                };
                let byte = bytes[row * RGB + 3 * pixel + channel];
                (f32::from(byte) / 255.0 - mean[channel]) / std[channel]
            })
            .collect();
        let got = f32s(&read(&y, want.len() * 4));
        near(&format!("chw {chw}, {frames} frames"), &got, &want, 1e-6);
    }
}

/// `elemwise.rope` by a grid's blocks: each section of a head's pairs turns
/// by its own axis at a ladder of its own, a pair half the turned columns
/// apart, the columns past them untouched.
#[test]
fn a_blocked_rope_turns_each_section_at_its_own_ladder() {
    if !crate::common::require_device() {
        return;
    }
    const ROWS: usize = 5;
    const HEADS: [usize; 2] = [3, 2];
    const HEAD: usize = 80;
    const THETA: f32 = 1.0e4;
    let device = Context::bind(0, None).expect("the device binds");
    let positions: Vec<i32> = (0..ROWS * 3).map(|at| (at * 7 % 46) as i32).collect();
    let at = upload(&i32_bytes(&positions));
    for sections in [[13i32, 13, 13], [0, 12, 28]] {
        let half = sections.iter().sum::<i32>() as usize;
        let held = HEADS.map(|heads| -> Vec<f32> {
            (0..ROWS * heads * HEAD)
                .map(|i| bf16((i * i % 997) as f32 / 498.0 - 1.0))
                .collect()
        });
        let planes = [0, 1].map(|n| upload(&bf16_bytes(&held[n])));
        let plane = |n: usize| tensor(&planes[n], ROWS, HEADS[n] * HEAD, Dtype::Bf16).arg();
        let mut args = vec![plane(0), plane(1), tensor(&at, ROWS, 3, Dtype::I32).arg()];
        args.extend(HEADS.map(|heads| (heads as i32).arg()));
        args.extend([(HEAD as i32).arg(), (2 * half as i32).arg(), THETA.arg()]);
        args.extend(sections.map(|s| s.arg()));
        // (no window: every row turns)
        args.push(ArgValue::ABSENT);
        let entry = "::pie::elemwise::rope_mrope_blocked<::pie::bf16>";
        fired(&device, ("elemwise/rope.cu", entry), (ROWS, 256, 0), &args);
        for ((plane, held), heads) in planes.iter().zip(&held).zip(HEADS) {
            let mut want = held.clone();
            for (n, head) in want.chunks_mut(HEAD).enumerate() {
                let mut pair = 0;
                for (axis, &s) in sections.iter().enumerate() {
                    for j in 0..s {
                        let by = positions[3 * (n / heads) + axis] as f32
                            * THETA.powf(-(j as f32) / s as f32);
                        let (a, b) = (head[pair], head[pair + half]);
                        head[pair] = a * by.cos() - b * by.sin();
                        head[pair + half] = b * by.cos() + a * by.sin();
                        pair += 1;
                    }
                }
            }
            let got = bf16s(&read(plane, held.len() * 2));
            near(&format!("{sections:?}"), &got, &want, 1e-2);
        }
    }
}
