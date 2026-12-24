#![cfg(feature = "device")]
//! A class's cut of a scaled plane ends rounded up, so its last row may be
//! the next class's first: three strided stages down (729/4096 of the
//! voxels), a clip of 57,600 is cut 10,252 rows and the next class's start
//! at row 10,251. A convolution, on each of its kernels, over the earlier
//! class's cut answers its clip's rows and leaves that row as the next class
//! wrote it; a frame-cache gather leaves a row of no clip so too.

use backend_cuda::device::{Buffer, Context};
use backend_cuda::kernels_cuda::conv::{Conv3d, ConvPath, cache_gather, conv3d_on};
use backend_cuda::kernels_cuda::{RecurrentPool, Segments, Snapshots, Tensor};
use poem::Dtype;

/// The earlier class's one clip, `[t, h, w, first row]`: six rows.
const CLIP: [i32; 4] = [1, 2, 3, 0];
const CLIP_ROWS: usize = 6;
/// Its cut, one row past its clip: the next class's first.
const CUT: usize = CLIP_ROWS + 1;
const C: usize = 16;
/// What the next class wrote in its first row, byte for byte.
const HELD: u8 = 0xa5;

fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn f32_of(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn values(n: usize, seed: u32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 8;
            bf16((h % 2001) as f32 / 1000.0 - 1.0)
        })
        .collect()
}

fn upload(data: &[u8]) -> Buffer {
    let mut buf = Buffer::zeroed(data.len().max(16)).expect("a buffer");
    buf.write(0, data).expect("it lands");
    buf
}

fn bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|b| b.to_le_bytes()).collect()
}

fn ints(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|n| n.to_le_bytes()).collect()
}

/// The cut's rows as the card left them, the next class's row held before.
fn landed(out: &Buffer) -> Vec<Vec<u16>> {
    let mut raw = vec![0u8; CUT * C * 2];
    out.read(0, &mut raw).expect("it reads back");
    raw.chunks(C * 2)
        .map(|row| {
            row.chunks(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect()
        })
        .collect()
}

fn held_row_stands(rows: &[Vec<u16>], what: &str) {
    let held = u16::from_le_bytes([HELD, HELD]);
    assert!(
        rows[CLIP_ROWS].iter().all(|b| *b == held),
        "{what}: the next class's first row was written"
    );
}

fn convolution(device: &Context, path: ConvPath, depthwise: bool) {
    let what = format!("{path:?}{}", if depthwise { " depthwise" } else { "" });
    let x = values(CLIP_ROWS * C, 1);
    let per = if depthwise { 1 } else { C };
    let w = values(C * per, 2);
    let (d_x, d_w, d_grid) = (upload(&bytes(&x)), upload(&bytes(&w)), upload(&ints(&CLIP)));
    let d_o = upload(&vec![HELD; CUT * C * 2]);
    let t = |buf: &Buffer, rows: usize, width: usize, dtype| {
        Tensor::new(buf.ptr(), rows as u32, width as u32, dtype)
    };
    let conv = Conv3d {
        depthwise,
        ..Conv3d::conv2d([1, 1], [1, 1], [0, 0])
    };
    conv3d_on(
        device.ctx(),
        path,
        t(&d_x, CLIP_ROWS, C, Dtype::Bf16),
        t(&d_grid, 1, 4, Dtype::I32),
        t(&d_w, C, per, Dtype::Bf16),
        None,
        conv,
        None,
        &mut t(&d_o, CUT, C, Dtype::Bf16),
        t(&d_grid, 1, 4, Dtype::I32),
        [0, 0],
    )
    .unwrap_or_else(|why| panic!("{what}: it launches: {why}"));
    device.synchronize().expect("the stream drains");
    let rows = landed(&d_o);
    held_row_stands(&rows, &what);
    for (r, row) in rows.iter().take(CLIP_ROWS).enumerate() {
        for (n, got) in row.iter().enumerate() {
            let want: f32 = if depthwise {
                f32_of(x[r * C + n]) * f32_of(w[n])
            } else {
                (0..C)
                    .map(|c| f32_of(x[r * C + c]) * f32_of(w[n * C + c]))
                    .sum()
            };
            assert!(
                (f32_of(*got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                "{what}: row {r} [{n}] is {}, the host's {want}",
                f32_of(*got)
            );
        }
    }
}

fn frame_cache(device: &Context) {
    // Two frames of the clip's 2 x 3 plane, from the slab's one slot: the
    // cache's first 12 rows; the cut is one row past them.
    const FRAMES: usize = 2;
    let plane = (CLIP[1] * CLIP[2]) as usize;
    let rows = FRAMES * plane;
    let slab = values(rows * C, 3);
    let (d_slab, d_ids, d_lanes, d_grid) = (
        upload(&bytes(&slab)),
        upload(&ints(&[0])),
        upload(&ints(&[0])),
        upload(&ints(&CLIP)),
    );
    let d_cache = upload(&vec![HELD; (rows + 1) * C * 2]);
    let pool = RecurrentPool {
        slab: Tensor::new(d_slab.ptr(), 1, (rows * C) as u32, Dtype::Bf16),
        slot_ids: Tensor::new(d_ids.ptr(), 1, 1, Dtype::I32),
        slot_stride_elems: (rows * C) as i64,
        conv_slab: Tensor::ABSENT,
        conv_stride: 0,
        write_state: false,
        write_state_mask: Tensor::ABSENT,
        commit_len: Tensor::ABSENT,
        begin_at: Tensor::ABSENT,
        fused_decay: false,
        segments: Segments::ONE,
        snapshots: Snapshots::NONE,
    };
    cache_gather(
        device.ctx(),
        &pool,
        Tensor::new(d_lanes.ptr(), 1, 1, Dtype::I32),
        0,
        Tensor::new(d_grid.ptr(), 1, 4, Dtype::I32),
        FRAMES as u32,
        &mut Tensor::new(d_cache.ptr(), (rows + 1) as u32, C as u32, Dtype::Bf16),
    )
    .unwrap_or_else(|why| panic!("the gather launches: {why}"));
    device.synchronize().expect("the stream drains");
    let mut raw = vec![0u8; (rows + 1) * C * 2];
    d_cache.read(0, &mut raw).expect("it reads back");
    assert_eq!(raw[..rows * C * 2], bytes(&slab)[..], "the clip's frames");
    assert!(
        raw[rows * C * 2..].iter().all(|b| *b == HELD),
        "the gather wrote a row of no clip"
    );
}

#[test]
fn a_class_s_scaled_cut_leaves_the_next_class_s_first_row_alone() {
    if !crate::common::require_device() {
        return;
    }
    let device = Context::bind(0, None).expect("the device binds");
    convolution(&device, ConvPath::Direct, false);
    convolution(&device, ConvPath::TensorCore, false);
    convolution(&device, ConvPath::Auto, true);
    frame_cache(&device);
}
