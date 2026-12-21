#![cfg(feature = "device")]
//! A column cut moves its elements' bits, whatever they mean: i32 ids cut
//! on the card land every value exactly (ones an f32 would round among
//! them), two ways and many, and so do the other integer widths.

use backend_cuda::device::{Buffer, Context};
use backend_cuda::kernels_cuda::{Tensor, gather};
use poem::Dtype;
use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
use poem_ir::{BoundAttr, KernelImpl, PassOp};

const ROWS: u32 = 3;
const WIDTH: u32 = 7;
/// The two-way cut's left half, and the many-way cut's pieces.
const LEFT: u32 = 3;
const PIECES: [u32; 3] = [2, 1, 4];

/// The bytes of a `width`-wide cut from column `at` of every row of `x`,
/// rows `WIDTH` elements of `elem` bytes.
fn columns(x: &[u8], elem: usize, at: u32, width: u32) -> Vec<u8> {
    let (at, width, row) = (
        at as usize * elem,
        width as usize * elem,
        WIDTH as usize * elem,
    );
    (x.chunks(row))
        .flat_map(|r| r[at..at + width].to_vec())
        .collect()
}

/// What the card's two-way cut and its many-way slices land of `x`.
fn cut(device: &Context, dtype: Dtype, elem: usize, x: &[u8]) -> Vec<Vec<u8>> {
    let tensor = |buf: &Buffer, width: u32| Tensor::new(buf.ptr(), ROWS, width, dtype);
    let mut d_x = Buffer::zeroed(x.len()).expect("x");
    d_x.write(0, x).expect("x lands");
    let held = |width: u32| Buffer::zeroed(ROWS as usize * width as usize * elem).expect("a piece");
    let (d_l, d_r) = (held(LEFT), held(WIDTH - LEFT));
    gather::split_rows(
        device.ctx(),
        tensor(&d_x, WIDTH),
        LEFT,
        &mut tensor(&d_l, LEFT),
        &mut tensor(&d_r, WIDTH - LEFT),
        1,
    )
    .unwrap_or_else(|why| panic!("{dtype}: the cut launches: {why}"));
    let mut pieces = vec![(d_l, LEFT), (d_r, WIDTH - LEFT)];
    let mut at = 0;
    for width in PIECES {
        let d_y = held(width);
        gather::slice(
            device.ctx(),
            tensor(&d_x, WIDTH),
            at,
            width,
            &mut tensor(&d_y, width),
        )
        .unwrap_or_else(|why| panic!("{dtype}: the slice launches: {why}"));
        pieces.push((d_y, width));
        at += width;
    }
    device.synchronize().expect("the stream drains");
    (pieces.iter())
        .map(|(buf, width)| {
            let mut got = vec![0u8; ROWS as usize * *width as usize * elem];
            buf.read(0, &mut got).expect("a piece reads");
            got
        })
        .collect()
}

#[test]
fn a_column_cut_over_i32_moves_the_exact_values() {
    if !crate::common::require_device() {
        return;
    }
    let device = Context::bind(0, None).expect("the device binds");
    // past 2^24 and either sign: an f32 round trip loses them
    let ids: Vec<i32> = (0..(ROWS * WIDTH) as i32)
        .map(|k| (1 << 24) + 1 + k * 7919 * if k % 2 == 0 { 1 } else { -3 })
        .collect();
    let x: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let got = cut(&device, Dtype::I32, 4, &x);
    let ints = |bytes: &[u8]| -> Vec<i32> {
        (bytes.as_chunks::<4>().0.iter())
            .map(|&b| i32::from_le_bytes(b))
            .collect()
    };
    let row = |r: usize| &ids[r * WIDTH as usize..][..WIDTH as usize];
    let want = |at: u32, width: u32| -> Vec<i32> {
        (0..ROWS as usize)
            .flat_map(|r| row(r)[at as usize..][..width as usize].to_vec())
            .collect()
    };
    assert_eq!(ints(&got[0]), want(0, LEFT), "the left half");
    assert_eq!(ints(&got[1]), want(LEFT, WIDTH - LEFT), "the right half");
    let mut at = 0;
    for (k, width) in PIECES.into_iter().enumerate() {
        assert_eq!(ints(&got[2 + k]), want(at, width), "piece {k}");
        at += width;
    }

    // the other widths of integer, byte for byte
    for (dtype, elem) in [(Dtype::I8, 1), (Dtype::U16, 2), (Dtype::I64, 8)] {
        let x: Vec<u8> = (0..ROWS as usize * WIDTH as usize * elem)
            .map(|k| (k.wrapping_mul(2_654_435_761) >> 7) as u8)
            .collect();
        let got = cut(&device, dtype, elem, &x);
        let mut want = vec![
            columns(&x, elem, 0, LEFT),
            columns(&x, elem, LEFT, WIDTH - LEFT),
        ];
        let mut at = 0;
        for width in PIECES {
            want.push(columns(&x, elem, at, width));
            at += width;
        }
        assert_eq!(got, want, "{dtype}: the pieces are the row's bytes");
    }
}

/// The manifest's cut of i32 ids moves them as 4-byte words, whatever
/// they mean, as its slice does.
#[test]
fn the_manifest_cuts_i32_columns_as_words() {
    let dev = DevSnapshot {
        target: "cuda".into(),
        sm_major: 8,
        sm_minor: 6,
        sm_count: 84,
        max_smem: 101_376,
        max_smem_optin: 101_376,
        max_storage_buffers: 16,
        rows_vec: true,
        max_cluster: 1,
        ..Default::default()
    };
    let entry = |symbol: &str, call: &CallSnapshot| -> String {
        let plan = poem_compiler::kernels::builtin_specs("cuda")
            .iter()
            .filter(|spec| spec.symbol == symbol)
            .find_map(|spec| match &spec.impl_ {
                KernelImpl::PoemConfigure(cfg) => {
                    eval_configure_variants(cfg, call, &dev).expect("it configures")
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("{symbol} launches over i32"));
        let Some(PassOp::Launch(pass)) = plan.passes.first() else {
            panic!("{symbol} launches a kernel");
        };
        pass.entry.clone()
    };
    let call = |symbol: &str, shapes: &[(&str, u32)]| {
        let mut call = CallSnapshot {
            symbol: symbol.into(),
            bucket_rows: ROWS,
            fan: 1,
            ..Default::default()
        };
        for &(name, cols) in shapes {
            call.dtypes.insert(name.into(), Dtype::I32);
            call.rows.insert(name.into(), ROWS);
            call.cols.insert(name.into(), cols);
            call.strides.insert(name.into(), cols);
        }
        call
    };
    let mut split = call(
        "gather.split_cols",
        &[("x", WIDTH), ("o0", LEFT), ("o1", WIDTH - LEFT)],
    );
    split
        .attrs
        .insert("aligned16".into(), BoundAttr::Bool(true));
    assert_eq!(
        entry("gather.split_cols", &split),
        "::pie::gather::split_rows<::pie::u32>"
    );
    let mut slice = call("gather.slice", &[("x", WIDTH), ("y", 4)]);
    slice.attrs.insert("offset".into(), BoundAttr::U32(3));
    slice.attrs.insert("width".into(), BoundAttr::U32(4));
    assert_eq!(
        entry("gather.slice", &slice),
        "::pie::gather::select<::pie::u32>"
    );
}
