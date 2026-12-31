#![cfg(feature = "device")]

use crate::common::card::{read, tensor, upload};
use crate::common::{f32_bytes, i32_bytes, i32s};
use backend_cuda::device::Context;
use backend_cuda::kernels_cuda::jit::{Arg, ArgValue, Fire, Launch, kernel};
use poem::Dtype;

/// A ranking's keys tied at the cut fill its budget by index, by a row's
/// select and the split one alike; a NaN of either sign is never taken, and
/// none is named past those taken.
#[test]
fn tied_keys_fill_the_index_budget_by_index() {
    if !crate::common::require_device() {
        return;
    }
    const STRIDE: usize = 8;
    const KEEP: usize = 3;
    let device = Context::bind(0, None).expect("the device binds");
    let (nan, neg) = (f32::NAN, -f32::NAN);
    let rows: [(&[f32], [i32; KEEP]); 7] = [
        (&[3.0, 0.0, 0.0, 0.0, 0.0], [0, 1, 2]),
        (&[1.0, 1.0, 1.0, 1.0, 1.0], [0, 1, 2]),
        (&[3.0, 1.0, 2.0, 1.0, 0.0], [0, 1, 2]),
        (&[5.0, 4.0], [0, 1, -1]),
        (&[nan, 1.0, nan, nan, 2.0], [1, 4, -1]),
        (&[neg, 1.0, neg, neg, 2.0], [1, 4, -1]),
        (&[nan, neg, nan, nan, neg], [-1, -1, -1]),
    ];
    let n = rows.len();
    let mut scores = vec![0.0f32; n * STRIDE];
    for (r, (row, _)) in rows.iter().enumerate() {
        scores[r * STRIDE..][..row.len()].copy_from_slice(row);
    }
    let scores = upload(&f32_bytes(&scores));
    let indptr: Vec<i32> = (0..=n as i32).collect();
    let lens = rows.map(|(row, _)| row.len() as i32);
    let (queries, pages, lens) = (
        upload(&i32_bytes(&indptr)),
        upload(&i32_bytes(&indptr)),
        upload(&i32_bytes(&lens)),
    );
    let want: Vec<i32> = rows.iter().flat_map(|(_, keep)| *keep).collect();
    for (entry, threads, smem, ranks) in [
        ("pie_index_select_rows", 256, 0, None),
        (
            "pie_index_select_split",
            512,
            34_032 + STRIDE as u32 * 4,
            Some(1i32),
        ),
    ] {
        let picked = upload(&vec![0x07; n * KEEP * 4]);
        let mut args = vec![
            tensor(&queries, n + 1, 1, Dtype::U32).arg(),
            tensor(&pages, n + 1, 1, Dtype::U32).arg(),
            tensor(&lens, n, 1, Dtype::U32).arg(),
            tensor(&scores, n, STRIDE, Dtype::F32).arg(),
            ArgValue::ABSENT,
            (n as i32).arg(),
            16i32.arg(),
            (STRIDE as i32).arg(),
            (KEEP as i32).arg(),
            1i32.arg(),
            (n as i32).arg(),
        ];
        args.extend(ranks.map(|ranks| ranks.arg()));
        args.push(tensor(&picked, n, KEEP, Dtype::I32).arg());
        let path = format!("::pie::attn::index::{entry}");
        let grid = Launch::grid([n as u32, 1, 1], [threads, 1, 1]).smem(smem);
        (device.ctx())
            .fire(
                "attn.index_topk",
                Fire::at(kernel("attn/index/select.cu", &path)).apply(grid),
                &args,
            )
            .expect("the select launches");
        device.synchronize().expect("the stream drains");
        assert_eq!(i32s(&read(&picked, n * KEEP * 4)), want, "{entry}");
    }
}
