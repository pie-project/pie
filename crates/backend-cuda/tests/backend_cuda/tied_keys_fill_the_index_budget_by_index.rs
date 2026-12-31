#![cfg(feature = "device")]
//! A ranking's keys tied at the cut fill its budget by index, by a row's
//! select and the split one alike:
//! scores 3 0 0 0 0 keep the first two zeros beside the three; all equal
//! keep the first three; 3 1 2 1 0 keep the first of the two ones; two keys
//! keep both. A NaN, of either sign, is never taken, and none is named past
//! those taken (the selection starts as other ids).

use backend_cuda::device::{Buffer, Context};
use backend_cuda::kernels_cuda::Tensor;
use backend_cuda::kernels_cuda::jit::{Arg, ArgValue, Fire, Launch, kernel};
use poem::Dtype;

const STRIDE: usize = 8;
const KEEP: usize = 3;

#[test]
fn tied_keys_fill_the_index_budget_by_index() {
    if !crate::common::require_device() {
        return;
    }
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
    let upload = |data: Vec<u8>| {
        let mut buf = Buffer::zeroed(data.len()).expect("a buffer");
        buf.write(0, &data).expect("it lands");
        buf
    };
    let u32s = |v: &[u32]| upload(v.iter().flat_map(|x| x.to_le_bytes()).collect());
    let mut scores = vec![0.0f32; n * STRIDE];
    for (r, (row, _)) in rows.iter().enumerate() {
        scores[r * STRIDE..][..row.len()].copy_from_slice(row);
    }
    let d_scores = upload(scores.iter().flat_map(|x| x.to_le_bytes()).collect());
    // A request a row, one page each, as long as its row's keys.
    let indptr: Vec<u32> = (0..=n as u32).collect();
    let lens: Vec<u32> = rows.iter().map(|(row, _)| row.len() as u32).collect();
    let (d_qo, d_pages, d_lens) = (u32s(&indptr), u32s(&indptr), u32s(&lens));
    let want: Vec<i32> = rows.iter().flat_map(|(_, keep)| *keep).collect();
    let t = |buf: &Buffer, rows: usize, width: usize, dtype| {
        Tensor::new(buf.ptr(), rows as u32, width as u32, dtype)
    };
    // Each select: a row's (`select_top`), and the split select a row a
    // CTA (`index_select_split` with no cluster, as below sm_90; its
    // shared memory a header and the row's scores).
    let selects = [
        ("pie_index_select_rows", 256, 0, None),
        (
            "pie_index_select_split",
            512,
            34_032 + STRIDE as u32 * 4,
            Some(1i32),
        ),
    ];
    for (entry, threads, smem, ranks) in selects {
        let d_sel = upload(vec![0x07u8; n * KEEP * 4]);
        let mut args = vec![
            t(&d_qo, n + 1, 1, Dtype::U32).arg(),
            t(&d_pages, n + 1, 1, Dtype::U32).arg(),
            t(&d_lens, n, 1, Dtype::U32).arg(),
            t(&d_scores, n, STRIDE, Dtype::F32).arg(),
            ArgValue::ABSENT,
            (n as i32).arg(),
            16i32.arg(),
            (STRIDE as i32).arg(),
            (KEEP as i32).arg(),
            1i32.arg(),
            (n as i32).arg(),
        ];
        args.extend(ranks.map(|ranks| ranks.arg()));
        args.push(t(&d_sel, n, KEEP, Dtype::I32).arg());
        (device.ctx())
            .fire(
                "attn.index_topk",
                Fire::at(kernel(
                    "attn/index/select.cu",
                    &format!("::pie::attn::index::{entry}"),
                ))
                .apply(Launch::grid([n as u32, 1, 1], [threads, 1, 1]).smem(smem)),
                &args,
            )
            .expect("the select launches");
        device.synchronize().expect("the stream drains");
        let mut raw = vec![0u8; n * KEEP * 4];
        d_sel.read(0, &mut raw).expect("it reads back");
        let got: Vec<i32> = (raw.chunks(4))
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(got, want, "{entry}");
    }
}
