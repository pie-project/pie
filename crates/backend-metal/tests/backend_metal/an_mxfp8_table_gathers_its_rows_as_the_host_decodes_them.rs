#![cfg(target_vendor = "apple")]

//! An MXFP8 table's rows side by side (DeepSeek-V4.1's Engram tables, kept
//! as released): e4m3 codes, an e8m0 exponent a 1x32 block, decoded on the
//! gather. Every e4m3 byte, under exponents across the range, lands the bf16
//! the host's decode lands (the code in f32 times `2^(e - 127)`, rounded
//! once); an id past the table lands zeros.

use crate::common::f32_to_bf16_bits;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use checkpoint::codec::{e8m0::exp2_e8m0, fp8::fp8_e4m3_to_f32};
use poem_ir::Dtype;

#[test]
fn an_mxfp8_table_gathers_its_rows_as_the_host_decodes_them() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let ctx = Context::bind().expect("a device");
    // 8 rows of 256: rows 0 and 1 hold every byte once, the rest a scramble.
    let (rows, width) = (8u32, 256u32);
    let codes: Vec<u8> = (0..rows * width)
        .map(|i| {
            if i < 256 {
                i as u8
            } else if i < 512 {
                (255 - (i - 256)) as u8
            } else {
                (i.wrapping_mul(2_654_435_761) >> 13) as u8
            }
        })
        .collect();
    // Exponents from 2^-20 to 2^+20 across the blocks.
    let blocks = width / 32;
    let exps: Vec<u8> = (0..rows * blocks)
        .map(|i| (107 + (i * 7) % 41) as u8)
        .collect();
    // Hashed ids as an Engram gather reads them: 3 a token, one past the table.
    let ids: Vec<i32> = vec![0, 1, 2, 3, 4, 5, 6, 7, 1, 0, 8, 5];
    let heads = 3u32;
    let tokens = ids.len() as u32 / heads;

    let buf = |bytes: &[u8]| {
        let mut b = Buffer::zeroed(&ctx, bytes.len() as u64).unwrap();
        b.write(0, bytes).unwrap();
        b
    };
    let cb = buf(&codes);
    let eb = buf(&exps);
    let ib = buf(&ids
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>());
    let out_elems = u64::from(tokens * heads * width);
    let yb = Buffer::zeroed(&ctx, out_elems * 2).unwrap();
    let (pipelines, handles) = (Pipelines::new(), Handles::new());
    let frame = ctx.frame().unwrap();
    {
        let sink = Sink::new(&ctx, &frame, &pipelines, &handles);
        let t = |b: &Buffer, rows, width, dtype| {
            Tensor::new(handles.bind(b, 0, b.bytes()).unwrap(), rows, width, dtype)
        };
        backend_metal::kernels_metal::gather::embed_concat_mxfp8(
            &sink,
            t(&ib, tokens, heads, Dtype::I32),
            t(&cb, rows, width, Dtype::E4m3),
            t(&eb, rows, blocks, Dtype::E8m0),
            None,
            rows,
            0,
            t(&yb, tokens, heads * width, Dtype::Bf16),
        )
        .expect("the rows gather");
    }
    frame.commit().unwrap();
    let got = yb.as_slice(0, (out_elems * 2) as usize).unwrap();
    let mut checked = 0;
    for (slot, &id) in ids.iter().enumerate() {
        for c in 0..width as usize {
            let at = (slot * width as usize + c) * 2;
            let have = u16::from_le_bytes([got[at], got[at + 1]]);
            let want = if (0..rows as i32).contains(&id) {
                let r = id as usize;
                let code = fp8_e4m3_to_f32(codes[r * width as usize + c]);
                let e = exp2_e8m0(exps[r * blocks as usize + c / 32]);
                f32_to_bf16_bits(code * e)
            } else {
                0
            };
            let nan = |b: u16| (b & 0x7f80) == 0x7f80 && (b & 0x7f) != 0;
            if nan(want) {
                assert!(nan(have), "id {id} column {c}: want NaN, have {have:#06x}");
            } else {
                assert_eq!(
                    have,
                    want,
                    "id {id} column {c}: byte {:#04x}",
                    if id >= 0 && id < rows as i32 {
                        codes[id as usize * width as usize + c]
                    } else {
                        0
                    }
                );
            }
            checked += 1;
        }
    }
    assert_eq!(checked, ids.len() * width as usize);
}
