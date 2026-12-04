#![cfg(target_vendor = "apple")]

//! A tensor-parallel rank's band of a vocab-split MXFP8 table (an Engram
//! table cut on its rows, TP=2): the trace gathers each rank's band over the
//! whole vocabulary and sums the ranks' gathers with an all-reduce, so a
//! rank lands the rows of ids in its band (read past the band's start) and
//! zeros for every other. Summed over the ranks, the gathers are the whole
//! table's, id for id, on random ids (some past the table).

use crate::common::bf16_bits_to_f32;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::gather::{band_start, embed_concat_mxfp8};
use poem_ir::Dtype;

#[test]
fn a_vocab_split_mxfp8_table_sums_to_the_whole_over_its_ranks() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let ctx = Context::bind().expect("a device");
    let (vocab, width, world) = (16u32, 64u32, 2u32);
    let local = vocab / world;
    let blocks = width / 32;
    let mut seed = 0x9e37_79b9_u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    // Codes clear of e4m3's NaN (0x7f / 0xff), exponents near 2^0.
    let codes: Vec<u8> = (0..vocab * width)
        .map(|_| (next() % 0x7f) as u8 | if next() % 2 == 0 { 0x80 } else { 0 })
        .collect();
    let exps: Vec<u8> = (0..vocab * blocks)
        .map(|_| 120 + (next() % 15) as u8)
        .collect();
    let heads = 3u32;
    let tokens = 11u32;
    let ids: Vec<i32> = (0..tokens * heads)
        .map(|_| (next() % (vocab + 3)) as i32 - 1)
        .collect();

    let buf = |bytes: &[u8]| {
        let mut b = Buffer::zeroed(&ctx, bytes.len().max(1) as u64).unwrap();
        b.write(0, bytes).unwrap();
        b
    };
    let ib = buf(&ids
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>());
    let out = u64::from(tokens * heads * width);
    // The whole table, then each rank's band of it.
    let gather = |rows: u32, first: u32, offset: u32| {
        let cb = buf(&codes[(first * width) as usize..((first + rows) * width) as usize]);
        let eb = buf(&exps[(first * blocks) as usize..((first + rows) * blocks) as usize]);
        let yb = Buffer::zeroed(&ctx, out * 2).unwrap();
        let (pipelines, handles) = (Pipelines::new(), Handles::new());
        let frame = ctx.frame().unwrap();
        {
            let sink = Sink::new(&ctx, &frame, &pipelines, &handles);
            let t = |b: &Buffer, rows, width, dtype| {
                Tensor::new(handles.bind(b, 0, b.bytes()).unwrap(), rows, width, dtype)
            };
            embed_concat_mxfp8(
                &sink,
                t(&ib, tokens, heads, Dtype::I32),
                t(&cb, rows, width, Dtype::E4m3),
                t(&eb, rows, blocks, Dtype::E8m0),
                None,
                rows,
                offset,
                t(&yb, tokens, heads * width, Dtype::Bf16),
            )
            .expect("the rows gather");
        }
        frame.commit().unwrap();
        let got = yb.as_slice(0, (out * 2) as usize).unwrap();
        got.as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_bits_to_f32(u16::from_le_bytes(*b)))
            .collect::<Vec<f32>>()
    };
    let whole = gather(vocab, 0, band_start(vocab, vocab, 0));
    let mut summed = vec![0f32; whole.len()];
    for rank in 0..world {
        let offset = band_start(local, vocab, rank);
        assert_eq!(
            offset,
            rank * local,
            "rank {rank}'s band starts past the ranks before it"
        );
        let band = gather(local, offset, offset);
        for (sum, v) in summed.iter_mut().zip(&band) {
            *sum += v;
        }
    }
    assert!(
        whole.iter().any(|v| *v != 0.0),
        "the whole gather lands rows"
    );
    for (k, (have, want)) in summed.iter().zip(&whole).enumerate() {
        let id = ids[k / width as usize];
        // Equal as numbers: a band's zero added to a row's -0 is +0.
        assert!(
            have == want,
            "id {id}, column {}: the ranks' bands sum to {have}, the whole table lands {want}",
            k % width as usize
        );
    }
}
