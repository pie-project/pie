#![cfg(target_vendor = "apple")]

//! A tensor-parallel rank's band of a vocab-split embedding table: rank 1 of
//! 2 holds vocabulary rows 4..8 of 8; a token in its band lands its row, any
//! other lands zeros (the all-reduce after sums the ranks' bands into the
//! whole embedding). The plain gather read rank 1's band as rows 0..4 of the
//! vocabulary, so every Metal TP=2 forward started from a wrong embedding.

use crate::common::{bf16_bits_to_f32, f32_to_bf16_bits};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use poem_ir::Dtype;

#[test]
fn a_vocab_split_embedding_lands_its_band() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let ctx = Context::bind().expect("a device");
    let (local, hidden, rank) = (4u32, 8u32, 1u32);
    let table: Vec<f32> = (0..local * hidden)
        .map(|i| (i as f32) * 0.25 + 1.0)
        .collect();
    let ids: Vec<i32> = (0..8).collect();
    let mut tb = Buffer::zeroed(&ctx, u64::from(local * hidden) * 2).unwrap();
    tb.write(
        0,
        &table
            .iter()
            .flat_map(|v| f32_to_bf16_bits(*v).to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    let mut ib = Buffer::zeroed(&ctx, 8 * 4).unwrap();
    ib.write(
        0,
        &ids.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    let yb = Buffer::zeroed(&ctx, 8 * u64::from(hidden) * 2).unwrap();
    let (pipelines, handles) = (Pipelines::new(), Handles::new());
    let frame = ctx.frame().unwrap();
    {
        let sink = Sink::new(&ctx, &frame, &pipelines, &handles);
        let t = |b: &Buffer, rows, width, dtype| {
            Tensor::new(handles.bind(b, 0, b.bytes()).unwrap(), rows, width, dtype)
        };
        backend_metal::kernels_metal::gather::embed_vocab_shard(
            &sink,
            t(&ib, 8, 1, Dtype::I32),
            t(&tb, local, hidden, Dtype::Bf16),
            rank,
            t(&yb, 8, hidden, Dtype::Bf16),
        )
        .expect("the band gathers");
    }
    frame.commit().unwrap();
    let got = yb.as_slice(0, (8 * hidden * 2) as usize).unwrap();
    for (n, &id) in ids.iter().enumerate() {
        for c in 0..hidden as usize {
            let at = (n * hidden as usize + c) * 2;
            let have = bf16_bits_to_f32(u16::from_le_bytes([got[at], got[at + 1]]));
            let row = id - (rank * local) as i32;
            let want = if (0..local as i32).contains(&row) {
                bf16_bits_to_f32(f32_to_bf16_bits(table[row as usize * hidden as usize + c]))
            } else {
                0.0
            };
            assert_eq!(have, want, "token {id} column {c}");
        }
    }
}
