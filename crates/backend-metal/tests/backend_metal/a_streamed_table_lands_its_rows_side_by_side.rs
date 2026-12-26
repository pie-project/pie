#![cfg(target_vendor = "apple")]

//! `gather.embed` side by side over a bf16 table read through the weight
//! cache's row table: each id lands its row out of the block its address
//! names, wherever that block lies, and is counted there; an id past the
//! table lands zeros and counts nowhere.

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::{Tensor, gather};
use poem_ir::Dtype;

#[test]
fn a_streamed_table_lands_its_rows_side_by_side() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let (handles, pipelines) = (Handles::new(), Pipelines::new());
    // Three blocks of two rows, the last a row short, in slots out of order.
    let (vocab, width, block_rows) = (5usize, 4usize, 2usize);
    let slots = [2usize, 0, 1];
    let ids = [4i32, 0, 3, 5, -1, 1];
    let bits = |row: usize, c: usize| 0x3f00 + (row * width + c) as u16;
    let mut pool = vec![0xffffu16; slots.len() * block_rows * width];
    for row in 0..vocab {
        let at = (slots[row / block_rows] * block_rows + row % block_rows) * width;
        for c in 0..width {
            pool[at + c] = bits(row, c);
        }
    }
    let filled = |bytes: Vec<u8>| {
        let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a buffer");
        buffer.write(0, &bytes).expect("its bytes");
        buffer
    };
    // The ids lie past the blocks, so binding them keeps the blocks resident.
    let blocks = (pool.len() * 2).next_multiple_of(256);
    let mut packed: Vec<u8> = pool.iter().flat_map(|v| v.to_le_bytes()).collect();
    packed.resize(blocks, 0);
    packed.extend(ids.iter().flat_map(|v| v.to_le_bytes()));
    let pool = filled(packed);
    let at = filled(
        (slots.iter())
            .map(|slot| pool.address_at((slot * block_rows * width * 2) as u64))
            .flat_map(|at| at.expect("an address").to_le_bytes())
            .collect(),
    );
    let hits = Buffer::zeroed(&device, 12).expect("the counters");
    let bytes = (ids.len() * width * 2) as u64;
    let y = Buffer::zeroed(&device, bytes).expect("y");
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");
    let ids_at = (handles.bind(&pool, blocks as u64, ids.len() as u64 * 4)).expect("the ids");
    let table = Tensor::new(bind(&pool), vocab as u32, width as u32, Dtype::Bf16);
    let rows = gather::RowTable {
        at: Tensor::new(bind(&at), 3, 1, Dtype::I64),
        block_rows: block_rows as u32,
        hits: Some(Tensor::new(bind(&hits), 3, 1, Dtype::U32)),
    };
    {
        let frame = device.frame().expect("a frame");
        let sink = Sink::new(&device, &frame, &pipelines, &handles);
        gather::embed_concat(
            &sink,
            Tensor::new(ids_at, 2, 3, Dtype::I32),
            table,
            Some(rows),
            vocab as u32,
            Tensor::new(bind(&y), 2, 3 * width as u32, Dtype::Bf16),
        )
        .expect("side by side");
        frame.commit().expect("the commit");
    }
    let got: Vec<u16> = (y.as_slice(0, bytes as usize).expect("y").as_chunks::<2>().0)
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    let want: Vec<u16> = (ids.iter())
        .flat_map(|&id| {
            (0..width).map(move |c| match usize::try_from(id) {
                Ok(row) if row < vocab => bits(row, c),
                _ => 0,
            })
        })
        .collect();
    assert_eq!(got, want);
    let counted = hits.as_slice(0, 12).expect("the counts");
    assert_eq!(counted, [2u32, 1, 1].map(u32::to_le_bytes).concat());
}
