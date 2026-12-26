#![cfg(target_vendor = "apple")]

//! `gather.embed` over an f32 table: each id lands its row's own bits (one
//! past the table row 0's), and side by side an id past it lands zeros.

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::{Tensor, gather};
use poem_ir::Dtype;

#[test]
fn an_f32_table_gathers_its_rows() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let (handles, pipelines) = (Handles::new(), Pipelines::new());
    let (vocab, width) = (7usize, 5usize);
    // Values no bf16 holds.
    let table: Vec<f32> = (0..vocab * width)
        .map(|at| (at as f32).sin() + 1e-6)
        .collect();
    let ids = [3i32, 0, 6, 7, -1, 2];
    let filled = |bytes: Vec<u8>| {
        let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a buffer");
        buffer.write(0, &bytes).expect("its bytes");
        buffer
    };
    let table_b = filled(table.iter().flat_map(|v| v.to_le_bytes()).collect());
    let ids_b = filled(ids.iter().flat_map(|v| v.to_le_bytes()).collect());
    let bytes = (ids.len() * width * 4) as u64;
    let landed = [(); 2].map(|()| Buffer::zeroed(&device, bytes).expect("y"));
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");
    let [rows, beside] = [bind(&landed[0]), bind(&landed[1])];
    let table_t = Tensor::new(bind(&table_b), vocab as u32, width as u32, Dtype::F32);
    let ids_h = bind(&ids_b);
    {
        let frame = device.frame().expect("a frame");
        let sink = Sink::new(&device, &frame, &pipelines, &handles);
        let y = |buf, rows: u32, wide: u32| Tensor::new(buf, rows, wide * width as u32, Dtype::F32);
        let ids = |rows, wide| Tensor::new(ids_h, rows, wide, Dtype::I32);
        let vocab = vocab as u32;
        gather::embed(&sink, ids(6, 1), table_t, vocab, y(rows, 6, 1)).expect("by id");
        gather::embed_concat(&sink, ids(2, 3), table_t, None, vocab, y(beside, 2, 3))
            .expect("side by side");
        frame.commit().expect("the commit");
    }
    let read = |handle| -> Vec<u32> {
        let bytes = handles.read(handle, bytes).expect("read y");
        (bytes.as_chunks::<4>().0.iter())
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    };
    let want = |past: &dyn Fn(usize) -> f32| -> Vec<u32> {
        (ids.iter())
            .flat_map(|&id| {
                (0..width).map(move |c| match usize::try_from(id) {
                    Ok(row) if row < vocab => (row * width + c, true),
                    _ => (c, false),
                })
            })
            .map(|(at, held)| if held { table[at] } else { past(at) }.to_bits())
            .collect()
    };
    assert_eq!(read(rows), want(&|c| table[c]));
    assert_eq!(read(beside), want(&|_| 0.0));
}
