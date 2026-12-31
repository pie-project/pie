//! `gather.embed` side by side over a bf16 table read through the weight
//! cache's row table: each id lands its row out of the block its address
//! names, wherever that block lies, and is counted there; an id past the
//! table lands zeros and counts nowhere. A table of 2-bit codes lands the same
//! rows out of its planes and out of its blocks.

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::{Bank, Tensor, gather};
use poem_ir::Dtype;

#[test]
fn a_streamed_table_lands_its_rows_side_by_side() {
    let Some(_device) = crate::device_alone() else {
        return;
    };
    let device = Context::bind().expect("the device binds");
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

#[test]
fn a_two_bit_table_lands_its_rows_from_its_planes_and_its_blocks() {
    let Some(_device) = crate::device_alone() else {
        return;
    };
    let device = Context::bind().expect("the device binds");
    let (handles, pipelines) = (Handles::new(), Pipelines::new());
    let (vocab, width, group, block_rows) = (5usize, 256usize, 128usize, 2usize);
    let ids = [4i32, 0, 3, 5, -1, 1];
    let code = |row: usize, c: usize| (row + c + c / 7) % 4;
    let scale = |row: usize, g: usize| (row + 1) as f32 * if g == 0 { 0.5 } else { 0.25 };
    let bias = |row: usize, g: usize| -((row + g) as f32);
    let half = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
    let filled = |bytes: Vec<u8>| {
        let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a buffer");
        buffer.write(0, &bytes).expect("its bytes");
        buffer
    };
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");
    let groups = width / group;
    let factors = |of: &dyn Fn(usize, usize) -> f32| -> Vec<u8> {
        (0..vocab * groups)
            .flat_map(|at| half(of(at / groups, at % groups)))
            .collect()
    };
    let planes = [
        (0..vocab * width / 4)
            .map(|at| {
                let (row, c) = (at / (width / 4), at % (width / 4) * 4);
                (0..4).fold(0u8, |byte, k| byte | (code(row, c + k) as u8) << (2 * k))
            })
            .collect(),
        factors(&scale),
        factors(&bias),
    ];
    // Each plane's blocks, the last first and the last a row short.
    let slots = [2usize, 0, 1];
    let blocks = planes.each_ref().map(|plane: &Vec<u8>| {
        let block = plane.len() / vocab * block_rows;
        let mut pool = vec![0xffu8; slots.len() * block];
        for (from, slot) in plane.chunks(block).zip(slots) {
            pool[slot * block..][..from.len()].copy_from_slice(from);
        }
        let pool = filled(pool);
        let at = (slots.iter())
            .map(|slot| pool.address_at((slot * block) as u64))
            .flat_map(|at| at.expect("an address").to_le_bytes())
            .collect();
        (pool, filled(at))
    });
    let planes = planes.map(filled);
    let hits = Buffer::zeroed(&device, 12).expect("the counters");
    let ids_at = filled(ids.iter().flat_map(|v| v.to_le_bytes()).collect());
    let ids_at = Tensor::new(bind(&ids_at), ids.len() as u32, 1, Dtype::I32);
    let bytes = (ids.len() * width * 2) as u64;
    let factors_of = |b: &Buffer| Tensor::new(bind(b), vocab as u32, groups as u32, Dtype::Bf16);
    // The planes bound beside a row table are its blocks', which keeps them
    // resident; the gather reads them through the addresses alone.
    let gathered = |of: [&Buffer; 3], rows: Option<gather::BankRows>| -> Vec<u8> {
        let y = Buffer::zeroed(&device, bytes).expect("y");
        let bank = Bank {
            mpp_codes: None,
            gains: None,
            codes: Tensor::new(bind(of[0]), vocab as u32, width as u32 / 16, Dtype::U32),
            scales: factors_of(of[1]),
            biases: Some(factors_of(of[2])),
            group: group as u32,
            bits: 2,
            ld: width as u32,
        };
        let frame = device.frame().expect("a frame");
        let sink = Sink::new(&device, &frame, &pipelines, &handles);
        gather::embed_gather_mb_4bit(
            &sink,
            ids_at,
            bank,
            rows,
            vocab as u32,
            Tensor::new(bind(&y), ids.len() as u32, width as u32, Dtype::Bf16),
        )
        .expect("the rows");
        frame.commit().expect("the commit");
        y.as_slice(0, bytes as usize).expect("y").to_vec()
    };
    let want: Vec<u8> = (ids.iter())
        .flat_map(|&id| {
            (0..width).flat_map(move |c| match usize::try_from(id) {
                Ok(row) if row < vocab => {
                    half(scale(row, c / group) * code(row, c) as f32 + bias(row, c / group))
                }
                _ => half(0.0),
            })
        })
        .collect();
    let at = |plane: usize| Tensor::new(bind(&blocks[plane].1), 3, 1, Dtype::I64);
    let rows = gather::BankRows {
        codes: at(0),
        scales: at(1),
        biases: at(2),
        block_rows: block_rows as u32,
        hits: Some(Tensor::new(bind(&hits), 3, 1, Dtype::U32)),
    };
    assert!(gathered(planes.each_ref(), None) == want, "from its planes");
    let pools = blocks.each_ref().map(|(pool, _)| pool);
    assert!(gathered(pools, Some(rows)) == want, "from its blocks");
    let counted = hits.as_slice(0, 12).expect("the counts");
    assert_eq!(counted, [2u32, 1, 1].map(u32::to_le_bytes).concat());
}
