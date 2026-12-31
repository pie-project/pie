#![cfg(target_vendor = "apple")]
//! A row's picked blocks read back as their tokens, then its own open
//! block's, with no gap between (`index_pool_tokens`): a reader stops at the
//! first -1.

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::encode::{Arg, Encode, Fire, Grid};
use poem_ir::Dtype;

const RATIO: usize = 4;
const KEEP: usize = 3;
const WIDTH: usize = KEEP * RATIO + RATIO - 1;

#[test]
fn a_rows_open_block_follows_its_picked_ones() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    // Each row's position, the blocks picked for it, and the tokens it reads.
    let rows: [(i32, &[i32], &[i32]); 4] = [
        (0, &[], &[0]),
        (3, &[0], &[0, 1, 2, 3]),
        (6, &[0], &[0, 1, 2, 3, 4, 5, 6]),
        (
            22,
            &[0, 2, 4],
            &[0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22],
        ),
    ];
    let n = rows.len();
    let laid = |ids: &[i32]| {
        let mut row = [-1i32; WIDTH];
        row[..ids.len()].copy_from_slice(ids);
        row
    };
    let bytes = |ids: Vec<i32>| -> Vec<u8> { ids.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let (pipelines, handles) = (Pipelines::new(), Handles::new());
    let upload = |bytes: Vec<u8>| {
        let mut buf = Buffer::zeroed(&device, bytes.len() as u64).expect("a buffer");
        buf.write(0, &bytes).expect("it lands");
        handles.bind(&buf, 0, buf.bytes()).expect("a handle")
    };
    let selection = upload(bytes(rows.iter().flat_map(|row| laid(row.1)).collect()));
    let positions = upload(bytes(rows.iter().map(|row| row.0).collect()));
    let frame = device.frame().expect("a frame");
    Sink::new(&device, &frame, &pipelines, &handles)
        .fire(
            Fire::at("attn/index.metal", "index_pool_tokens")
                .apply(Grid::of([256, 1, 1], [256, 1, 1])),
            &[
                Tensor::new(selection, n as u32, WIDTH as u32, Dtype::I32).arg_mut(),
                Tensor::new(positions, n as u32, 1, Dtype::I32).arg(),
                (n as i32).arg(),
                (KEEP as i32).arg(),
                (RATIO as i32).arg(),
            ],
        )
        .expect("the read back launches");
    frame.commit().expect("commit");
    let raw = handles
        .read(selection, (n * WIDTH * 4) as u64)
        .expect("read");
    let got: Vec<i32> = (raw.as_chunks::<4>().0.iter())
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    let want: Vec<i32> = rows.iter().flat_map(|row| laid(row.2)).collect();
    assert_eq!(got, want);
}
