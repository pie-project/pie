#![cfg(target_vendor = "apple")]
//! A ranking takes the greatest scores, the earliest of equal ones, both zeros
//! equal and a NaN never, names them ascending and leaves -1 past them
//! (`index_pick`).

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::encode::{Arg, Encode, Fire, Grid};
use poem_ir::Dtype;

const STRIDE: usize = 5;
const KEEP: usize = 3;

#[test]
fn tied_keys_fill_the_index_budget_by_index() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    const NAN: f32 = f32::NAN;
    let rows: [(&[f32], [i32; KEEP]); 8] = [
        (&[3.0, 0.0, 0.0, 0.0, 0.0], [0, 1, 2]),
        (&[1.0, 1.0, 1.0, 1.0, 1.0], [0, 1, 2]),
        (&[3.0, 1.0, 2.0, 1.0, 0.0], [0, 1, 2]),
        (&[-1.0, -0.0, 0.0, -0.0, 0.0], [1, 2, 3]),
        (&[NAN, -2.0, 4.0, -NAN, -1.0], [1, 2, 4]),
        (&[NAN, 1.0, NAN, NAN, 2.0], [1, 4, -1]),
        (&[NAN, NAN, NAN, NAN, NAN], [-1, -1, -1]),
        (&[5.0, 4.0], [0, 1, -1]),
    ];
    let n = rows.len();
    let mut scores = vec![0.0f32; n * STRIDE];
    for (r, (row, _)) in rows.iter().enumerate() {
        scores[r * STRIDE..][..row.len()].copy_from_slice(row);
    }
    let scores: Vec<u8> = scores.iter().flat_map(|x| x.to_le_bytes()).collect();
    // Each row ranks the keys up to its own position.
    let positions: Vec<u8> = (rows.iter())
        .flat_map(|(row, _)| (row.len() as i32 - 1).to_le_bytes())
        .collect();
    let (pipelines, handles) = (Pipelines::new(), Handles::new());
    let upload = |bytes: &[u8]| {
        let mut buf = Buffer::zeroed(&device, bytes.len() as u64).expect("a buffer");
        buf.write(0, bytes).expect("it lands");
        handles.bind(&buf, 0, buf.bytes()).expect("a handle")
    };
    let picked = upload(&vec![0x55; n * KEEP * 4]);
    let t = |buf, width: usize, dtype| Tensor::new(buf, n as u32, width as u32, dtype);
    let frame = device.frame().expect("a frame");
    Sink::new(&device, &frame, &pipelines, &handles)
        .fire(
            Fire::at("attn/index.metal", "index_pick")
                .apply(Grid::of([256, n as u32, 1], [256, 1, 1])),
            &[
                t(upload(&positions), 1, Dtype::I32).arg(),
                t(upload(&scores), STRIDE, Dtype::F32).arg(),
                t(picked, KEEP, Dtype::I32).arg_mut(),
                (STRIDE as i32).arg(),
                (KEEP as i32).arg(),
                1i32.arg(),
                (KEEP as i32).arg(),
            ],
        )
        .expect("the pick launches");
    frame.commit().expect("commit");
    let raw = handles.read(picked, (n * KEEP * 4) as u64).expect("read");
    let got: Vec<i32> = (raw.as_chunks::<4>().0.iter())
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    let want: Vec<i32> = rows.iter().flat_map(|(_, keep)| *keep).collect();
    assert_eq!(got, want);
}
