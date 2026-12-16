#![cfg(all(feature = "device", feature = "cuda"))]

//! A floor launch recorded in a body lands the rows its staged window
//! names, and no others. A recorded body lays a token-rowed value at its
//! plane's base and stages each window's rows as `[rows, row_offset, lanes,
//! lane_offset]`: a decoding lane beside a prompt's rows reads its one row
//! `row_offset` rows in. Inkling 2's per-row attention sinks scale each
//! head's output by a `[rows, heads]` plane through the floor's broadcast
//! product, and a floor kernel blind to the window scaled the plane's first
//! rows instead, leaving the decoding lane's row stale.

use backend_cuda::floor::{Staged, dispatch_binary, dispatch_cast};
use backend_cuda::kernels_cuda::Tensor;
use poem::Dtype;

const PLANE: usize = 16;
const RUNG: u32 = 4;
const HEADS: usize = 4;
const HEAD: usize = 8;
const WIDTH: usize = HEADS * HEAD;

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn floats(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[test]
fn a_floor_launch_lands_the_rows_its_staged_window_names() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }
    let device = backend_cuda::device::Context::bind(0, None).expect("bind cuda device 0");
    let x: Vec<f32> = (0..PLANE * WIDTH).map(|i| 1.0 + i as f32 * 0.25).collect();
    let y: Vec<f32> = (0..PLANE * HEADS).map(|i| 2.0 + i as f32).collect();
    let poison = f32::from_bits(0x7fc0_dead);

    let mut d_x = backend_cuda::device::Buffer::zeroed(PLANE * WIDTH * 4).expect("x");
    let mut d_y = backend_cuda::device::Buffer::zeroed(PLANE * HEADS * 4).expect("y");
    let mut d_z = backend_cuda::device::Buffer::zeroed(PLANE * WIDTH * 4).expect("z");
    let mut d_win = backend_cuda::device::Buffer::zeroed(16).expect("win");
    d_x.write(0, &bytes(&x)).expect("upload x");
    d_y.write(0, &bytes(&y)).expect("upload y");
    let stage = |d_win: &mut backend_cuda::device::Buffer, rows: u32, offset: u32| {
        let words = [rows, offset, 1, 1];
        let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        d_win.write(0, &raw).expect("upload window");
    };

    // The recorded body's planes: every value at its base, the rung's rows.
    let xt = Tensor::new(d_x.ptr(), RUNG, WIDTH as u32, Dtype::F32);
    let yt = Tensor::new(d_y.ptr(), RUNG, HEADS as u32, Dtype::F32);
    let zt = Tensor::new(d_z.ptr(), RUNG, WIDTH as u32, Dtype::F32);
    let staged = Staged {
        win: d_win.ptr(),
        follows: Staged::RESULT | 0b11,
        fan: 1,
    };
    let product = || {
        dispatch_binary(
            device.ctx(),
            xt,
            false,
            yt,
            false,
            zt,
            poem_ir::BinaryOp::Mul,
            staged,
        )
    };

    // Warm outside the capture (the floor's module loads on first launch).
    stage(&mut d_win, RUNG, 0);
    product().expect("warm the floor's product");
    device.synchronize().expect("sync warm");
    let graph = backend_cuda::device::graph::Graph::capture(device.stream(), || {
        product().map_err(|e| backend_cuda::Fault::Unbound {
            what: e.to_string(),
        })
    })
    .expect("record the floor's product");
    let exec = graph.instantiate(device.stream()).expect("instantiate");

    let want = |r: usize, c: usize| x[r * WIDTH + c] * y[r * HEADS + c / HEAD];
    let mut landed = vec![false; PLANE];
    // A decoding lane's one row beside eight of a prompt's, then two rows
    // from row 5: the same recording, the window moved.
    for (rows, offset) in [(1u32, 8u32), (2, 5)] {
        d_z.write(0, &bytes(&[poison; PLANE * WIDTH]))
            .expect("poison z");
        stage(&mut d_win, rows, offset);
        exec.launch(device.stream()).expect("replay");
        device.synchronize().expect("sync replay");
        let mut raw = vec![0u8; PLANE * WIDTH * 4];
        d_z.read(0, &mut raw).expect("read z");
        let z = floats(&raw);
        let live = offset as usize..(offset + rows) as usize;
        for r in 0..PLANE {
            for c in 0..WIDTH {
                let got = z[r * WIDTH + c];
                if live.contains(&r) {
                    assert_eq!(
                        got,
                        want(r, c),
                        "window [{rows}, {offset}]: row {r} column {c} is its own product"
                    );
                } else {
                    assert_eq!(
                        got.to_bits(),
                        poison.to_bits(),
                        "window [{rows}, {offset}]: row {r} is no row of the window's and \
                         stays as it was"
                    );
                }
            }
        }
        for r in live {
            landed[r] = true;
        }
    }
    assert!(landed[8] && landed[5] && landed[6]);

    // A head's scale every row reads (one row, no window of its own) is
    // read at its own row while the product's rows follow the window.
    let shared = Tensor::new(d_y.ptr(), 1, HEADS as u32, Dtype::F32);
    d_z.write(0, &bytes(&[poison; PLANE * WIDTH]))
        .expect("poison z");
    stage(&mut d_win, 1, 9);
    dispatch_binary(
        device.ctx(),
        xt,
        false,
        shared,
        false,
        zt,
        poem_ir::BinaryOp::Mul,
        Staged {
            follows: Staged::RESULT | 0b01,
            ..staged
        },
    )
    .expect("the product over a shared scale");
    device.synchronize().expect("sync shared");
    let mut raw = vec![0u8; PLANE * WIDTH * 4];
    d_z.read(0, &mut raw).expect("read z");
    let z = floats(&raw);
    for c in 0..WIDTH {
        assert_eq!(z[9 * WIDTH + c], x[9 * WIDTH + c] * y[c / HEAD]);
    }
    assert_eq!(
        z[0].to_bits(),
        poison.to_bits(),
        "row 0 is no row of the window's"
    );

    // A scratch the launch's rows land in from its first (a product blind
    // to the window runs over it): the window's rows cast into it, then
    // its rows cast back to the window's.
    let mut d_s = backend_cuda::device::Buffer::zeroed(RUNG as usize * WIDTH * 4).expect("s");
    let st = Tensor::new(d_s.ptr(), RUNG, WIDTH as u32, Dtype::F32);
    d_s.write(0, &bytes(&[poison; RUNG as usize * WIDTH]))
        .expect("poison s");
    d_z.write(0, &bytes(&[poison; PLANE * WIDTH]))
        .expect("poison z");
    stage(&mut d_win, 2, 10);
    dispatch_cast(
        device.ctx(),
        xt,
        st,
        Staged {
            follows: 0b1,
            ..staged
        },
    )
    .expect("cast in");
    dispatch_cast(
        device.ctx(),
        st,
        zt,
        Staged {
            follows: Staged::RESULT,
            ..staged
        },
    )
    .expect("cast back");
    device.synchronize().expect("sync casts");
    let mut raw = vec![0u8; RUNG as usize * WIDTH * 4];
    d_s.read(0, &mut raw).expect("read s");
    let s = floats(&raw);
    let mut raw = vec![0u8; PLANE * WIDTH * 4];
    d_z.read(0, &mut raw).expect("read z");
    let z = floats(&raw);
    for (k, r) in [10usize, 11].into_iter().enumerate() {
        for c in 0..WIDTH {
            assert_eq!(
                s[k * WIDTH + c],
                x[r * WIDTH + c],
                "scratch row {k} holds row {r}"
            );
            assert_eq!(
                z[r * WIDTH + c],
                x[r * WIDTH + c],
                "row {r} comes back to its row"
            );
        }
    }
    assert_eq!(
        s[2 * WIDTH].to_bits(),
        poison.to_bits(),
        "the scratch holds the window's rows alone"
    );
    assert_eq!(
        z[9 * WIDTH].to_bits(),
        poison.to_bits(),
        "row 9 is no row of the window's"
    );
}
