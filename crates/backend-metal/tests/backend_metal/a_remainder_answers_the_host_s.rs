#![cfg(target_vendor = "apple")]

//! `elemwise.binary`'s remainder is Python's `%`, exact at whole numbers past
//! 2^23, where a quotient a hair under a whole one can round up to it.

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::elemwise::pointwise::{Broadcast, binary_broadcast, modulo};
use poem_ir::Dtype;

/// Its code in `binary_broadcast` (`pointwise.metal`).
const MOD: u32 = 4;

#[test]
fn a_remainder_answers_the_host_s() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let (handles, pipelines) = (Handles::new(), Pipelines::new());
    let mut pairs: Vec<(f32, f32)> = (1..4099).map(|k| ((k * 4093 - 1) as f32, 4093.0)).collect();
    pairs.extend((-9..9).flat_map(|x| [3.0, -3.0, 0.75].map(|m| (x as f32 * 0.5, m))));
    let count = pairs.len() as u32;
    let plane = |of: fn(&(f32, f32)) -> f32| {
        let bytes: Vec<u8> = pairs.iter().flat_map(|p| of(p).to_le_bytes()).collect();
        let mut held = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
        held.write(0, &bytes).expect("its values");
        held
    };
    let (x, y, z) = (plane(|p| p.0), plane(|p| p.1), plane(|_| 0.0));
    let [x, y, z] = [&x, &y, &z].map(|b| {
        let handle = handles.bind(b, 0, b.bytes()).expect("a handle");
        Tensor::new(handle, 1, count, Dtype::F32)
    });
    let whole = |tensor| Broadcast {
        tensor,
        rows: 1,
        width: count,
        is_weight: false,
    };
    for broadcast in [false, true] {
        let frame = device.frame().expect("a frame");
        let sink = Sink::new(&device, &frame, &pipelines, &handles);
        if broadcast {
            binary_broadcast(&sink, whole(x), whole(y), z, MOD).expect("the launch");
        } else {
            modulo(&sink, x, y, z).expect("the launch");
        }
        frame.commit().expect("the commit");
        let got = handles.read(z.buf, u64::from(count) * 4).expect("read z");
        for (&(x, m), got) in pairs.iter().zip(got.as_chunks::<4>().0) {
            let (got, r) = (f32::from_le_bytes(*got), x % m);
            let want = if r != 0.0 && (r < 0.0) != (m < 0.0) {
                r + m
            } else {
                r
            };
            assert_eq!(got, want, "{x} % {m}, broadcast {broadcast}");
        }
    }
}
