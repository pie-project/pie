#![cfg(target_vendor = "apple")]

//! `elemwise.unary`'s arctangent answers the host's, signs, zeros and
//! infinities among its arguments, at f32 and bf16.

use crate::common::{bf16_bytes, bf16_floats, bf16_round};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::elemwise::pointwise::unary_op;
use poem_ir::Dtype;

/// Its code in `unary_op` (`pointwise.metal`).
const ATAN: u32 = 17;

#[test]
fn an_arctangent_answers_the_host_s() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let (handles, pipelines) = (Handles::new(), Pipelines::new());
    let mut x = vec![0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, 1e-20, 1e30];
    x.extend((-60..60).map(|k| (k as f32 / 6.0).sinh()));
    for dtype in [Dtype::F32, Dtype::Bf16] {
        let floats = |bytes: &[u8]| match dtype {
            Dtype::Bf16 => bf16_floats(bytes),
            _ => (bytes.as_chunks::<4>().0.iter())
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        };
        let bytes = match dtype {
            Dtype::Bf16 => bf16_bytes(&x),
            _ => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let read = floats(&bytes);
        let size = bytes.len() as u64;
        let mut x_b = Buffer::zeroed(&device, size).expect("x");
        x_b.write(0, &bytes).expect("write x");
        let y_b = Buffer::zeroed(&device, size).expect("y");
        let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");
        let (hx, hy) = (bind(&x_b), bind(&y_b));
        let of = |handle| Tensor::new(handle, 1, x.len() as u32, dtype);
        {
            let frame = device.frame().expect("a frame");
            let sink = Sink::new(&device, &frame, &pipelines, &handles);
            unary_op(&sink, of(hx), of(hy), ATAN).expect("the launch");
            frame.commit().expect("the commit");
        }
        let got = floats(&handles.read(hy, size).expect("read y"));
        for (x, got) in read.iter().zip(got) {
            let (want, ulps) = match dtype {
                Dtype::Bf16 => (bf16_round(x.atan()), 1.0 / 128.0),
                _ => (x.atan(), 8.0 * f32::EPSILON),
            };
            assert!(
                (got - want).abs() <= want.abs() * ulps,
                "atan({x}) = {got}, want {want}, at {dtype:?}"
            );
        }
    }
}
